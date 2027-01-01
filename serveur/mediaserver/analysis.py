"""Analyse d'un média : prétraitement, passage dans le modèle, décision selon les seuils."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import preprocess
from .config import HUMAN_TASK, Thresholds
from .models import BACKGROUND, Classifier

STATUS_DETECTED = "detected"    # confiance suffisante : l'API peut créer une alerte / observation
STATUS_TO_VERIFY = "to_verify"  # confiance moyenne : historique ou validation par un garde
STATUS_NOTHING = "nothing"      # rien de significatif : rien n'est envoyé ni conservé

HUMAN_LABEL = "humain"


@dataclass
class TaskResult:
    task: str
    status: str
    label: str | None
    confidence: float
    top: list[dict[str, Any]] = field(default_factory=list)
    model_version: str = ""
    demo: bool = False
    # sons : début (en secondes) de la fenêtre où la détection est la plus forte
    offset_seconds: float | None = None
    # images analysées par un détecteur : [x1, y1, x2, y2] en fractions de la largeur / hauteur
    box: list[float] | None = None
    # personne vue par le détecteur de faune : devient un résultat à part (person_result)
    person: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        del result["person"]
        for optional in ("offset_seconds", "box"):
            if result[optional] is None:
                del result[optional]
        return result


@dataclass
class DecodedMedia:
    """Média décodé une seule fois puis partagé entre les tâches (fumée + faune sur la même photo)."""

    kind: str
    image: Any = None                  # PIL.Image pour une image
    audio: tuple[np.ndarray, int] | None = None  # (signal mono, fréquence) pour un son


def decode(kind: str, data: bytes) -> DecodedMedia:
    if kind == "image":
        return DecodedMedia(kind, image=preprocess.decode_image(data))
    if kind == "audio":
        return DecodedMedia(kind, audio=preprocess.decode_wav(data))
    raise preprocess.MediaError(f"type de média inconnu: {kind}")


def _decide(labels: list[str], scores: np.ndarray, thresholds: Thresholds,
            verify_labels: frozenset[str] = frozenset()) -> tuple[str, str | None, float]:
    """Choisit la classe la plus probable hors `background` et lui applique les seuils.

    Les classes de `verify_labels` (meta.json) ne sont jamais « sûres » : par
    exemple `chat`, car le modèle ne distingue pas le chat forestier du chat
    domestique. Un garde doit confirmer.
    """
    candidates = [index for index, name in enumerate(labels) if name != BACKGROUND]
    if not candidates:
        return STATUS_NOTHING, None, 0.0
    best_index = max(candidates, key=lambda index: scores[index])
    confidence = float(scores[best_index])
    if confidence < thresholds.report:
        return STATUS_NOTHING, None, confidence
    status = STATUS_DETECTED if confidence >= thresholds.confident_for(labels[best_index]) else STATUS_TO_VERIFY
    if labels[best_index] in verify_labels:
        status = STATUS_TO_VERIFY
    return status, labels[best_index], confidence


def _top(labels: list[str], scores: np.ndarray, count: int = 3) -> list[dict[str, Any]]:
    order = np.argsort(scores)[::-1][:count]
    return [{"label": labels[index], "confidence": round(float(scores[index]), 4)} for index in order]


def _score_image(model: Classifier, image: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Probabilités des classes pour une photo + ce que le détecteur a vu ("box", "person")."""
    predict_image = getattr(model, "predict_image", None)
    if predict_image is not None:  # pipeline avec détecteur : il lui faut l'image entière
        return predict_image(image)
    batch = preprocess.image_to_array(image, model.meta.preprocess)[np.newaxis]
    return model.predict(batch)[0], {}


def _score_audio(model: Classifier, audio: tuple[np.ndarray, int]) -> tuple[np.ndarray, float | None]:
    """Probabilités des classes pour un son + début (en secondes) de la fenêtre la plus parlante."""
    meta = model.meta
    params = {**preprocess.AUDIO_DEFAULTS, **meta.preprocess}
    sample_rate = int(params["sample_rate"])
    samples = preprocess.resample(*audio, sample_rate)
    windows = preprocess.split_windows(samples, params)
    batch = np.stack([preprocess.log_mel(window, params) for window in windows])
    per_window = model.predict(batch)  # (fenêtres, classes)
    # un coup de feu d'une seconde dans un extrait de 30 s doit être vu :
    # on garde, pour chaque classe, la fenêtre où elle est la plus probable
    scores = per_window.max(axis=0)

    candidates = [index for index, name in enumerate(meta.labels) if name != BACKGROUND]
    if not candidates:
        return scores, None
    best_index = max(candidates, key=lambda index: scores[index])
    start = preprocess.window_starts(len(samples), params)[int(per_window[:, best_index].argmax())]
    return scores, round(start / sample_rate, 2)


def run_task(task: str, model: Classifier, media: DecodedMedia, thresholds: Thresholds) -> TaskResult:
    """Passe un média dans le modèle d'une tâche et décide du résultat selon les seuils."""
    info: dict[str, Any] = {}
    offset = None
    if media.kind == "image":
        scores, info = _score_image(model, media.image)
    else:
        scores, offset = _score_audio(model, media.audio)

    meta = model.meta
    verify = frozenset(meta.extra.get("verify_labels", ()))
    status, label, confidence = _decide(meta.labels, scores, thresholds, verify)
    significant = status != STATUS_NOTHING
    return TaskResult(
        task=task,
        status=status,
        label=label,
        confidence=round(confidence, 4),
        top=_top(meta.labels, scores),
        model_version=meta.version,
        demo=model.demo,
        offset_seconds=offset if significant else None,
        box=info.get("box") if significant else None,
        person=info.get("person"),
    )


def person_result(fauna: TaskResult, thresholds: Thresholds) -> TaskResult | None:
    """Résultat `human` quand le détecteur de faune a vu une personne, sinon None.

    Séparé de la faune : une photo peut montrer un animal et un humain, et
    l'API n'applique pas les mêmes règles (intrusion, braconnage).
    """
    if fauna.person is None or fauna.person["confidence"] < thresholds.report:
        return None
    confidence = round(float(fauna.person["confidence"]), 4)
    return TaskResult(
        task=HUMAN_TASK,
        status=STATUS_DETECTED if confidence >= thresholds.confident else STATUS_TO_VERIFY,
        label=HUMAN_LABEL,
        confidence=confidence,
        top=[{"label": HUMAN_LABEL, "confidence": confidence}],
        model_version=fauna.model_version,
        demo=fauna.demo,
        box=fauna.person["box"],
    )
