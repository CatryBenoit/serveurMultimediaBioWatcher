"""Analyse d'un média : prétraitement, passage dans le modèle, décision selon les seuils."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import preprocess as pp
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
        d = asdict(self)
        del d["person"]
        for optional in ("offset_seconds", "box"):
            if d[optional] is None:
                del d[optional]
        return d


@dataclass
class DecodedMedia:
    """Média décodé une seule fois puis partagé entre les tâches (fumée + faune sur la même photo)."""

    kind: str
    image: Any = None                  # PIL.Image pour une image
    audio: tuple[np.ndarray, int] | None = None  # (signal mono, fréquence) pour un son


def decode(kind: str, data: bytes) -> DecodedMedia:
    if kind == "image":
        return DecodedMedia(kind, image=pp.decode_image(data))
    if kind == "audio":
        return DecodedMedia(kind, audio=pp.decode_wav(data))
    raise pp.MediaError(f"type de média inconnu: {kind}")


def _decide(task: str, labels: list[str], scores: np.ndarray, thresholds: Thresholds,
            verify_labels: frozenset[str] = frozenset()) -> tuple[str, str | None, float]:
    """Choisit la classe la plus probable hors `background` et lui applique les seuils.

    Les classes de `verify_labels` (meta.json) ne sont jamais « sûres » : par
    exemple `chat`, car le modèle ne distingue pas le chat forestier du chat
    domestique. Un garde doit confirmer.
    """
    candidates = [i for i, name in enumerate(labels) if name != BACKGROUND]
    if not candidates:
        return STATUS_NOTHING, None, 0.0
    best = max(candidates, key=lambda i: scores[i])
    conf = float(scores[best])
    if conf < thresholds.report:
        return STATUS_NOTHING, None, conf
    status = STATUS_DETECTED if conf >= thresholds.confident_for(labels[best]) else STATUS_TO_VERIFY
    if labels[best] in verify_labels:
        status = STATUS_TO_VERIFY
    return status, labels[best], conf


def _top(labels: list[str], scores: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
    order = np.argsort(scores)[::-1][:k]
    return [{"label": labels[i], "confidence": round(float(scores[i]), 4)} for i in order]


def run_task(task: str, model: Classifier, media: DecodedMedia, thresholds: Thresholds) -> TaskResult:
    meta = model.meta
    offset = None
    box = None
    person = None

    if media.kind == "image":
        predict_image = getattr(model, "predict_image", None)
        if predict_image is not None:  # pipeline détecteur + classifieur : il lui faut l'image entière
            scores, info = predict_image(media.image)
            box = info.get("box")
            person = info.get("person")
        else:
            batch = pp.image_to_array(media.image, meta.preprocess)[np.newaxis]
            scores = model.predict(batch)[0]
    else:
        params = {**pp.AUDIO_DEFAULTS, **meta.preprocess}
        samples, rate = media.audio
        samples = pp.resample(samples, rate, int(params["sample_rate"]))
        starts = pp.window_starts(len(samples), params)
        windows = pp.split_windows(samples, params)
        batch = np.stack([pp.log_mel(w, params) for w in windows])
        per_window = model.predict(batch)  # (fenêtres, classes)
        # un coup de feu d'une seconde dans un extrait de 30 s doit être vu :
        # on garde, pour chaque classe, la fenêtre où elle est la plus probable
        scores = per_window.max(axis=0)
        non_bg = [i for i, name in enumerate(meta.labels) if name != BACKGROUND]
        if non_bg:
            best = max(non_bg, key=lambda i: scores[i])
            offset = round(starts[int(per_window[:, best].argmax())] / int(params["sample_rate"]), 2)

    verify = frozenset(meta.extra.get("verify_labels", ()))
    status, label, conf = _decide(task, meta.labels, scores, thresholds, verify)
    return TaskResult(
        task=task,
        status=status,
        label=label,
        confidence=round(conf, 4),
        top=_top(meta.labels, scores),
        model_version=meta.version,
        demo=model.demo,
        offset_seconds=offset if status != STATUS_NOTHING else None,
        box=box if status != STATUS_NOTHING else None,
        person=person,
    )


def person_result(fauna: TaskResult, thresholds: Thresholds) -> TaskResult | None:
    """Résultat `human` quand le détecteur de faune a vu une personne, sinon None.

    Séparé de la faune : une photo peut montrer un animal et un humain, et
    l'API n'applique pas les mêmes règles (intrusion, braconnage).
    """
    if fauna.person is None or fauna.person["confidence"] < thresholds.report:
        return None
    conf = round(float(fauna.person["confidence"]), 4)
    return TaskResult(
        task=HUMAN_TASK,
        status=STATUS_DETECTED if conf >= thresholds.confident else STATUS_TO_VERIFY,
        label=HUMAN_LABEL,
        confidence=conf,
        top=[{"label": HUMAN_LABEL, "confidence": conf}],
        model_version=fauna.model_version,
        demo=fauna.demo,
        box=fauna.person["box"],
    )
