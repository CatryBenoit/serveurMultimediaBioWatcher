"""Analyse d'un média : prétraitement, passage dans le modèle, décision selon les seuils."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import preprocess as pp
from .config import Thresholds
from .models import BACKGROUND, Classifier

STATUS_DETECTED = "detected"    # confiance suffisante : l'API peut créer une alerte / observation
STATUS_TO_VERIFY = "to_verify"  # confiance moyenne : historique ou validation par un garde
STATUS_NOTHING = "nothing"      # rien de significatif : rien n'est envoyé ni conservé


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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["offset_seconds"] is None:
            del d["offset_seconds"]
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


def _decide(task: str, labels: list[str], scores: np.ndarray, thresholds: Thresholds) -> tuple[str, str | None, float]:
    """Choisit la classe la plus probable hors `background` et lui applique les seuils."""
    candidates = [i for i, name in enumerate(labels) if name != BACKGROUND]
    if not candidates:
        return STATUS_NOTHING, None, 0.0
    best = max(candidates, key=lambda i: scores[i])
    conf = float(scores[best])
    if conf < thresholds.report:
        return STATUS_NOTHING, None, conf
    status = STATUS_DETECTED if conf >= thresholds.confident else STATUS_TO_VERIFY
    return status, labels[best], conf


def _top(labels: list[str], scores: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
    order = np.argsort(scores)[::-1][:k]
    return [{"label": labels[i], "confidence": round(float(scores[i]), 4)} for i in order]


def run_task(task: str, model: Classifier, media: DecodedMedia, thresholds: Thresholds) -> TaskResult:
    meta = model.meta
    offset = None

    if media.kind == "image":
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

    status, label, conf = _decide(task, meta.labels, scores, thresholds)
    return TaskResult(
        task=task,
        status=status,
        label=label,
        confidence=round(conf, 4),
        top=_top(meta.labels, scores),
        model_version=meta.version,
        demo=model.demo,
        offset_seconds=offset if status != STATUS_NOTHING else None,
    )
