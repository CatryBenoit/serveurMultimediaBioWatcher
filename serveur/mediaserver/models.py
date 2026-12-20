"""Chargement des modèles exportés par la partie training.

Chaque tâche a son dossier :

    models/<tâche>/model.onnx   réseau exporté (entrée "input", sortie = logits)
    models/<tâche>/meta.json    classes, paramètres de prétraitement, métriques

Le label `background` signifie « rien à signaler » (pas de fumée, pas
d'animal, bruit de fond).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import TASK_MEDIA, TASKS

log = logging.getLogger(__name__)

BACKGROUND = "background"


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class ModelMeta:
    task: str
    kind: str  # "image" ou "audio"
    labels: list[str]
    preprocess: dict[str, Any] = field(default_factory=dict)
    version: str = "dev"
    # le training exporte des logits ; "probabilities" si le modèle fait déjà le softmax
    output: str = "logits"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ModelMeta":
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {"task", "kind", "labels", "preprocess", "version", "output"}
        return cls(
            task=raw["task"],
            kind=raw["kind"],
            labels=list(raw["labels"]),
            preprocess=dict(raw.get("preprocess", {})),
            version=str(raw.get("version", "dev")),
            output=raw.get("output", "logits"),
            extra={k: v for k, v in raw.items() if k not in known},
        )


class Classifier(Protocol):
    meta: ModelMeta
    demo: bool

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """batch (N, ...) float32 -> probabilités (N, nb_classes)."""


class OnnxClassifier:
    demo = False

    def __init__(self, model_path: Path, meta: ModelMeta):
        import onnxruntime as ort  # import tardif : les tests en mode démo n'en ont pas besoin

        self.meta = meta
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        n_out = out_shape[-1] if out_shape else None
        if isinstance(n_out, int) and n_out != len(meta.labels):
            raise ValueError(
                f"{model_path}: le modèle a {n_out} sorties mais meta.json liste {len(meta.labels)} classes"
            )

    def predict(self, batch: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        if out.ndim != 2 or out.shape[1] != len(self.meta.labels):
            raise ValueError(f"sortie du modèle {self.meta.task} de forme {out.shape}, "
                             f"{len(self.meta.labels)} classes attendues")
        return out if self.meta.output == "probabilities" else softmax(out)


DEMO_LABELS = {
    "smoke": [BACKGROUND, "smoke"],
    "fauna": [BACKGROUND, "chevreuil", "sanglier", "renard", "lynx", "chat_forestier"],
    "sound": [BACKGROUND, "coup_de_feu", "tronconneuse", "moteur", "chouette_hulotte"],
}


class DemoClassifier:
    """Faux modèle pour développer l'appli mobile et tester la chaîne avant d'avoir entraîné.

    Le résultat dépend uniquement du contenu du média : la même photo donne
    toujours la même réponse.
    """

    demo = True

    def __init__(self, task: str):
        self.meta = ModelMeta(task=task, kind=TASK_MEDIA[task], labels=DEMO_LABELS[task], version="demo")

    def predict(self, batch: np.ndarray) -> np.ndarray:
        rows = []
        for item in batch:
            digest = hashlib.sha256(np.ascontiguousarray(item).tobytes()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            logits = rng.normal(0.0, 1.0, len(self.meta.labels))
            logits[rng.integers(len(logits))] += 3.0  # une classe nettement en tête
            rows.append(logits)
        return softmax(np.asarray(rows, dtype=np.float32))


def load_models(models_dir: Path, demo: bool = False) -> dict[str, Classifier]:
    """Charge un modèle par tâche. Une tâche sans modèle (et hors mode démo) est désactivée."""
    models: dict[str, Classifier] = {}
    for task in TASKS:
        folder = models_dir / task
        onnx_path, meta_path = folder / "model.onnx", folder / "meta.json"
        if onnx_path.is_file() and meta_path.is_file():
            meta = ModelMeta.load(meta_path)
            if meta.task != task or meta.kind != TASK_MEDIA[task]:
                raise ValueError(f"{meta_path}: tâche/type incohérents ({meta.task}/{meta.kind})")
            models[task] = OnnxClassifier(onnx_path, meta)
            log.info("modèle %s chargé (version %s, %d classes)", task, meta.version, len(meta.labels))
        elif demo:
            models[task] = DemoClassifier(task)
            log.warning("tâche %s : aucun modèle, faux modèle de démonstration utilisé", task)
        else:
            log.warning("tâche %s désactivée : %s introuvable", task, onnx_path)
    return models
