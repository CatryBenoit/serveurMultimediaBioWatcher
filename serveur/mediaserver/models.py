"""Chargement des modèles exportés par la partie training.

Chaque tâche a son dossier :

    models/<tâche>/model.onnx   réseau exporté (entrée "input", sortie = logits)
    models/<tâche>/meta.json    classes, paramètres de prétraitement, métriques

Ou, pour un pipeline « détecteur + classifieur » (`"pipeline": "detect_classify"`
dans meta.json, faune avec DeepFaune) :

    models/<tâche>/detector.onnx     détecteur YOLO (animal / personne / véhicule)
    models/<tâche>/classifier.onnx   classifieur d'espèce sur l'animal recadré
    models/<tâche>/meta.json

Ou, pour un détecteur seul (`"pipeline": "detect"`, fumée avec Pyronear) :

    models/<tâche>/detector.onnx     détecteur YOLO à une classe
    models/<tâche>/meta.json

Ou, pour SpeciesNet (`"pipeline": "speciesnet"`, faune de Guyane) :

    models/fauna-guyane/detector.onnx     MegaDetector v5
    models/fauna-guyane/classifier.onnx   classifieur SpeciesNet
    models/fauna-guyane/speciesnet.json   taxonomie et espèces interdites dans le pays
    models/fauna-guyane/meta.json         avec un bloc "region" (zone couverte)

Un dossier `<tâche>-<région>/` complète le modèle de la tâche : la position
de la photo choisit lequel l'analyse (RegionalModels).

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

from . import detection as det
from . import preprocess as pp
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


PIPELINE_DETECT_CLASSIFY = "detect_classify"
PIPELINE_DETECT = "detect"


class YoloDetector:
    """Détecteur YOLO exporté en ONNX (paramètres : bloc "detector" de meta.json)."""

    def __init__(self, path: Path, params: dict[str, Any]):
        import onnxruntime as ort

        self.params = {**det.DETECTOR_DEFAULTS, **params}
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, img) -> list[det.Detection]:
        lb = det.letterbox(img, self.params)
        raw = self.session.run(None, {self.input_name: lb.array})[0]
        if self.params.get("format") == "yolov5":  # MegaDetector v5 (SpeciesNet)
            size = (lb.array.shape[3], lb.array.shape[2])
            return det.decode_yolov5(raw, img.size, size, float(self.params["min_conf"]))
        return det.decode_yolo(raw, lb, img.size, float(self.params["min_conf"]))


def _with_person(info: dict[str, Any], found: list[det.Detection], params: dict[str, Any], img) -> dict[str, Any]:
    """Ajoute à `info` la personne vue par le détecteur de faune : {"person": {"confidence", "box"}}."""
    person = det.best_person(found, det.person_class(params), int(params["animal_class"]))
    if person is not None:
        info["person"] = {"confidence": person.confidence, "box": det.normalized_box(person.box, img.size)}
    return info


class DetectPipeline:
    """Détecteur seul (fumée avec Pyronear) : la boîte la plus sûre donne le résultat.

    labels = [background, <objet>] ; probabilités = [1 - confiance, confiance]
    de la meilleure boîte de la classe `target_class`. Comme le logiciel
    Pyronear, on ignore les boîtes plus larges que `max_box_width` (fraction
    de la largeur de l'image) : ce sont presque toujours des nuages ou du
    brouillard, pas un départ de feu.
    """

    demo = False

    def __init__(self, folder: Path, meta: ModelMeta):
        if len(meta.labels) != 2 or meta.labels[0] != BACKGROUND:
            raise ValueError(f"{folder}: un détecteur seul attend labels = ['{BACKGROUND}', '<objet>']")
        self.meta = meta
        params = dict(meta.extra.get("detector", {}))
        path = folder / params.get("file", "detector.onnx")
        if not path.is_file():
            raise FileNotFoundError(f"pipeline {meta.task} : fichier introuvable {path}")
        self.detector = YoloDetector(path, params)
        self.target_class = int(params.get("target_class", 0))
        self.max_box_width = float(params.get("max_box_width", 1.0))

    def predict(self, batch: np.ndarray) -> np.ndarray:
        raise TypeError("un détecteur analyse une image entière : utiliser predict_image")

    def predict_image(self, img) -> tuple[np.ndarray, dict[str, Any]]:
        width = img.size[0]
        best = next((d for d in self.detector(img)  # déjà triées par confiance
                     if d.cls == self.target_class and (d.box[2] - d.box[0]) < self.max_box_width * width),
                    None)
        if best is None:
            return np.array([1.0, 0.0], dtype=np.float32), {}
        scores = np.array([1.0 - best.confidence, best.confidence], dtype=np.float32)
        return scores, {"box": det.normalized_box(best.box, img.size)}


class DetectClassifyPipeline:
    """Détecteur puis classifieur (DeepFaune) : trouve l'animal, le recadre, nomme l'espèce.

    Les probabilités renvoyées combinent les deux étapes :
    - pas d'animal sûr (confiance du détecteur sous `threshold`) -> background = 1 ;
    - sinon, espèce = confiance du détecteur × probabilité du classifieur et
      background = 1 - confiance du détecteur.
    Un animal mal cadré ou une espèce douteuse donnent ainsi une confiance
    plus faible, que les seuils de la tâche transforment en « à vérifier ».
    """

    demo = False

    def __init__(self, folder: Path, meta: ModelMeta):
        import onnxruntime as ort

        if not meta.labels or meta.labels[0] != BACKGROUND:
            raise ValueError(f"{folder}: la première classe d'un pipeline doit être '{BACKGROUND}'")
        self.meta = meta
        self.detector_params = {**det.DETECTOR_DEFAULTS, **meta.extra.get("detector", {})}
        self.classifier_params = dict(meta.extra.get("classifier", {}))
        paths = [folder / self.detector_params.get("file", "detector.onnx"),
                 folder / self.classifier_params.get("file", "classifier.onnx")]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"pipeline {meta.task} : fichier(s) introuvable(s) {', '.join(missing)} "
                                    "(lancer training/export_deepfaune.py)")
        self.detector = YoloDetector(paths[0], self.detector_params)
        self.classifier = ort.InferenceSession(str(paths[1]), providers=["CPUExecutionProvider"])
        n_out = (self.classifier.get_outputs()[0].shape or [None])[-1]
        if isinstance(n_out, int) and n_out != len(meta.labels) - 1:
            raise ValueError(f"{folder}: le classifieur a {n_out} sorties mais meta.json liste "
                             f"{len(meta.labels) - 1} espèces (hors {BACKGROUND})")

    def predict(self, batch: np.ndarray) -> np.ndarray:
        raise TypeError("un pipeline détecteur + classifieur analyse une image entière : utiliser predict_image")

    def detect(self, img) -> tuple[list[det.Detection], det.Detection | None]:
        found = self.detector(img)
        best = det.best_animal(found, float(self.detector_params["threshold"]),
                               int(self.detector_params["animal_class"]))
        return found, best

    def classify(self, crop) -> np.ndarray:
        """Probabilités des espèces (sans background) pour un animal recadré."""
        x = pp.image_to_array(crop, self.classifier_params.get("preprocess", {}))[np.newaxis]
        out = self.classifier.run(None, {self.classifier.get_inputs()[0].name: x})[0]
        if out.ndim != 2 or out.shape[1] != len(self.meta.labels) - 1:
            raise ValueError(f"sortie du classifieur de forme {out.shape}")
        return out[0] if self.classifier_params.get("output") == "probabilities" else softmax(out)[0]

    def predict_image(self, img) -> tuple[np.ndarray, dict[str, Any]]:
        scores = np.zeros(len(self.meta.labels), dtype=np.float32)
        found, best = self.detect(img)
        info = _with_person({}, found, self.detector_params, img)
        if best is None:
            scores[0] = 1.0
            return scores, info
        species = self.classify(det.crop_square(img, best.box))
        scores[0] = 1.0 - best.confidence
        scores[1:] = best.confidence * species
        return scores, {**info, "box": det.normalized_box(best.box, img.size)}


class SpeciesNetPipeline:
    """MegaDetector v5 + classifieur SpeciesNet + règles de l'ensemble (faune de Guyane).

    Détails dans `speciesnet.py`. Probabilités renvoyées : le nom choisi par
    l'ensemble reçoit son score, `background` le reste. Vide, humain,
    véhicule ou « inconnu » -> background = 1 : rien pour la tâche faune (la
    personne vue par MegaDetector est signalée à part, voir analysis.person_result).
    """

    demo = False

    def __init__(self, folder: Path, meta: ModelMeta):
        import onnxruntime as ort

        from . import speciesnet as sn

        if not meta.labels or meta.labels[0] != BACKGROUND:
            raise ValueError(f"{folder}: la première classe d'un pipeline doit être '{BACKGROUND}'")
        self.meta = meta
        self.detector_params = {**det.DETECTOR_DEFAULTS, **meta.extra.get("detector", {})}
        self.classifier_params = dict(meta.extra.get("classifier", {}))
        paths = [folder / self.detector_params.get("file", "detector.onnx"),
                 folder / self.classifier_params.get("file", "classifier.onnx"),
                 folder / self.classifier_params.get("tables", "speciesnet.json")]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"pipeline {meta.task} : fichier(s) introuvable(s) {', '.join(missing)} "
                                    "(lancer training/export_speciesnet.py)")
        self.detector = YoloDetector(paths[0], self.detector_params)
        self.classifier = ort.InferenceSession(str(paths[1]), providers=["CPUExecutionProvider"])
        self.tables = sn.Tables.load(paths[2])
        n_out = (self.classifier.get_outputs()[0].shape or [None])[-1]
        if isinstance(n_out, int) and n_out != len(self.tables.class_names):
            raise ValueError(f"{folder}: le classifieur a {n_out} sorties mais speciesnet.json "
                             f"en décrit {len(self.tables.class_names)}")
        self.index = {name: i for i, name in enumerate(meta.labels)}
        unknown = [n for n in self.tables.outputs() if n not in self.index]
        if unknown:
            raise ValueError(f"{folder}: meta.json ne liste pas {len(unknown)} sortie(s) possible(s), "
                             f"par exemple {unknown[:3]}")

    def predict(self, batch: np.ndarray) -> np.ndarray:
        raise TypeError("un pipeline détecteur + classifieur analyse une image entière : utiliser predict_image")

    def classify(self, crop: np.ndarray) -> np.ndarray:
        """Probabilités des 2 509 classes de SpeciesNet pour un recadrage (480, 480, 3)."""
        x = crop[np.newaxis].astype(np.float32)
        out = self.classifier.run(None, {self.classifier.get_inputs()[0].name: x})[0]
        if out.ndim != 2 or out.shape[1] != len(self.tables.class_names):
            raise ValueError(f"sortie du classifieur de forme {out.shape}")
        return softmax(out)[0]

    def analyse(self, img, found: list[det.Detection] | None = None):
        """(détection retenue ou None, résultat de l'ensemble ou None) : utile à la vérification de l'export."""
        from . import speciesnet as sn

        best = sn.best_detection(self.detector(img) if found is None else found,
                                 int(self.detector_params["animal_class"]),
                                 float(self.detector_params.get("classify_threshold", sn.DETECTION_THRESHOLD)))
        if best is None:
            return None, None
        probs = self.classify(sn.crop_for_classifier(img, best.box))
        return best, sn.combine(probs, sn.DETECTOR_LABELS[best.cls], best.confidence, self.tables)

    def predict_image(self, img) -> tuple[np.ndarray, dict[str, Any]]:
        scores = np.zeros(len(self.meta.labels), dtype=np.float32)
        found = self.detector(img)
        info = _with_person({}, found, self.detector_params, img)
        best, outcome = self.analyse(img, found)
        idx = self.index.get(outcome.name) if outcome is not None else None
        if idx is None or idx == 0:  # rien, vide, humain, véhicule, inconnu
            scores[0] = 1.0
            return scores, info
        scores[idx] = outcome.score
        scores[0] = 1.0 - outcome.score
        return scores, {**info, "box": det.normalized_box(best.box, img.size)}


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


PIPELINE_SPECIESNET = "speciesnet"
PIPELINES = {PIPELINE_DETECT_CLASSIFY: DetectClassifyPipeline, PIPELINE_DETECT: DetectPipeline,
             PIPELINE_SPECIESNET: SpeciesNetPipeline}
EXPORT_SCRIPT = {"fauna": "training/export_deepfaune.py", "smoke": "training/import_pyronear.py",
                 "fauna-guyane": "training/export_speciesnet.py"}


def _missing_pipeline_files(folder: Path, meta: ModelMeta, pipeline: str) -> list[str]:
    names = [meta.extra.get("detector", {}).get("file", "detector.onnx")]
    if pipeline in (PIPELINE_DETECT_CLASSIFY, PIPELINE_SPECIESNET):
        names.append(meta.extra.get("classifier", {}).get("file", "classifier.onnx"))
    if pipeline == PIPELINE_SPECIESNET:
        names.append(meta.extra.get("classifier", {}).get("tables", "speciesnet.json"))
    return [str(folder / n) for n in names if not (folder / n).is_file()]


@dataclass(frozen=True)
class Region:
    """Zone géographique d'un modèle régional (bloc "region" de meta.json)."""

    name: str
    lat: tuple[float, float]
    lon: tuple[float, float]
    country: str | None = None

    @classmethod
    def from_meta(cls, raw: dict[str, Any], where: Path) -> "Region":
        try:
            lat, lon = (float(v) for v in raw["lat"]), (float(v) for v in raw["lon"])
            region = cls(str(raw["name"]), tuple(sorted(lat)), tuple(sorted(lon)), raw.get("country"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{where}: bloc region invalide ({exc})") from exc
        if len(region.lat) != 2 or len(region.lon) != 2:
            raise ValueError(f"{where}: region.lat et region.lon attendent [min, max]")
        return region

    def contains(self, lat: float | None, lon: float | None) -> bool:
        if lat is None or lon is None:
            return False
        return self.lat[0] <= lat <= self.lat[1] and self.lon[0] <= lon <= self.lon[1]

    def to_dict(self) -> dict[str, Any]:
        d = {"lat": list(self.lat), "lon": list(self.lon)}
        return d | ({"country": self.country} if self.country else {})


class RegionalModels:
    """Modèle par défaut + modèles régionaux, choisis selon la position de la photo.

    Faune : DeepFaune en métropole (par défaut), SpeciesNet en Guyane. Une
    photo sans position passe dans le modèle par défaut.
    """

    def __init__(self, default: Classifier | None, regional: list[tuple[Region, Classifier]]):
        if not regional:
            raise ValueError("RegionalModels sans modèle régional")
        self.default = default
        self.regional = regional

    @property
    def meta(self) -> ModelMeta:
        return (self.default or self.regional[0][1]).meta

    @property
    def demo(self) -> bool:
        return self.default.demo if self.default is not None else False

    def select(self, lat: float | None, lon: float | None) -> Classifier | None:
        for region, model in self.regional:
            if region.contains(lat, lon):
                return model
        return self.default


def _load_folder(folder: Path, task: str) -> Classifier | None:
    """Modèle d'un dossier, ou None s'il n'y en a pas (fichiers manquants signalés dans le journal)."""
    onnx_path, meta_path = folder / "model.onnx", folder / "meta.json"
    meta = ModelMeta.load(meta_path) if meta_path.is_file() else None
    pipeline = meta.extra.get("pipeline") if meta is not None else None
    if pipeline and pipeline not in PIPELINES:
        raise ValueError(f"{meta_path}: pipeline inconnu ({pipeline})")
    missing = _missing_pipeline_files(folder, meta, pipeline) if pipeline else []
    if missing:
        # les gros .onnx ne sont pas dans git : un dépôt fraîchement cloné n'a que meta.json
        log.warning("%s : %s introuvable(s) (lancer %s)", folder.name, ", ".join(missing),
                    EXPORT_SCRIPT.get(folder.name, "le script d'export"))
        return None
    if meta is None or not (pipeline or onnx_path.is_file()):
        return None
    if meta.task != task or meta.kind != TASK_MEDIA[task]:
        raise ValueError(f"{meta_path}: tâche/type incohérents ({meta.task}/{meta.kind})")
    if pipeline:
        if meta.kind != "image":
            raise ValueError(f"{meta_path}: un pipeline avec détecteur analyse des images")
        model = PIPELINES[pipeline](folder, meta)
    else:
        model = OnnxClassifier(onnx_path, meta)
    log.info("modèle %s chargé (version %s, %d classes%s)", folder.name, meta.version, len(meta.labels),
             f", pipeline {pipeline}" if pipeline else "")
    return model


def load_models(models_dir: Path, demo: bool = False) -> dict[str, Classifier]:
    """Charge un modèle par tâche. Une tâche sans modèle (et hors mode démo) est désactivée.

    Les dossiers `<tâche>-<région>/` dont meta.json a un bloc "region"
    (faune de Guyane : `fauna-guyane/`) s'ajoutent au modèle de la tâche :
    la position de la photo choisit lequel l'analyse (voir RegionalModels).
    """
    models: dict[str, Classifier] = {}
    for task in TASKS:
        model = _load_folder(models_dir / task, task)
        if model is None and demo:
            model = DemoClassifier(task)
            log.warning("tâche %s : aucun modèle, faux modèle de démonstration utilisé", task)
        elif model is None:
            log.warning("tâche %s : pas de modèle dans %s", task, models_dir / task)

        regional = []
        for folder in sorted(models_dir.glob(f"{task}-*")):
            meta_path = folder / "meta.json"
            if not folder.is_dir() or not meta_path.is_file():
                continue
            raw_region = ModelMeta.load(meta_path).extra.get("region")
            if raw_region is None:
                log.warning("%s : pas de bloc region dans meta.json, dossier ignoré", folder.name)
                continue
            region = Region.from_meta(raw_region, meta_path)
            regional_model = _load_folder(folder, task)
            if regional_model is not None:
                regional.append((region, regional_model))
                log.info("tâche %s : modèle %s pour la région %s", task, folder.name, region.name)

        if regional:
            models[task] = RegionalModels(model, regional)
        elif model is not None:
            models[task] = model
        else:
            log.warning("tâche %s désactivée", task)
    return models
