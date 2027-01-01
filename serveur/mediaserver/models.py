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

from . import detection
from . import preprocess
from .config import TASK_MEDIA, TASKS

log = logging.getLogger(__name__)

BACKGROUND = "background"


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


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
            extra={key: value for key, value in raw.items() if key not in known},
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
        output_count = out_shape[-1] if out_shape else None
        if isinstance(output_count, int) and output_count != len(meta.labels):
            raise ValueError(
                f"{model_path}: le modèle a {output_count} sorties mais meta.json liste {len(meta.labels)} classes"
            )

    def predict(self, batch: np.ndarray) -> np.ndarray:
        output = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        if output.ndim != 2 or output.shape[1] != len(self.meta.labels):
            raise ValueError(f"sortie du modèle {self.meta.task} de forme {output.shape}, "
                             f"{len(self.meta.labels)} classes attendues")
        return output if self.meta.output == "probabilities" else softmax(output)


PIPELINE_DETECT_CLASSIFY = "detect_classify"
PIPELINE_DETECT = "detect"


class YoloDetector:
    """Détecteur YOLO exporté en ONNX (paramètres : bloc "detector" de meta.json)."""

    def __init__(self, path: Path, params: dict[str, Any]):
        import onnxruntime as ort

        self.params = {**detection.DETECTOR_DEFAULTS, **params}
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image) -> list[detection.Detection]:
        letterboxed = detection.letterbox(image, self.params)
        raw = self.session.run(None, {self.input_name: letterboxed.array})[0]
        if self.params.get("format") == "yolov5":  # MegaDetector v5 (SpeciesNet)
            size = (letterboxed.array.shape[3], letterboxed.array.shape[2])
            return detection.decode_yolov5(raw, image.size, size, float(self.params["min_conf"]))
        return detection.decode_yolo(raw, letterboxed, image.size, float(self.params["min_conf"]))


class ImagePipeline:
    """Base des pipelines avec détecteur : fichiers du dossier, paramètres, sessions ONNX.

    `files` liste les fichiers nécessaires : (bloc de meta.json, clé, nom par défaut).
    """

    demo = False
    files: tuple[tuple[str, str, str], ...] = (("detector", "file", "detector.onnx"),)

    def __init__(self, folder: Path, meta: ModelMeta):
        if not meta.labels or meta.labels[0] != BACKGROUND:
            raise ValueError(f"{folder}: la première classe d'un pipeline doit être '{BACKGROUND}'")
        missing = self.missing_files(folder, meta)
        if missing:
            raise FileNotFoundError(f"pipeline {meta.task} : fichier(s) introuvable(s) {', '.join(missing)}")
        self.meta = meta
        self.paths = self.file_paths(folder, meta)
        self.detector_params = {**detection.DETECTOR_DEFAULTS, **meta.extra.get("detector", {})}
        self.detector = YoloDetector(self.paths[0], self.detector_params)

    @classmethod
    def file_paths(cls, folder: Path, meta: ModelMeta) -> list[Path]:
        return [folder / meta.extra.get(block, {}).get(key, default) for block, key, default in cls.files]

    @classmethod
    def missing_files(cls, folder: Path, meta: ModelMeta) -> list[str]:
        return [str(path) for path in cls.file_paths(folder, meta) if not path.is_file()]

    def _load_classifier(self, n_classes: int) -> None:
        """Ouvre le classifieur (deuxième fichier) et vérifie son nombre de sorties."""
        import onnxruntime as ort

        self.classifier_params = dict(self.meta.extra.get("classifier", {}))
        self.classifier = ort.InferenceSession(str(self.paths[1]), providers=["CPUExecutionProvider"])
        self.n_classes = n_classes
        output_count = (self.classifier.get_outputs()[0].shape or [None])[-1]
        if isinstance(output_count, int) and output_count != n_classes:
            raise ValueError(f"{self.paths[1]}: le classifieur a {output_count} sorties, "
                             f"{n_classes} classes attendues")

    def _run_classifier(self, batch: np.ndarray) -> np.ndarray:
        """Probabilités du classifieur pour une seule image (1, ...)."""
        output = self.classifier.run(None, {self.classifier.get_inputs()[0].name: batch})[0]
        if output.ndim != 2 or output.shape[1] != self.n_classes:
            raise ValueError(f"sortie du classifieur de forme {output.shape}")
        return output[0] if self.classifier_params.get("output") == "probabilities" else softmax(output)[0]

    def _person_info(self, found: list[detection.Detection], image) -> dict[str, Any]:
        """Personne vue par le détecteur de faune : {"person": {"confidence", "box"}}, sinon {}."""
        person = detection.best_person(found, detection.person_class(self.detector_params),
                                       int(self.detector_params["animal_class"]))
        if person is None:
            return {}
        return {"person": {"confidence": person.confidence, "box": detection.normalized_box(person.box, image.size)}}

    def predict(self, batch: np.ndarray) -> np.ndarray:
        raise TypeError("un pipeline avec détecteur analyse une image entière : utiliser predict_image")


class DetectPipeline(ImagePipeline):
    """Détecteur seul (fumée avec Pyronear) : la boîte la plus sûre donne le résultat.

    labels = [background, <objet>] ; probabilités = [1 - confiance, confiance]
    de la meilleure boîte de la classe `target_class`. Comme le logiciel
    Pyronear, on ignore les boîtes plus larges que `max_box_width` (fraction
    de la largeur de l'image) : ce sont presque toujours des nuages ou du
    brouillard, pas un départ de feu.
    """

    def __init__(self, folder: Path, meta: ModelMeta):
        if len(meta.labels) != 2 or meta.labels[0] != BACKGROUND:
            raise ValueError(f"{folder}: un détecteur seul attend labels = ['{BACKGROUND}', '<objet>']")
        super().__init__(folder, meta)
        self.target_class = int(self.detector_params.get("target_class", 0))
        self.max_box_width = float(self.detector_params.get("max_box_width", 1.0))

    def predict_image(self, image) -> tuple[np.ndarray, dict[str, Any]]:
        width = image.size[0]
        best = next((detected for detected in self.detector(image)  # déjà triées par confiance
                     if detected.cls == self.target_class
                     and (detected.box[2] - detected.box[0]) < self.max_box_width * width),
                    None)
        if best is None:
            return np.array([1.0, 0.0], dtype=np.float32), {}
        scores = np.array([1.0 - best.confidence, best.confidence], dtype=np.float32)
        return scores, {"box": detection.normalized_box(best.box, image.size)}


class DetectClassifyPipeline(ImagePipeline):
    """Détecteur puis classifieur (DeepFaune) : trouve l'animal, le recadre, nomme l'espèce.

    Les probabilités renvoyées combinent les deux étapes :
    - pas d'animal sûr (confiance du détecteur sous `threshold`) -> background = 1 ;
    - sinon, espèce = confiance du détecteur × probabilité du classifieur et
      background = 1 - confiance du détecteur.
    Un animal mal cadré ou une espèce douteuse donnent ainsi une confiance
    plus faible, que les seuils de la tâche transforment en « à vérifier ».
    """

    files = ImagePipeline.files + (("classifier", "file", "classifier.onnx"),)

    def __init__(self, folder: Path, meta: ModelMeta):
        super().__init__(folder, meta)
        self._load_classifier(len(meta.labels) - 1)  # le classifieur ne connaît pas background

    def detect(self, image) -> tuple[list[detection.Detection], detection.Detection | None]:
        found = self.detector(image)
        best = detection.best_animal(found, float(self.detector_params["threshold"]),
                                     int(self.detector_params["animal_class"]))
        return found, best

    def classify(self, crop) -> np.ndarray:
        """Probabilités des espèces (sans background) pour un animal recadré."""
        batch = preprocess.image_to_array(crop, self.classifier_params.get("preprocess", {}))[np.newaxis]
        return self._run_classifier(batch)

    def predict_image(self, image) -> tuple[np.ndarray, dict[str, Any]]:
        scores = np.zeros(len(self.meta.labels), dtype=np.float32)
        found, best = self.detect(image)
        info = self._person_info(found, image)
        if best is None:
            scores[0] = 1.0
            return scores, info
        species = self.classify(detection.crop_square(image, best.box))
        scores[0] = 1.0 - best.confidence
        scores[1:] = best.confidence * species
        return scores, {**info, "box": detection.normalized_box(best.box, image.size)}


class SpeciesNetPipeline(ImagePipeline):
    """MegaDetector v5 + classifieur SpeciesNet + règles de l'ensemble (faune de Guyane).

    Détails dans `speciesnet.py`. Probabilités renvoyées : le nom choisi par
    l'ensemble reçoit son score, `background` le reste. Vide, humain,
    véhicule ou « inconnu » -> background = 1 : rien pour la tâche faune (la
    personne vue par MegaDetector est signalée à part, voir analysis.person_result).
    """

    files = DetectClassifyPipeline.files + (("classifier", "tables", "speciesnet.json"),)

    def __init__(self, folder: Path, meta: ModelMeta):
        from . import speciesnet

        super().__init__(folder, meta)
        self.tables = speciesnet.Tables.load(self.paths[2])
        self._load_classifier(len(self.tables.class_names))
        self.index = {name: index for index, name in enumerate(meta.labels)}
        unknown = [name for name in self.tables.outputs() if name not in self.index]
        if unknown:
            raise ValueError(f"{folder}: meta.json ne liste pas {len(unknown)} sortie(s) possible(s), "
                             f"par exemple {unknown[:3]}")

    def classify(self, crop: np.ndarray) -> np.ndarray:
        """Probabilités des 2 509 classes de SpeciesNet pour un recadrage (480, 480, 3)."""
        return self._run_classifier(crop[np.newaxis].astype(np.float32))

    def analyse(self, image, found: list[detection.Detection] | None = None):
        """(détection retenue ou None, résultat de l'ensemble ou None) : utile à la vérification de l'export."""
        from . import speciesnet

        if found is None:
            found = self.detector(image)
        threshold = float(self.detector_params.get("classify_threshold", speciesnet.DETECTION_THRESHOLD))
        best = detection.best_animal(found, threshold, int(self.detector_params["animal_class"]), inclusive=True)
        if best is None:
            return None, None
        probabilities = self.classify(speciesnet.crop_for_classifier(image, best.box))
        detector_label = speciesnet.DETECTOR_LABELS[best.cls]
        return best, speciesnet.combine(probabilities, detector_label, best.confidence, self.tables)

    def predict_image(self, image) -> tuple[np.ndarray, dict[str, Any]]:
        scores = np.zeros(len(self.meta.labels), dtype=np.float32)
        found = self.detector(image)
        info = self._person_info(found, image)
        best, outcome = self.analyse(image, found)
        label_index = self.index.get(outcome.name) if outcome is not None else None
        if label_index is None or label_index == 0:  # rien, vide, humain, véhicule, inconnu
            scores[0] = 1.0
            return scores, info
        scores[label_index] = outcome.score
        scores[0] = 1.0 - outcome.score
        return scores, {**info, "box": detection.normalized_box(best.box, image.size)}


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
            generator = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            logits = generator.normal(0.0, 1.0, len(self.meta.labels))
            logits[generator.integers(len(logits))] += 3.0  # une classe nettement en tête
            rows.append(logits)
        return softmax(np.asarray(rows, dtype=np.float32))


PIPELINE_SPECIESNET = "speciesnet"
PIPELINES = {PIPELINE_DETECT_CLASSIFY: DetectClassifyPipeline, PIPELINE_DETECT: DetectPipeline,
             PIPELINE_SPECIESNET: SpeciesNetPipeline}
EXPORT_SCRIPT = {"fauna": "training/export_deepfaune.py", "smoke": "training/import_pyronear.py",
                 "fauna-guyane": "training/export_speciesnet.py"}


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
            lat, lon = (float(value) for value in raw["lat"]), (float(value) for value in raw["lon"])
            region = cls(str(raw["name"]), tuple(sorted(lat)), tuple(sorted(lon)), raw.get("country"))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{where}: bloc region invalide ({error})") from error
        if len(region.lat) != 2 or len(region.lon) != 2:
            raise ValueError(f"{where}: region.lat et region.lon attendent [min, max]")
        return region

    def contains(self, lat: float | None, lon: float | None) -> bool:
        if lat is None or lon is None:
            return False
        return self.lat[0] <= lat <= self.lat[1] and self.lon[0] <= lon <= self.lon[1]

    def to_dict(self) -> dict[str, Any]:
        fields = {"lat": list(self.lat), "lon": list(self.lon)}
        return fields | ({"country": self.country} if self.country else {})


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
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        return None
    meta = ModelMeta.load(meta_path)
    pipeline = meta.extra.get("pipeline")

    # les fichiers du modèle sont-ils là ?
    if pipeline:
        if pipeline not in PIPELINES:
            raise ValueError(f"{meta_path}: pipeline inconnu ({pipeline})")
        missing = PIPELINES[pipeline].missing_files(folder, meta)
        if missing:
            # les gros .onnx ne sont pas dans git : un dépôt fraîchement cloné n'a que meta.json
            log.warning("%s : %s introuvable(s) (lancer %s)", folder.name, ", ".join(missing),
                        EXPORT_SCRIPT.get(folder.name, "le script d'export"))
            return None
    elif not (folder / "model.onnx").is_file():
        return None

    # meta.json correspond-il à la tâche ?
    if meta.task != task or meta.kind != TASK_MEDIA[task]:
        raise ValueError(f"{meta_path}: tâche/type incohérents ({meta.task}/{meta.kind})")
    if pipeline and meta.kind != "image":
        raise ValueError(f"{meta_path}: un pipeline avec détecteur analyse des images")

    model = PIPELINES[pipeline](folder, meta) if pipeline else OnnxClassifier(folder / "model.onnx", meta)
    log.info("modèle %s chargé (version %s, %d classes%s)", folder.name, meta.version, len(meta.labels),
             f", pipeline {pipeline}" if pipeline else "")
    return model


def _load_regional(models_dir: Path, task: str) -> list[tuple[Region, Classifier]]:
    """Modèles régionaux d'une tâche : dossiers `<tâche>-<région>/` dont meta.json a un bloc "region"."""
    regional = []
    for meta_path in sorted(models_dir.glob(f"{task}-*/meta.json")):
        folder = meta_path.parent
        raw_region = ModelMeta.load(meta_path).extra.get("region")
        if raw_region is None:
            log.warning("%s : pas de bloc region dans meta.json, dossier ignoré", folder.name)
            continue
        region = Region.from_meta(raw_region, meta_path)
        model = _load_folder(folder, task)
        if model is not None:
            regional.append((region, model))
            log.info("tâche %s : modèle %s pour la région %s", task, folder.name, region.name)
    return regional


def load_models(models_dir: Path, demo: bool = False) -> dict[str, Classifier]:
    """Charge un modèle par tâche. Une tâche sans modèle (et hors mode démo) est désactivée.

    Les modèles régionaux (faune de Guyane : `fauna-guyane/`) s'ajoutent au
    modèle de la tâche : la position de la photo choisit lequel l'analyse
    (voir RegionalModels).
    """
    models: dict[str, Classifier] = {}
    for task in TASKS:
        model = _load_folder(models_dir / task, task)
        if model is None and demo:
            model = DemoClassifier(task)
            log.warning("tâche %s : aucun modèle, faux modèle de démonstration utilisé", task)
        elif model is None:
            log.warning("tâche %s : pas de modèle dans %s", task, models_dir / task)

        regional = _load_regional(models_dir, task)
        if regional:
            models[task] = RegionalModels(model, regional)
        elif model is not None:
            models[task] = model
        else:
            log.warning("tâche %s désactivée", task)
    return models
