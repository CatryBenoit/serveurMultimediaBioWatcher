"""SpeciesNet (Google) en numpy : faune de Guyane.

DeepFaune ne connaît que la faune d'Europe. Pour la Guyane, le serveur
utilise SpeciesNet (google/cameratrapai, licence Apache-2.0) :

1. MegaDetector v5 trouve les animaux (détecteur YOLOv5, 1280 px) ;
2. la meilleure boîte d'animal est recadrée (sans la rendre carrée) puis
   redimensionnée en 480 × 480 pour le classifieur EfficientNetV2-M
   (2 509 classes : espèces, genres, familles... et blank / human / vehicle) ;
3. l'« ensemble » de SpeciesNet combine détecteur et classifieur avec des
   seuils fixes, retire les espèces absentes du pays (« geofence » :
   pas de tigre en Guyane) et remonte au genre ou à la famille quand
   l'espèce est douteuse.

Ce module reproduit les étapes 2 et 3 (`speciesnet/classifier.py`,
`ensemble_prediction_combiner.py`, `geofence_utils.py` de speciesnet 5.0).
Le pays est fixé à l'export : `training/export_speciesnet.py` précalcule dans
`speciesnet.json` la taxonomie et la liste des classes interdites dans ce
pays, puis vérifie que ce code donne les mêmes réponses que SpeciesNet.

Une seule boîte est classée : la plus sûre parmi les animaux. SpeciesNet
classe toutes les boîtes, mais le serveur ne renvoie qu'un résultat par photo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import detection

IMG_SIZE = 480
ROLLUP_THRESHOLD = 0.65          # constants.ROLLUP_THRESHOLD
DETECTION_THRESHOLD = 0.1        # constants.DEFAULT_DETECTION_THRESHOLD_FOR_CLASSIFICATION
OUTPUT_NUM_DECIMALS = 5          # constants.OUTPUT_NUM_DECIMALS : SpeciesNet arrondit les boîtes avant de recadrer
ROLLUP_LEVELS = ("genus", "family", "order", "class", "kingdom")
GEOFENCE_LEVELS = ("family", "order", "class", "kingdom")

# classes du détecteur MegaDetector v5 (0 animal, 1 personne, 2 véhicule) -> étiquettes de l'ensemble
DETECTOR_LABELS = ("animal", "human", "vehicle")

# résultats de l'ensemble qui ne sont pas un animal : « rien à signaler » pour la tâche faune
NOT_FAUNA = ("blank", "human", "vehicle", "unknown")


@dataclass
class Outcome:
    """Résultat de l'ensemble pour une boîte : nom de sortie, score, règle appliquée."""

    name: str
    score: float
    source: str


class Tables:
    """Taxonomie et règles géographiques précalculées par l'export (speciesnet.json)."""

    def __init__(self, raw: dict[str, Any]):
        self.country = raw["country"]
        self.class_names: list[str] = list(raw["class_names"])          # un nom de sortie par sortie du classifieur
        self.taxon_names: list[str] = list(raw["taxon_names"])          # taxons des remontées (genre... règne)
        self.levels = {level: tuple(raw["levels"][level]) for level in ROLLUP_LEVELS}  # [début, fin[ dans taxon_names
        n_classes, n_taxa = len(self.class_names), len(self.taxon_names)
        self.membership = np.zeros((n_classes, n_taxa), dtype=np.float32)
        for label_index, taxa in enumerate(raw["class_taxa"]):
            self.membership[label_index, taxa] = 1.0
        self.class_blocked = np.zeros(n_classes, dtype=bool)
        self.class_blocked[raw["blocked_classes"]] = True
        self.taxon_blocked = np.zeros(n_taxa, dtype=bool)
        self.taxon_blocked[raw["blocked_taxa"]] = True
        special = raw["special"]
        self.blank, self.human, self.vehicle = special["blank"], special["human"], special["vehicle"]
        self.animal_name, self.unknown_name = raw["animal_name"], raw["unknown_name"]
        for level, (start, end) in self.levels.items():
            if not 0 <= start <= end <= n_taxa:
                raise ValueError(f"speciesnet.json : niveau {level} hors limites")

    @classmethod
    def load(cls, path: Path) -> "Tables":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def outputs(self) -> list[str]:
        """Tous les noms que l'ensemble peut renvoyer dans ce pays (hors blank / human / vehicle / unknown)."""
        names = [name for index, name in enumerate(self.class_names)
                 if not self.class_blocked[index] and index not in (self.blank, self.human, self.vehicle)]
        names += [name for index, name in enumerate(self.taxon_names) if not self.taxon_blocked[index]]
        names.append(self.animal_name)
        return [name for name in dict.fromkeys(names) if name not in NOT_FAUNA]


def crop_for_classifier(image: Image.Image, box: np.ndarray) -> np.ndarray:
    """Recadrage de SpeciesNet (`always_crop`) : (480, 480, 3) float32 dans [0, 1], RGB.

    Comme `SpeciesNetClassifier.preprocess` : boîte convertie en fractions
    arrondies à 5 décimales, recadrage aux pixels entiers, redimensionnement
    bilinéaire sans anti-crénelage, retour en entiers 8 bits par troncature
    (`convert_image_dtype`), puis division par 255.
    """
    width, height = image.size
    box_left, box_top, box_right, box_bottom = (float(value) for value in box)
    box_width, box_height = (box_right - box_left) / width, (box_bottom - box_top) / height
    left_ratio = round((box_left + box_right) / 2 / width - box_width / 2, OUTPUT_NUM_DECIMALS)
    top_ratio = round((box_top + box_bottom) / 2 / height - box_height / 2, OUTPUT_NUM_DECIMALS)
    box_width, box_height = round(box_width, OUTPUT_NUM_DECIMALS), round(box_height, OUTPUT_NUM_DECIMALS)
    top, left = int(top_ratio * height), int(left_ratio * width)
    pixels = np.asarray(image.convert("RGB"))
    crop = pixels[top:top + int(box_height * height), left:left + int(box_width * width)]
    if crop.size == 0:
        raise ValueError(f"boîte vide après recadrage : {box}")
    resized = detection.resize_bilinear(crop.astype(np.float32) / 255.0, IMG_SIZE, IMG_SIZE)
    as_uint8 = np.clip(resized * np.float32(255.999), 0, 255).astype(np.uint8)  # troncature, comme torchvision
    return as_uint8.astype(np.float32) / 255.0


def _rollup(rollup_scores: np.ndarray, tables: Tables, levels: tuple[str, ...], threshold: float) -> Outcome | None:
    """roll_up_labels_to_first_matching_level : premier niveau dont le meilleur taxon autorisé dépasse le seuil."""
    for level in levels:
        start, end = tables.levels[level]
        best, best_score = None, 0.0
        for taxon_index in range(start, end):  # même ordre que SpeciesNet, égalités départagées pareil
            score = float(rollup_scores[taxon_index])
            if score > best_score and not tables.taxon_blocked[taxon_index]:
                best, best_score = taxon_index, score
        if best is not None and best_score > threshold:
            return Outcome(tables.taxon_names[best], best_score, f"classifier+rollup_to_{level}")
    return None


def _geofence(top_class: int, top_score: float, rollup_scores: np.ndarray, tables: Tables) -> Outcome:
    """geofence_animal_classification : espèce absente du pays -> remontée à la famille ou au-dessus."""
    if not tables.class_blocked[top_class]:
        return Outcome(tables.class_names[top_class], top_score, "classifier")
    rollup = _rollup(rollup_scores, tables, GEOFENCE_LEVELS, top_score - 1e-10)
    if rollup is not None:
        return Outcome(rollup.name, rollup.score, "classifier+geofence+" + rollup.source[len("classifier+"):])
    return Outcome(tables.unknown_name, top_score, "classifier+geofence+rollup_failed")


def combine(probabilities: np.ndarray, detector_label: str, detector_confidence: float, tables: Tables) -> Outcome:
    """combine_predictions de SpeciesNet pour une boîte : probabilités du classifieur + détection."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    top_class = int(np.argmax(probabilities))
    top_score = float(probabilities[top_class])
    top_name = tables.class_names[top_class]
    special = {tables.blank, tables.human, tables.vehicle}

    if detector_label == "human":
        if detector_confidence > 0.7:
            return Outcome("human", detector_confidence, "detector")
        if detector_confidence > 0.2 and top_class in (tables.human, tables.vehicle) and top_score > 0.5:
            return Outcome("human", top_score, "classifier")

    if detector_label == "vehicle":
        if detector_confidence > 0.2 and top_class == tables.human and top_score > 0.5:
            return Outcome("human", top_score, "classifier")
        if detector_confidence > 0.7:
            return Outcome("vehicle", detector_confidence, "detector")
        if detector_confidence > 0.2 and top_class == tables.vehicle and top_score > 0.4:
            return Outcome("vehicle", top_score, "classifier")

    rollup_scores = probabilities @ tables.membership
    if detector_confidence < 0.2 and top_class == tables.blank and top_score > 0.5:
        return Outcome(top_name, top_score, "classifier")
    if top_class == tables.blank and top_score > 0.99:
        return Outcome(top_name, top_score, "classifier")
    if top_class not in special:
        if top_score > 0.8 or (top_score > 0.65 and detector_label == "animal" and detector_confidence > 0.2):
            return _geofence(top_class, top_score, rollup_scores, tables)

    rollup = _rollup(rollup_scores, tables, ROLLUP_LEVELS, ROLLUP_THRESHOLD)
    if rollup is not None:
        return rollup
    if detector_label == "animal" and detector_confidence > 0.5:
        return Outcome(tables.animal_name, detector_confidence, "detector")
    return Outcome(tables.unknown_name, top_score, "classifier")
