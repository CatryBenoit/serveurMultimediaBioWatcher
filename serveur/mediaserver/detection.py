"""Détecteur YOLO (format Ultralytics exporté en ONNX), en numpy uniquement.

Utilisé par le pipeline « détecteur + classifieur » de la faune (DeepFaune) :
le détecteur trouve l'animal, on recadre l'image autour de lui, puis le
classifieur nomme l'espèce.

Le code reproduit le comportement d'Ultralytics (`LetterBox`, `scale_boxes`)
et de DeepFaune (`bestBoxDetection`, `cropSquareCVtoPIL`) : le modèle exporté
voit les mêmes entrées que dans le logiciel d'origine. `training/export_deepfaune.py`
vérifie cette équivalence sur de vraies photos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

DETECTOR_DEFAULTS: dict[str, Any] = {
    "size": 960,         # côté le plus long après redimensionnement (imgsz d'Ultralytics)
    "stride": 32,        # le réseau exige des dimensions multiples du pas
    "auto": True,        # bandes minimales (comme Ultralytics avec un modèle .pt), sinon carré size × size
    "pad_value": 114,    # gris des bandes ajoutées
    "min_conf": 0.25,    # en dessous, une boîte n'existe pas (seuil par défaut d'Ultralytics)
    "threshold": 0.6,    # en dessous, l'image est considérée vide (YOLO_THRES de DeepFaune)
    "animal_class": 0,   # classes du détecteur DeepFaune : 0 animal, 1 personne, 2 véhicule
}


@dataclass
class Letterboxed:
    array: np.ndarray            # (1, 3, H, W) float32 dans [0, 1], RGB
    gain: float                  # facteur de redimensionnement appliqué
    pad: tuple[float, float]     # (gauche, haut) en pixels de l'image redimensionnée


@dataclass
class Detection:
    box: np.ndarray              # (x1, y1, x2, y2) en pixels de l'image d'origine
    confidence: float
    cls: int


def resize_bilinear(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Redimensionnement bilinéaire de type OpenCV (INTER_LINEAR, centres de pixels, sans anti-crénelage).

    Pillow lisse l'image quand il la réduit, OpenCV non : on reproduit OpenCV,
    qu'Ultralytics utilise pour préparer les images du détecteur.
    """
    source_height, source_width = pixels.shape[:2]
    if (source_width, source_height) == (width, height):
        return pixels.astype(np.float32)

    def axis(output_size: int, input_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        positions = (np.arange(output_size, dtype=np.float64) + 0.5) * (input_size / output_size) - 0.5
        positions = np.clip(positions, 0, input_size - 1)
        lower = np.floor(positions).astype(np.int64)
        upper = np.minimum(lower + 1, input_size - 1)
        return lower, upper, (positions - lower).astype(np.float32)

    row_low, row_high, row_weight = axis(height, source_height)
    column_low, column_high, column_weight = axis(width, source_width)
    source = pixels.astype(np.float32)
    top_rows = (source[row_low][:, column_low] * (1 - column_weight)[None, :, None]
                + source[row_low][:, column_high] * column_weight[None, :, None])
    bottom_rows = (source[row_high][:, column_low] * (1 - column_weight)[None, :, None]
                   + source[row_high][:, column_high] * column_weight[None, :, None])
    return top_rows * (1 - row_weight)[:, None, None] + bottom_rows * row_weight[:, None, None]


def letterbox(image: Image.Image, params: dict[str, Any] | None = None) -> Letterboxed:
    """Redimensionne en gardant les proportions et complète par des bandes grises (LetterBox d'Ultralytics)."""
    settings = {**DETECTOR_DEFAULTS, **(params or {})}
    size, stride = int(settings["size"]), int(settings["stride"])
    pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    ratio = min(size / height, size / width)
    new_width, new_height = int(round(width * ratio)), int(round(height * ratio))
    pad_width, pad_height = size - new_width, size - new_height
    if settings["auto"]:
        pad_width, pad_height = pad_width % stride, pad_height % stride
    pad_width, pad_height = pad_width / 2, pad_height / 2

    resized = np.rint(resize_bilinear(pixels, new_width, new_height))  # OpenCV renvoie des entiers 8 bits
    top, bottom = int(round(pad_height - 0.1)), int(round(pad_height + 0.1))
    left, right = int(round(pad_width - 0.1)), int(round(pad_width + 0.1))
    padded = np.pad(resized, ((top, bottom), (left, right), (0, 0)), constant_values=float(settings["pad_value"]))

    output_height, output_width = padded.shape[:2]
    # même calcul que scale_boxes d'Ultralytics, qui repart des dimensions finales
    gain = min(output_height / height, output_width / width)
    padding = (round((output_width - width * gain) / 2 - 0.1), round((output_height - height * gain) / 2 - 0.1))
    array = (padded / 255.0).astype(np.float32).transpose(2, 0, 1)[np.newaxis]
    return Letterboxed(np.ascontiguousarray(array), gain, padding)


def _to_detections(raw_boxes: np.ndarray, scores: np.ndarray, min_conf: float, image_size: tuple[int, int],
                   gain: float, padding: tuple[float, float]) -> list[Detection]:
    """Boîtes (centre, taille) du réseau -> détections dans l'image d'origine, triées par confiance décroissante.

    Pas de suppression des doublons (NMS) : seule la meilleure boîte compte, et
    la NMS garde toujours la boîte la plus sûre de chaque classe.
    """
    classes = scores.argmax(axis=1)
    confidences = scores[np.arange(len(scores)), classes]
    kept = np.flatnonzero(confidences > min_conf)
    kept = kept[np.argsort(-confidences[kept], kind="stable")]

    width, height = image_size
    detections = []
    for index in kept:
        center_x, center_y, box_width, box_height = raw_boxes[index]
        box = np.array([center_x - box_width / 2, center_y - box_height / 2,
                        center_x + box_width / 2, center_y + box_height / 2], dtype=np.float32)
        box[[0, 2]] = np.clip((box[[0, 2]] - padding[0]) / gain, 0, width)
        box[[1, 3]] = np.clip((box[[1, 3]] - padding[1]) / gain, 0, height)
        detections.append(Detection(box=box, confidence=float(confidences[index]), cls=int(classes[index])))
    return detections


def decode_yolo(output: np.ndarray, letterboxed: Letterboxed, image_size: tuple[int, int],
                min_conf: float = DETECTOR_DEFAULTS["min_conf"]) -> list[Detection]:
    """Sortie brute YOLOv8/11 (1, 4 + classes, ancres) -> détections triées par confiance décroissante."""
    predictions = np.asarray(output, dtype=np.float32)
    if predictions.ndim != 3 or predictions.shape[0] != 1 or predictions.shape[1] < 5:
        raise ValueError(f"sortie du détecteur de forme {predictions.shape}, (1, 4 + classes, ancres) attendue")
    predictions = predictions[0].T  # (ancres, 4 + classes)
    return _to_detections(predictions[:, :4], predictions[:, 4:], min_conf, image_size,
                          letterboxed.gain, letterboxed.pad)


def decode_yolov5(output: np.ndarray, image_size: tuple[int, int], letterboxed_size: tuple[int, int],
                  min_conf: float) -> list[Detection]:
    """Sortie brute YOLOv5 (1, ancres, 5 + classes) -> détections triées par confiance décroissante.

    Format de MegaDetector v5 (utilisé par SpeciesNet) : x, y, l, h, objet,
    puis une probabilité par classe ; confiance = objet × classe, comme la
    NMS de YOLOv5. Les boîtes repassent dans l'image d'origine comme le fait
    `scale_coords` de YOLOv5 (bandes non arrondies), puis sont arrondies au
    pixel comme dans SpeciesNet.
    """
    predictions = np.asarray(output, dtype=np.float32)
    if predictions.ndim != 3 or predictions.shape[0] != 1 or predictions.shape[2] < 6:
        raise ValueError(f"sortie du détecteur de forme {predictions.shape}, (1, ancres, 5 + classes) attendue")
    predictions = predictions[0]
    predictions = predictions[predictions[:, 4] > min_conf]
    scores = predictions[:, 5:] * predictions[:, 4:5]

    width, height = image_size
    output_width, output_height = letterboxed_size
    gain = min(output_height / height, output_width / width)
    padding = ((output_width - width * gain) / 2, (output_height - height * gain) / 2)
    detections = _to_detections(predictions[:, :4], scores, min_conf, image_size, gain, padding)
    for detection in detections:
        detection.box = np.round(detection.box)
    return detections


def best_animal(detections: list[Detection], threshold: float, animal_class: int = 0,
                inclusive: bool = False) -> Detection | None:
    """Boîte d'animal la plus sûre au-dessus du seuil, sinon None.

    DeepFaune exige une confiance > seuil, SpeciesNet >= seuil (`inclusive`).
    """
    for detection in detections:  # déjà triées par confiance
        above = detection.confidence >= threshold if inclusive else detection.confidence > threshold
        if detection.cls == animal_class and above:
            return detection
    return None


def person_class(params: dict[str, Any]) -> int | None:
    """Numéro de la classe « personne » d'après `classes` (bloc "detector" de meta.json), sinon None."""
    classes = list(params.get("classes") or ())
    return classes.index("person") if "person" in classes else None


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    """Recouvrement de deux boîtes : intersection / union."""
    overlap_width = min(first[2], second[2]) - max(first[0], second[0])
    overlap_height = min(first[3], second[3]) - max(first[1], second[1])
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    intersection = float(overlap_width * overlap_height)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (float(first_area + second_area) - intersection)


def best_person(detections: list[Detection], person: int | None, animal: int = 0) -> Detection | None:
    """Personne la plus sûre, sinon None.

    Une boîte que le détecteur voit plutôt comme un animal (même endroit,
    confiance au moins égale) est ignorée : un singe n'est pas un humain.
    """
    if person is None:
        return None
    animals = [detection for detection in detections if detection.cls == animal]
    for detection in detections:  # déjà triées par confiance
        if detection.cls != person:
            continue
        looks_like_animal = any(candidate.confidence >= detection.confidence
                                and _iou(candidate.box, detection.box) > 0.5
                                for candidate in animals)
        if not looks_like_animal:
            return detection
    return None


def crop_square(image: Image.Image, box: np.ndarray) -> Image.Image:
    """Recadre autour de la boîte, agrandie pour être carrée (rectangle près des bords), comme DeepFaune."""
    left, top, right, bottom = (float(value) for value in box)
    box_width, box_height = right - left, bottom - top
    if box_width > box_height:
        top, bottom = top - int((box_width - box_height) / 2), bottom + int((box_width - box_height) / 2)
    if box_height > box_width:
        left, right = left - int((box_height - box_width) / 2), right + int((box_height - box_width) / 2)
    pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    crop = pixels[max(0, int(top)):min(int(bottom), height), max(0, int(left)):min(int(right), width)]
    if crop.size == 0:
        raise ValueError(f"boîte vide après recadrage : {box}")
    return Image.fromarray(np.ascontiguousarray(crop))


def normalized_box(box: np.ndarray, image_size: tuple[int, int]) -> list[float]:
    """Boîte en fractions de la largeur / hauteur (0 à 1) : indépendante de la résolution de la photo."""
    width, height = image_size
    return [round(float(box[0]) / width, 4), round(float(box[1]) / height, 4),
            round(float(box[2]) / width, 4), round(float(box[3]) / height, 4)]
