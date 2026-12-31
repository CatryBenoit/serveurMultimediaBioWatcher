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


def resize_bilinear(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Redimensionnement bilinéaire de type OpenCV (INTER_LINEAR, centres de pixels, sans anti-crénelage).

    Pillow lisse l'image quand il la réduit, OpenCV non : on reproduit OpenCV,
    qu'Ultralytics utilise pour préparer les images du détecteur.
    """
    h, w = arr.shape[:2]
    if (w, h) == (width, height):
        return arr.astype(np.float32)

    def axis(n_out: int, n_in: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
        src = np.clip(src, 0, n_in - 1)
        lo = np.floor(src).astype(np.int64)
        hi = np.minimum(lo + 1, n_in - 1)
        return lo, hi, (src - lo).astype(np.float32)

    y0, y1, wy = axis(height, h)
    x0, x1, wx = axis(width, w)
    a = arr.astype(np.float32)
    top = a[y0][:, x0] * (1 - wx)[None, :, None] + a[y0][:, x1] * wx[None, :, None]
    bottom = a[y1][:, x0] * (1 - wx)[None, :, None] + a[y1][:, x1] * wx[None, :, None]
    return top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]


def letterbox(img: Image.Image, params: dict[str, Any] | None = None) -> Letterboxed:
    """Redimensionne en gardant les proportions et complète par des bandes grises (LetterBox d'Ultralytics)."""
    p = {**DETECTOR_DEFAULTS, **(params or {})}
    size, stride = int(p["size"]), int(p["stride"])
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = size - new_w, size - new_h
    if p["auto"]:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2

    resized = np.rint(resize_bilinear(rgb, new_w, new_h))  # OpenCV renvoie des entiers 8 bits
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = np.pad(resized, ((top, bottom), (left, right), (0, 0)), constant_values=float(p["pad_value"]))

    out_h, out_w = padded.shape[:2]
    # même calcul que scale_boxes d'Ultralytics, qui repart des dimensions finales
    gain = min(out_h / h, out_w / w)
    pad = (round((out_w - w * gain) / 2 - 0.1), round((out_h - h * gain) / 2 - 0.1))
    array = (padded / 255.0).astype(np.float32).transpose(2, 0, 1)[np.newaxis]
    return Letterboxed(np.ascontiguousarray(array), gain, pad)


def decode_yolo(output: np.ndarray, lb: Letterboxed, image_size: tuple[int, int],
                min_conf: float = DETECTOR_DEFAULTS["min_conf"]) -> list[Detection]:
    """Sortie brute YOLOv8/11 (1, 4 + classes, ancres) -> détections triées par confiance décroissante.

    Pas de suppression des doublons (NMS) : seule la meilleure boîte compte, et
    la NMS d'Ultralytics garde toujours la boîte la plus sûre de chaque classe.
    """
    preds = np.asarray(output, dtype=np.float32)
    if preds.ndim != 3 or preds.shape[0] != 1 or preds.shape[1] < 5:
        raise ValueError(f"sortie du détecteur de forme {preds.shape}, (1, 4 + classes, ancres) attendue")
    preds = preds[0].T  # (ancres, 4 + classes)
    scores = preds[:, 4:]
    cls = scores.argmax(axis=1)
    conf = scores[np.arange(len(scores)), cls]
    keep = np.flatnonzero(conf > min_conf)
    keep = keep[np.argsort(-conf[keep], kind="stable")]

    w, h = image_size
    detections = []
    for i in keep:
        cx, cy, bw, bh = preds[i, :4]
        box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32)
        box[[0, 2]] = np.clip((box[[0, 2]] - lb.pad[0]) / lb.gain, 0, w)
        box[[1, 3]] = np.clip((box[[1, 3]] - lb.pad[1]) / lb.gain, 0, h)
        detections.append(Detection(box=box, confidence=float(conf[i]), cls=int(cls[i])))
    return detections


def decode_yolov5(output: np.ndarray, image_size: tuple[int, int], letterboxed_size: tuple[int, int],
                  min_conf: float) -> list[Detection]:
    """Sortie brute YOLOv5 (1, ancres, 5 + classes) -> détections triées par confiance décroissante.

    Format de MegaDetector v5 (utilisé par SpeciesNet) : x, y, l, h, objet,
    puis une probabilité par classe ; confiance = objet × classe, comme la
    NMS de YOLOv5. Les boîtes repassent dans l'image d'origine comme le fait
    `scale_coords` de YOLOv5 (bandes non arrondies), puis sont arrondies au
    pixel comme dans SpeciesNet. Pas de NMS : seule la meilleure boîte sert.
    """
    preds = np.asarray(output, dtype=np.float32)
    if preds.ndim != 3 or preds.shape[0] != 1 or preds.shape[2] < 6:
        raise ValueError(f"sortie du détecteur de forme {preds.shape}, (1, ancres, 5 + classes) attendue")
    preds = preds[0]
    preds = preds[preds[:, 4] > min_conf]
    scores = preds[:, 5:] * preds[:, 4:5]
    cls = scores.argmax(axis=1)
    conf = scores[np.arange(len(scores)), cls]
    keep = np.flatnonzero(conf > min_conf)
    keep = keep[np.argsort(-conf[keep], kind="stable")]

    w, h = image_size
    out_w, out_h = letterboxed_size
    gain = min(out_h / h, out_w / w)
    pad_x, pad_y = (out_w - w * gain) / 2, (out_h - h * gain) / 2
    detections = []
    for i in keep:
        cx, cy, bw, bh = preds[i, :4]
        box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32)
        box[[0, 2]] = np.clip((box[[0, 2]] - pad_x) / gain, 0, w)
        box[[1, 3]] = np.clip((box[[1, 3]] - pad_y) / gain, 0, h)
        detections.append(Detection(box=np.round(box), confidence=float(conf[i]), cls=int(cls[i])))
    return detections


def best_animal(detections: list[Detection], threshold: float, animal_class: int = 0) -> Detection | None:
    """Boîte d'animal la plus sûre au-dessus du seuil (règle de DeepFaune), sinon None."""
    for det in detections:  # déjà triées par confiance
        if det.cls == animal_class and det.confidence > threshold:
            return det
    return None


def person_class(params: dict[str, Any]) -> int | None:
    """Numéro de la classe « personne » d'après `classes` (bloc "detector" de meta.json), sinon None."""
    classes = list(params.get("classes") or ())
    return classes.index("person") if "person" in classes else None


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Recouvrement de deux boîtes : intersection / union."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = float(w * h)
    return inter / (float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter)


def best_person(detections: list[Detection], person: int | None, animal: int = 0) -> Detection | None:
    """Personne la plus sûre, sinon None.

    Une boîte que le détecteur voit plutôt comme un animal (même endroit,
    confiance au moins égale) est ignorée : un singe n'est pas un humain.
    """
    if person is None:
        return None
    animals = [d for d in detections if d.cls == animal]
    for d in detections:  # déjà triées par confiance
        if d.cls == person and not any(a.confidence >= d.confidence and _iou(a.box, d.box) > 0.5 for a in animals):
            return d
    return None


def crop_square(img: Image.Image, box: np.ndarray) -> Image.Image:
    """Recadre autour de la boîte, agrandie pour être carrée (rectangle près des bords), comme DeepFaune."""
    x1, y1, x2, y2 = (float(v) for v in box)
    xsize, ysize = x2 - x1, y2 - y1
    if xsize > ysize:
        y1, y2 = y1 - int((xsize - ysize) / 2), y2 + int((xsize - ysize) / 2)
    if ysize > xsize:
        x1, x2 = x1 - int((ysize - xsize) / 2), x2 + int((ysize - xsize) / 2)
    rgb = np.asarray(img.convert("RGB"))
    height, width = rgb.shape[:2]
    crop = rgb[max(0, int(y1)):min(int(y2), height), max(0, int(x1)):min(int(x2), width)]
    if crop.size == 0:
        raise ValueError(f"boîte vide après recadrage : {box}")
    return Image.fromarray(np.ascontiguousarray(crop))


def normalized_box(box: np.ndarray, image_size: tuple[int, int]) -> list[float]:
    """Boîte en fractions de la largeur / hauteur (0 à 1) : indépendante de la résolution de la photo."""
    w, h = image_size
    return [round(float(box[0]) / w, 4), round(float(box[1]) / h, 4),
            round(float(box[2]) / w, 4), round(float(box[3]) / h, 4)]
