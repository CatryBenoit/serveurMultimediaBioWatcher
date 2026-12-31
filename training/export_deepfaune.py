"""Exporte DeepFaune (CNRS) en ONNX pour la tâche `fauna` du serveur : détecteur + classifieur d'espèce.

    pip install timm ultralytics dill     # en plus de requirements.txt, seulement pour l'export
    python export_deepfaune.py --deepfaune ~/deepfaune --check-images ~/photos_test

`--deepfaune` est le dossier du logiciel DeepFaune (classifTools.py,
detectTools.py) dans lequel on a placé les deux fichiers de poids, comme
l'explique son README :
- détecteur : deepfaune-yolov8s_960.pt
- classifieur : deepfaune-vit_large_patch14_dinov2.lvd142m.v<N>.pt
Code : https://plmlab.math.cnrs.fr/deepfaune/software
Poids : https://pbil.univ-lyon1.fr/software/download/deepfaune/

Le script lit dans le code DeepFaune (sans l'exécuter) la liste des classes,
la taille des images et les seuils. Il convient donc aux nouvelles versions,
qui ajoutent des espèces. Il écrit dans ../serveur/models/fauna/ :
- detector.onnx et classifier.onnx ;
- meta.json, avec `"pipeline": "detect_classify"` et les classes en français.
Les anciens fichiers sont gardés en *.prev.*.

Vérifications :
- le classifieur ONNX doit donner les mêmes sorties que PyTorch ;
- avec `--check-images`, chaque photo passe à la fois dans le logiciel
  d'origine (Ultralytics + PyTorch, comme DeepFaune) et dans le pipeline du
  serveur. Le script compte les réponses identiques : à lancer sur quelques
  dizaines de vraies photos de pièges.

Licences : le code DeepFaune est sous CeCILL. Les poids sont sous CC BY-SA 4.0
depuis la v1.5 (CC BY-NC-SA 4.0, non commercial, jusqu'à la v1.3) : citer
DeepFaune (Rigoudy et al. 2023) et partager les fichiers exportés sous la même
licence. Le script lit la licence dans le README de DeepFaune et l'écrit dans
meta.json. Ultralytics (AGPL-3.0) ne sert qu'à l'export et à la vérification :
le serveur n'en a pas besoin.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "serveur" / "models" / "fauna"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# le modèle ne distingue pas le chat forestier du chat domestique : toujours « à vérifier »
VERIFY_LABELS = ["chat"]
SOURCE = {
    "name": "DeepFaune",
    "url": "https://www.deepfaune.cnrs.fr",
    "license": "poids CC BY-NC-SA 4.0 (usage non commercial), code CeCILL",
    "citation": "Rigoudy N. et al. (2023). The DeepFaune initiative: a collaborative effort towards the "
                "automatic identification of European fauna in camera trap images. European Journal of "
                "Wildlife Research 69, 113. doi:10.1007/s10344-023-01742-7",
}


# ---------------------------------------------------------------------------
# Lecture des constantes DeepFaune (analyse du code, sans l'exécuter)
# ---------------------------------------------------------------------------

def _constant(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except ValueError:
        pass
    # os.path.join(DFPATH, 'fichier.pt') -> 'fichier.pt'
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[-1], ast.Constant):
        return node.args[-1].value
    raise ValueError(f"valeur non littérale : {ast.unparse(node)}")


# noms des constantes selon les versions de DeepFaune (v1.5 d'abord, puis v1.0 à v1.4)
CLASSIF_CONSTANTS = {
    "CROP_SIZE": ["CROP_SIZE"],
    "BACKBONE": ["BACKBONE"],
    "txt_animalclasses": ["txt_animalclasses"],
    "weight_path": ["DFVIT_WEIGHTS", "weight_path"],
}
DETECT_CONSTANTS = {
    "YOLO_WIDTH": ["DFYOLO_WIDTH", "YOLO_WIDTH"],
    "YOLO_THRES": ["DFYOLO_THRES", "YOLO_THRES"],
    "yoloweight_path": ["DFYOLO_WEIGHTS", "yoloweight_path"],
}


def read_constants(path: Path, wanted: dict[str, list[str]] | set[str]) -> dict[str, Any]:
    """Constantes de premier niveau du fichier. `wanted` : {clé: [noms possibles]} ou ensemble de noms."""
    if not isinstance(wanted, dict):
        wanted = {name: [name] for name in wanted}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigns[node.targets[0].id] = node.value
    found, missing = {}, []
    for key, aliases in wanted.items():
        name = next((a for a in aliases if a in assigns), None)
        if name is None:
            missing.append(" ou ".join(aliases))
        else:
            found[key] = _constant(assigns[name])
    if missing:
        raise SystemExit(f"{path} : constantes introuvables {missing} (version de DeepFaune non prise en charge ?)")
    return found


def read_timm_options(path: Path) -> dict[str, Any]:
    """Options passées à timm.create_model (global_pool="token" en v1.5, dynamic_img_size=True avant)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create_model":
            options = {}
            for kw in node.keywords:
                if kw.arg in ("pretrained", "num_classes"):
                    continue
                try:
                    options[kw.arg] = ast.literal_eval(kw.value)
                except ValueError:
                    raise SystemExit(f"{path} : option timm non littérale {kw.arg}={ast.unparse(kw.value)}") from None
            return options
    raise SystemExit(f"{path} : appel à timm.create_model introuvable")


def read_release(folder: Path) -> tuple[str, str]:
    """(version, licence des poids) d'après ChangeLog.txt et README.md de DeepFaune."""
    version = "inconnue"
    changelog = folder / "ChangeLog.txt"
    if changelog.is_file():
        m = re.search(r"Version\s+(\d+\.\d+\.\d+)", changelog.read_text(encoding="utf-8", errors="replace"))
        if m:
            version = m.group(1)
    text = " ".join(p.read_text(encoding="utf-8", errors="replace")
                    for p in (folder / "README.md", folder / "docs" / "index.md") if p.is_file())
    if "BY-NC-SA" in text or "NonCommercial" in text:
        license_ = "poids CC BY-NC-SA 4.0 (usage non commercial), code CeCILL"
    elif "BY-SA" in text or "Attribution-ShareAlike" in text:
        license_ = "poids CC BY-SA 4.0 (citer DeepFaune, partager à l'identique), code CeCILL"
    else:
        license_ = "voir le README de DeepFaune"
    return version, license_


def read_transforms(path: Path) -> dict[str, Any]:
    """Resize(interpolation=...) et Normalize(mean=tensor([...]), std=tensor([...])) du classifieur."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        kwargs = {k.arg: k.value for k in node.keywords}
        if node.func.attr == "Normalize":
            for key in ("mean", "std"):
                value = kwargs[key]
                if isinstance(value, ast.Call):  # tensor([...])
                    value = value.args[0]
                out[key] = [float(v) for v in ast.literal_eval(value)]
        elif node.func.attr == "Resize" and isinstance(kwargs.get("interpolation"), ast.Attribute):
            out["resample"] = kwargs["interpolation"].attr.lower()
    if set(out) != {"mean", "std", "resample"}:
        raise SystemExit(f"{path} : transformations du classifieur non reconnues ({sorted(out)})")
    if out["resample"] not in ("bicubic", "bilinear"):
        raise SystemExit(f"{path} : interpolation {out['resample']} non prise en charge par le serveur")
    return out


def label_slug(name: str) -> str:
    """'raton laveur' -> 'raton_laveur' : minuscules, sans accent ni espace."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _load_checkpoint(weights: Path, trust: bool) -> dict[str, Any]:
    """Charge les poids sans exécuter de code arbitraire.

    Les poids DeepFaune 1.5 contiennent aussi les transformations torchvision
    (Resize, Normalize...) utilisées à l'entraînement. Ces classes, et elles
    seules, sont autorisées. Tout autre objet Python exige --trust-checkpoint.
    """
    import importlib

    import torch
    import torch.serialization as ser

    try:
        return torch.load(weights, map_location="cpu", weights_only=True)
    except Exception as exc:  # pickle avec des objets Python : refusé par défaut
        first_error = exc
    unsafe = ser.get_unsafe_globals_in_checkpoint(str(weights))
    if unsafe and all(name.startswith("torchvision.transforms.") for name in unsafe):
        allowed = []
        for name in unsafe:
            module, attr = name.rsplit(".", 1)
            allowed.append(getattr(importlib.import_module(module), attr))
        print(f"  objets autorisés dans les poids : {', '.join(n.rsplit('.', 1)[1] for n in unsafe)}")
        with ser.safe_globals(allowed):
            return torch.load(weights, map_location="cpu", weights_only=True)
    if not trust:
        raise SystemExit(f"{weights} contient des objets Python que torch refuse de charger sans risque "
                         f"({', '.join(unsafe) or first_error.__class__.__name__}). Si le fichier vient du site "
                         "officiel DeepFaune, relancer avec --trust-checkpoint.") from first_error
    return torch.load(weights, map_location="cpu", weights_only=False)


def load_classifier(weights: Path, backbone: str, n_classes: int, timm_options: dict[str, Any], trust: bool):
    import timm
    import torch
    from torch import nn

    class DeepFauneClassifier(nn.Module):
        """Même structure que classifTools.Model : les clés des poids commencent par base_model."""

        def __init__(self):
            super().__init__()
            self.base_model = timm.create_model(backbone, pretrained=False, num_classes=n_classes, **timm_options)

        def forward(self, x):
            return self.base_model(x)

    params = _load_checkpoint(weights, trust)
    args = params.get("args", {})
    if args.get("num_classes", n_classes) != n_classes:
        raise SystemExit(f"{weights} : {args['num_classes']} classes, mais classifTools.py en liste {n_classes}")
    if args.get("backbone", backbone) != backbone:
        raise SystemExit(f"{weights} : architecture {args['backbone']}, mais classifTools.py indique {backbone}")
    model = DeepFauneClassifier()
    model.load_state_dict(params["state_dict"])
    return model.eval()


def export_classifier(model, crop_size: int, path: Path) -> float:
    import onnxruntime as ort
    import torch

    example = torch.randn(1, 3, crop_size, crop_size)
    torch.onnx.export(model, (example,), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=18, external_data=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    batch = torch.cat([example, torch.randn_like(example)])
    with torch.no_grad():
        expected = model(batch).numpy()
    got = sess.run(None, {"input": batch.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    if diff > 2e-3 * max(1.0, float(np.abs(expected).max())):
        raise SystemExit(f"le classifieur ONNX ne donne pas les mêmes sorties que PyTorch (écart {diff:.2e})")
    return diff


def export_detector(weights: Path, imgsz: int, path: Path) -> dict[str, Any]:
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    names = [yolo.names[i] for i in sorted(yolo.names)]
    stride = int(max(yolo.model.stride))
    exported = Path(yolo.export(format="onnx", imgsz=imgsz, dynamic=True, opset=17, simplify=False))
    shutil.move(str(exported), path)
    animal = names.index("animal") if "animal" in names else 0
    if "animal" not in names:
        print(f"attention : pas de classe 'animal' dans le détecteur ({names}), classe 0 utilisée")
    return {"classes": names, "stride": stride, "animal_class": animal}


# ---------------------------------------------------------------------------
# Vérification : logiciel d'origine contre pipeline du serveur
# ---------------------------------------------------------------------------

def reference_predict(yolo, classifier, image: Path, imgsz: int, threshold: float, transforms_cfg: dict,
                      crop_size: int, animal_class: int):
    """Reproduit detectTools.bestBoxDetection + classifTools (OpenCV, Ultralytics, torchvision)."""
    import torch
    from PIL import Image
    from torchvision.transforms import InterpolationMode, transforms

    res = yolo(str(image), verbose=False, imgsz=imgsz)[0].cpu()
    boxes = res.numpy().boxes
    animal = np.flatnonzero((boxes.cls == animal_class) & (boxes.conf > threshold))
    if not len(boxes.cls) or boxes.conf[0] < threshold or not len(animal):
        return None
    k = animal[0]
    x1, y1, x2, y2 = boxes.xyxy[k].copy()
    xsize, ysize = x2 - x1, y2 - y1
    if xsize > ysize:
        y1, y2 = y1 - int((xsize - ysize) / 2), y2 + int((xsize - ysize) / 2)
    if ysize > xsize:
        x1, x2 = x1 - int((ysize - xsize) / 2), x2 + int((ysize - xsize) / 2)
    img = res.orig_img
    h, w = img.shape[:2]
    crop = Image.fromarray(img[max(0, int(y1)):min(int(y2), h), max(0, int(x1)):min(int(x2), w)][:, :, (2, 1, 0)])
    interp = InterpolationMode.BICUBIC if transforms_cfg["resample"] == "bicubic" else InterpolationMode.BILINEAR
    tf = transforms.Compose([transforms.Resize((crop_size, crop_size), interpolation=interp),
                             transforms.ToTensor(),
                             transforms.Normalize(transforms_cfg["mean"], transforms_cfg["std"])])
    with torch.no_grad():
        probs = classifier(tf(crop).unsqueeze(0)).softmax(dim=1)[0].numpy()
    return float(boxes.conf[k]), boxes.xyxy[k], probs


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def check(folder: Path, images: list[Path], det_weights: Path, classifier, meta: dict[str, Any]) -> dict[str, Any]:
    from ultralytics import YOLO

    from mediaserver import detection as det
    from mediaserver.models import DetectClassifyPipeline, ModelMeta
    from mediaserver.preprocess import decode_image

    pipeline = DetectClassifyPipeline(folder, ModelMeta(task=meta["task"], kind=meta["kind"],
                                                        labels=meta["labels"], extra=meta))
    yolo = YOLO(str(det_weights))
    d, c = meta["detector"], meta["classifier"]
    stats = {"images": 0, "same_empty": 0, "same_species": 0, "both_animal": 0, "min_box_iou": 1.0,
             "max_prob_diff": 0.0, "differences": []}
    for path in images:
        ref = reference_predict(yolo, classifier, path, d["size"], d["threshold"], c["preprocess"],
                                c["preprocess"]["size"], d["animal_class"])
        img = decode_image(path.read_bytes())
        _, best = pipeline.detect(img)
        stats["images"] += 1
        if (ref is None) != (best is None):
            stats["differences"].append(f"{path.name} : animal {'non ' if ref is None else ''}détecté par "
                                        f"DeepFaune, {'non ' if best is None else ''}détecté par le serveur")
            continue
        stats["same_empty"] += 1
        if ref is None:
            continue
        ref_conf, ref_box, ref_probs = ref
        probs = pipeline.classify(det.crop_square(img, best.box))
        stats["both_animal"] += 1
        stats["min_box_iou"] = min(stats["min_box_iou"], float(iou(ref_box, best.box)))
        stats["max_prob_diff"] = max(stats["max_prob_diff"], float(np.abs(ref_probs - probs).max()),
                                     float(abs(ref_conf - best.confidence)))
        if int(ref_probs.argmax()) == int(probs.argmax()):
            stats["same_species"] += 1
        else:
            labels = meta["labels"][1:]
            stats["differences"].append(f"{path.name} : {labels[int(ref_probs.argmax())]} pour DeepFaune, "
                                        f"{labels[int(probs.argmax())]} pour le serveur")
    return stats


# ---------------------------------------------------------------------------

def backup(folder: Path, names: list[str]) -> None:
    for name in names:
        path = folder / name
        if path.exists():
            path.replace(path.with_name(path.stem + ".prev" + path.suffix))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deepfaune", type=Path, required=True,
                   help="dossier du logiciel DeepFaune (classifTools.py, detectTools.py et les poids .pt)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--classifier-weights", type=Path, help="autre fichier de poids du classifieur")
    p.add_argument("--detector-weights", type=Path, help="autre fichier de poids du détecteur")
    p.add_argument("--check-images", type=Path, help="dossier de photos pour comparer avec le logiciel d'origine")
    p.add_argument("--max-check", type=int, default=50, help="nombre maximal de photos vérifiées")
    p.add_argument("--trust-checkpoint", action="store_true",
                   help="autoriser le chargement pickle complet des poids (fichiers officiels seulement)")
    args = p.parse_args()

    src = args.deepfaune.expanduser().resolve()
    classif_py, detect_py = src / "classifTools.py", src / "detectTools.py"
    for f in (classif_py, detect_py):
        if not f.is_file():
            raise SystemExit(f"{f} introuvable : --deepfaune doit pointer vers le dossier du logiciel DeepFaune")

    cc = read_constants(classif_py, CLASSIF_CONSTANTS)
    dc = read_constants(detect_py, DETECT_CONSTANTS)
    tf = read_transforms(classif_py)
    timm_options = read_timm_options(classif_py)
    release, license_ = read_release(src)
    names_fr, names_en = cc["txt_animalclasses"]["fr"], cc["txt_animalclasses"]["en"]
    labels = [label_slug(n) for n in names_fr]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"deux classes DeepFaune donnent le même label : {labels}")

    cls_weights = (args.classifier_weights or src / cc["weight_path"]).expanduser()
    det_weights = (args.detector_weights or src / dc["yoloweight_path"]).expanduser()
    for f in (cls_weights, det_weights):
        if not f.is_file():
            raise SystemExit(f"poids introuvables : {f} (à télécharger sur https://pbil.univ-lyon1.fr/software/download/deepfaune/)")

    print(f"DeepFaune {release} : {len(labels)} espèces, {cc['BACKBONE']} en {cc['CROP_SIZE']} px "
          f"(options timm {timm_options}), détecteur en {dc['YOLO_WIDTH']} px (seuil {dc['YOLO_THRES']})")
    print(f"licence : {license_}")

    work = args.out / ".export_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    print("export du classifieur (ViT-L, plusieurs minutes et ~ 1,2 Go)...")
    classifier = load_classifier(cls_weights, cc["BACKBONE"], len(labels), timm_options, args.trust_checkpoint)
    diff = export_classifier(classifier, int(cc["CROP_SIZE"]), work / "classifier.onnx")
    print(f"  classifieur ONNX vérifié (écart max {diff:.1e})")

    print("export du détecteur...")
    det_info = export_detector(det_weights, int(dc["YOLO_WIDTH"]), work / "detector.onnx")

    meta = {
        "task": "fauna",
        "kind": "image",
        "pipeline": "detect_classify",
        "labels": ["background", *labels],
        "labels_en": ["background", *names_en],
        "output": "probabilities",
        "version": f"{datetime.now():%Y%m%d-%H%M}-deepfaune-{release}",
        "detector": {
            "file": "detector.onnx", "size": int(dc["YOLO_WIDTH"]), "stride": det_info["stride"], "auto": True,
            "pad_value": 114, "min_conf": 0.25, "threshold": float(dc["YOLO_THRES"]),
            "animal_class": det_info["animal_class"], "classes": det_info["classes"],
        },
        "classifier": {
            "file": "classifier.onnx", "output": "logits", "architecture": cc["BACKBONE"], "timm_options": timm_options,
            "preprocess": {"size": int(cc["CROP_SIZE"]), "resample": tf["resample"],
                           "mean": tf["mean"], "std": tf["std"]},
        },
        "verify_labels": [lab for lab in VERIFY_LABELS if lab in labels],
        "source": {**SOURCE, "release": release, "license": license_,
                   "classifier_weights": cls_weights.name, "detector_weights": det_weights.name,
                   "sha256": {cls_weights.name: sha256(cls_weights), det_weights.name: sha256(det_weights)}},
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }

    if args.check_images:
        images = sorted(f for f in args.check_images.expanduser().rglob("*") if f.suffix.lower() in IMAGE_EXT)
        images = images[:args.max_check]
        if not images:
            raise SystemExit(f"aucune photo dans {args.check_images}")
        print(f"vérification sur {len(images)} photos (logiciel d'origine contre serveur)...")
        stats = check(work, images, det_weights, classifier, meta)
        n = stats["images"]
        print(f"  animal / vide identique : {stats['same_empty']}/{n}")
        print(f"  même espèce             : {stats['same_species']}/{stats['both_animal']}")
        print(f"  IoU minimale des boîtes : {stats['min_box_iou']:.3f}")
        print(f"  écart max de confiance  : {stats['max_prob_diff']:.3f}")
        for line in stats["differences"]:
            print(f"  différence : {line}")
        if stats["differences"]:
            print("  quelques différences près des seuils sont normales (redimensionnement), pas des erreurs en série")
        meta["check"] = {k: v for k, v in stats.items() if k != "differences"} | {"differences": len(stats["differences"])}
    else:
        print("pas de --check-images : l'équivalence avec le logiciel d'origine n'est pas vérifiée")

    meta_text = json.dumps(meta, indent=2, ensure_ascii=False)  # avant de toucher aux anciens fichiers
    args.out.mkdir(parents=True, exist_ok=True)
    # un ancien model.onnx serait ignoré (le pipeline passe avant), on le met de côté pour éviter la confusion
    backup(args.out, ["detector.onnx", "classifier.onnx", "model.onnx", "meta.json"])
    for name in ("detector.onnx", "classifier.onnx"):
        (work / name).replace(args.out / name)
    (args.out / "meta.json").write_text(meta_text, encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nmodèle faune écrit dans {args.out} (version {meta['version']})")
    print("le serveur le charge au prochain démarrage : python -m mediaserver")


if __name__ == "__main__":
    sys.exit(main())
