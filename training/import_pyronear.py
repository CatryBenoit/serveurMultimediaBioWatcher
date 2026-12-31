"""Installe le détecteur de fumée Pyronear (YOLO11s, ONNX) pour la tâche `smoke` du serveur.

    python import_pyronear.py                                   # dernière version publiée
    python import_pyronear.py --revision v8.3.0                 # version figée
    python import_pyronear.py --eval ~/pyro-sdis/val-00000-of-00001.parquet

Le modèle vient de https://huggingface.co/pyronear/yolov11s, celui qu'utilise
par défaut le logiciel des caméras Pyronear (pyro-engine). Le script :
- télécharge `onnx_cpu.tar.gz` à une version figée (tag git du dépôt Hugging Face) ;
- en extrait `best.onnx` et lit ses métadonnées (taille d'image, pas, classes) ;
- écrit dans ../serveur/models/smoke/ : detector.onnx et meta.json
  (`"pipeline": "detect"`). Les anciens fichiers sont gardés en *.prev.*.

Le serveur prépare les images comme pyro-engine : carré de 1024 px avec
bandes grises (114), bilinéaire, RGB / 255. Il garde la boîte la plus sûre,
en ignorant celles plus larges que 40 % de l'image (souvent des nuages).

`--eval` passe un fichier parquet de Pyro-SDIS dans le pipeline du serveur et
mesure, pour plusieurs seuils, la part des fumées trouvées et des fausses
alertes. Avec `--check`, les 100 premières images passent aussi dans le
logiciel d'origine (Ultralytics + best.pt) pour comparer les boîtes et les
confiances. Attention : Pyronear a entraîné son modèle sur des images de la
même source, les chiffres sont donc probablement optimistes.

Licence : poids AGPL-3.0 (entraînés avec Ultralytics YOLO11). Utiliser le
modèle dans un service impose de publier le code source correspondant aux
utilisateurs ; le dépôt BioWatcher étant public, c'est le cas.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from import_sound_datasets import USER_AGENT, download_file

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "serveur" / "models" / "smoke"
DEFAULT_CACHE = HERE / "data" / "downloads" / "pyronear"
HF_REPO = "pyronear/yolov11s"
HF_API = f"https://huggingface.co/api/models/{HF_REPO}"
HF_FILE = f"https://huggingface.co/{HF_REPO}/resolve/{{sha}}/{{name}}"

# réglages de pyro-engine (pyro_predictor/vision.py et engine.py)
DETECTOR = {
    "file": "detector.onnx",
    "size": 1024,
    "stride": 32,
    "auto": False,          # carré 1024 × 1024, comme pyro-engine
    "pad_value": 114,
    "min_conf": 0.05,       # model_conf_thresh de pyro-engine
    "target_class": 0,
    "max_box_width": 0.4,   # max_bbox_size de pyro-engine
}
SOURCE = {
    "name": "Pyronear",
    "url": f"https://huggingface.co/{HF_REPO}",
    "license": "poids AGPL-3.0 (entraînés avec Ultralytics YOLO11)",
    "citation": "Pyronear, https://pyronear.org",
}
EVAL_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def resolve_revision(revision: str | None) -> tuple[str, str]:
    """(nom de version, sha du commit). Sans revision : le tag vX.Y.Z le plus récent."""
    refs = http_json(f"{HF_API}/refs")
    tags = {t["name"]: t["targetCommit"] for t in refs.get("tags", [])}
    if revision is None:
        versions = [t for t in tags if t.startswith("v") and t[1:].replace(".", "").isdigit()]
        if not versions:
            raise SystemExit(f"{HF_REPO} : aucune version publiée (tags {sorted(tags)})")
        revision = max(versions, key=lambda t: tuple(int(x) for x in t[1:].split(".")))
    if revision in tags:
        return revision, tags[revision]
    info = http_json(f"{HF_API}/revision/{revision}")
    return revision, info["sha"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def extract_onnx(archive: Path, dest: Path) -> None:
    """Extrait le seul fichier .onnx de l'archive, sans suivre les chemins qu'elle contient."""
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".onnx")]
        if len(members) != 1:
            raise SystemExit(f"{archive} : {len(members)} fichiers .onnx, 1 attendu")
        src = tar.extractfile(members[0])
        with open(dest, "wb") as out:
            shutil.copyfileobj(src, out)


def onnx_info(path: Path) -> dict[str, Any]:
    """Métadonnées écrites par Ultralytics à l'export : imgsz, stride, names."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    names = ast.literal_eval(meta.get("names", "{}"))
    imgsz = ast.literal_eval(meta.get("imgsz", "[1024, 1024]"))
    out_shape = session.get_outputs()[0].shape
    if len(names) != 1 or (isinstance(out_shape[1], int) and out_shape[1] != 5):
        raise SystemExit(f"{path} : détecteur à une classe attendu (classes {names}, sortie {out_shape})")
    return {"size": int(max(imgsz)), "stride": int(meta.get("stride", 32)), "names": names,
            "ultralytics": meta.get("version", "?")}


# ---------------------------------------------------------------------------
# Évaluation sur Pyro-SDIS
# ---------------------------------------------------------------------------

def gt_boxes(annotations: str | None) -> list[list[float]]:
    """Boîtes YOLO normalisées « classe xc yc w h » -> [x1, y1, x2, y2] en fractions."""
    boxes = []
    for line in (annotations or "").strip().splitlines():
        parts = line.split()
        if len(parts) == 5:
            xc, yc, w, h = (float(v) for v in parts[1:])
            boxes.append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return boxes


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate(folder: Path, meta: dict[str, Any], parquet: Path, limit: int | None,
             check_weights: Path | None, max_check: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    from import_smoke_datasets import image_bytes, label_of
    from mediaserver.models import DetectPipeline, ModelMeta
    from mediaserver.preprocess import decode_image

    pipeline = DetectPipeline(folder, ModelMeta(task=meta["task"], kind=meta["kind"],
                                                labels=meta["labels"], extra=meta))
    yolo = None
    if check_weights is not None:
        from ultralytics import YOLO
        yolo = YOLO(str(check_weights))
    table = pq.read_table(parquet, columns=["image", "annotations"])
    n = table.num_rows if limit is None else min(limit, table.num_rows)
    confs, truths, hits = [], [], []
    check = {"images": 0, "max_conf_diff": 0.0, "min_box_iou": 1.0, "disagreements": 0}
    for i in range(n):
        label = label_of(table["annotations"][i].as_py())
        data = image_bytes(table["image"][i].as_py())
        if label is None or data is None:
            continue
        img = decode_image(data)
        scores, info = pipeline.predict_image(img)
        conf = float(scores[1])
        truth = gt_boxes(table["annotations"][i].as_py())
        confs.append(conf)
        truths.append(label == "smoke")
        # fumée trouvée « au bon endroit » : la boîte touche une fumée annotée
        hits.append(bool(info.get("box")) and any(iou(info["box"], t) > 0 for t in truth))
        if yolo is not None and check["images"] < max_check:
            check["images"] += 1
            # rect=False : carré complet avec bandes, comme pyro-engine (et le serveur)
            ref = yolo.predict(img, imgsz=meta["detector"]["size"], conf=meta["detector"]["min_conf"],
                               rect=False, verbose=False)[0].boxes
            w = img.size[0]
            ref_boxes = [(float(c), b.tolist()) for c, b in zip(ref.conf, ref.xyxy)
                         if (b[2] - b[0]) < meta["detector"]["max_box_width"] * w]
            ref_conf = max((c for c, _ in ref_boxes), default=0.0)
            check["max_conf_diff"] = max(check["max_conf_diff"], abs(ref_conf - conf))
            if (ref_conf >= 0.3) != (conf >= 0.3):
                check["disagreements"] += 1
            if ref_boxes and info.get("box"):
                rb = max(ref_boxes)[1]
                norm = [rb[0] / w, rb[1] / img.size[1], rb[2] / w, rb[3] / img.size[1]]
                check["min_box_iou"] = min(check["min_box_iou"], iou(norm, info["box"]))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n} images")
    confs, truths, hits = np.array(confs), np.array(truths), np.array(hits)
    n_smoke, n_bg = int(truths.sum()), int((~truths).sum())
    rows = []
    for t in EVAL_THRESHOLDS:
        found = confs >= t
        rows.append({
            "threshold": t,
            "recall": round(float((found & truths).sum()) / max(n_smoke, 1), 4),
            "recall_located": round(float((found & truths & hits).sum()) / max(n_smoke, 1), 4),
            "false_alarm_rate": round(float((found & ~truths).sum()) / max(n_bg, 1), 4),
            "precision": round(float((found & truths).sum()) / max(int(found.sum()), 1), 4),
        })
    result = {"dataset": parquet.name, "images": len(confs), "smoke": n_smoke, "background": n_bg,
              "by_threshold": rows}
    if yolo is not None:
        check["max_conf_diff"] = round(check["max_conf_diff"], 4)
        check["min_box_iou"] = round(check["min_box_iou"], 4)
        result["check_vs_ultralytics"] = check
    return result


def print_eval(ev: dict[str, Any]) -> None:
    print(f"évaluation sur {ev['images']} images de {ev['dataset']} ({ev['smoke']} fumées, "
          f"{ev['background']} sans fumée) :")
    print("  seuil  fumées trouvées  (bien placées)  fausses alertes  précision")
    for r in ev["by_threshold"]:
        print(f"  {r['threshold']:.1f}    {r['recall']:6.1%}           {r['recall_located']:6.1%}"
              f"          {r['false_alarm_rate']:6.1%}          {r['precision']:6.1%}")
    if "check_vs_ultralytics" in ev:
        c = ev["check_vs_ultralytics"]
        print(f"comparaison avec Ultralytics sur {c['images']} images : écart max de confiance "
              f"{c['max_conf_diff']}, IoU minimale {c['min_box_iou']}, désaccords au seuil 0,3 : "
              f"{c['disagreements']}")


# ---------------------------------------------------------------------------

def backup(folder: Path, names: list[str]) -> None:
    for name in names:
        path = folder / name
        if path.exists():
            path.replace(path.with_name(path.stem + ".prev" + path.suffix))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--revision", help="version Hugging Face (tag vX.Y.Z ou commit) ; défaut : la plus récente")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="dossier des téléchargements")
    p.add_argument("--eval", type=Path, help="parquet Pyro-SDIS à évaluer (ex. val-00000-of-00001.parquet)")
    p.add_argument("--max-eval", type=int, help="nombre maximal d'images évaluées")
    p.add_argument("--check", action="store_true",
                   help="avec --eval : compare aussi au logiciel d'origine (télécharge best.pt, demande ultralytics)")
    p.add_argument("--max-check", type=int, default=100)
    args = p.parse_args()

    version, sha = resolve_revision(args.revision)
    cache = args.cache / version
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Pyronear {HF_REPO} {version} (commit {sha[:12]})")
    archive = cache / "onnx_cpu.tar.gz"
    download_file(HF_FILE.format(sha=sha, name="onnx_cpu.tar.gz"), archive)
    check_weights = None
    if args.check:
        check_weights = cache / "best.pt"
        download_file(HF_FILE.format(sha=sha, name="best.pt"), check_weights)

    work = args.out / ".import_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        extract_onnx(archive, work / "detector.onnx")
        info = onnx_info(work / "detector.onnx")
        print(f"détecteur : {info['size']} px, pas {info['stride']}, classe {info['names']}, "
              f"export Ultralytics {info['ultralytics']}")
        meta = {
            "task": "smoke",
            "kind": "image",
            "labels": ["background", "smoke"],
            "output": "probabilities",
            "version": f"{datetime.now():%Y%m%d-%H%M}-pyronear-yolov11s-{version}",
            "pipeline": "detect",
            "detector": {**DETECTOR, "size": info["size"], "stride": info["stride"]},
            "source": {**SOURCE, "repository": HF_REPO, "revision": version, "commit": sha,
                       "onnx_sha256": sha256(work / "detector.onnx")},
        }
        if args.eval:
            ev = evaluate(work, meta, args.eval, args.max_eval, check_weights, args.max_check)
            print_eval(ev)
            meta["metrics"] = ev
        meta_text = json.dumps(meta, indent=2, ensure_ascii=False)
        args.out.mkdir(parents=True, exist_ok=True)
        backup(args.out, ["detector.onnx", "model.onnx", "meta.json"])
        (work / "detector.onnx").replace(args.out / "detector.onnx")
        (args.out / "meta.json").write_text(meta_text, encoding="utf-8")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"modèle fumée écrit dans {args.out} (version {meta['version']})")


if __name__ == "__main__":
    sys.exit(main())
