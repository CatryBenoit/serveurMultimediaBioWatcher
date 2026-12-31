"""Exporte SpeciesNet (Google) en ONNX pour la faune de Guyane : MegaDetector v5 + classifieur + règles.

    pip install speciesnet           # en plus de requirements.txt, seulement pour l'export
    python export_speciesnet.py --check-images ~/photos_guyane

DeepFaune ne connaît que la faune d'Europe : en Guyane, le serveur passe les
photos dans SpeciesNet (2 509 classes, du jaguar au tapir). Le script :
1. télécharge le modèle depuis Kaggle (google/speciesnet, public, sans
   compte) et MegaDetector v5a depuis GitHub, dans data/downloads/ ;
2. exporte le classifieur (EfficientNetV2-M, 480 px) et le détecteur en ONNX ;
3. précalcule pour le pays choisi (GUF, la Guyane, par défaut) la taxonomie
   et la liste des espèces absentes du pays : speciesnet.json ;
   les noms de sortie sont en français, lus dans speciesnet_noms_fr.csv
   (noms vernaculaires TAXREF du Muséum, `--fetch-french-names` pour le
   compléter ; à corriger à la main si besoin) ;
4. écrit ../serveur/models/fauna-guyane/ avec un meta.json qui délimite la
   zone : le serveur y envoie les photos dont la position tombe en Guyane.
Les anciens fichiers sont gardés en *.prev.*.

Vérifications :
- les deux réseaux ONNX doivent donner les mêmes sorties que PyTorch ;
- les règles de l'ensemble (`mediaserver/speciesnet.py`) sont comparées à
  celles du paquet speciesnet sur des milliers de sorties tirées au hasard ;
- avec `--check-images`, chaque photo passe à la fois dans SpeciesNet
  d'origine et dans le pipeline du serveur, et le script compte les
  réponses identiques.

Licences : code et poids de SpeciesNet sous Apache-2.0 (Kaggle et GitHub),
MegaDetector sous MIT. Citer Gadot et al. (2024) pour SpeciesNet. Noms
français : TAXREF (MNHN & OFB, Licence Ouverte v2.0, à citer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "serveur" / "models" / "fauna-guyane"
DOWNLOADS = HERE / "data" / "downloads"
DEFAULT_MODEL = "google/speciesnet/pyTorch/v4.1.0a/1"
MD_SHA256 = {"md_v5a.0.1.pt": "fe3e90e4b1955821ab7c1f88b446dc0c8cb25e109fdd1872916a55305294a5ef"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Guyane française : rectangle qui englobe le territoire (un peu de Suriname et
# d'Amapá au bord, dont la faune est la même)
REGIONS = {
    "GUF": {"name": "guyane", "lat": [2.1, 5.8], "lon": [-54.65, -51.5]},
}
# jamais « sûr » : l'ensemble n'a pas su nommer l'animal, un garde doit regarder
VERIFY_LABELS = ["animal"]
SOURCE = {
    "name": "SpeciesNet",
    "url": "https://github.com/google/cameratrapai",
    "license": "Apache-2.0 (code et poids SpeciesNet), MIT (MegaDetector v5)",
    "citation": "Gadot T. et al. (2024). To crop or not to crop: Comparing whole-image and cropped "
                "classification on a large dataset of camera trap images. IET Computer Vision.",
    "french_names": "noms vernaculaires TAXREF v18.0 (MNHN & OFB, Licence Ouverte v2.0), "
                    "complétés à la main : training/speciesnet_noms_fr.csv",
}


def label_slug(name: str) -> str:
    """'red brocket' -> 'red_brocket' : minuscules, sans accent ni espace."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def backup(folder: Path, names: list[str]) -> None:
    for name in names:
        path = folder / name
        if path.exists():
            path.replace(path.with_name(path.stem + ".prev" + path.suffix))


# ---------------------------------------------------------------------------
# Téléchargements
# ---------------------------------------------------------------------------

def fetch_model(ref: str) -> Path:
    """Dossier du modèle SpeciesNet (info.json, poids, étiquettes, taxonomie, geofence)."""
    path = Path(ref).expanduser()
    if path.is_dir():
        return path
    os.environ.setdefault("KAGGLEHUB_CACHE", str(DOWNLOADS / "kagglehub"))
    import kagglehub

    return Path(kagglehub.model_download(ref))


def fetch_detector(url: str) -> Path:
    name = url.rsplit("/", 1)[-1]
    path = DOWNLOADS / "megadetector" / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"téléchargement de {url} (~ 270 Mo)...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    expected = MD_SHA256.get(name)
    if expected and sha256(path) != expected:
        raise SystemExit(f"{path} : empreinte sha256 inattendue, fichier corrompu ou modifié")
    return path


# ---------------------------------------------------------------------------
# Export ONNX
# ---------------------------------------------------------------------------

def _check_onnx(path: Path, model, inputs: list, name: str, out_index: int = 0) -> float:
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for x in inputs:
        with torch.no_grad():
            expected = model(x)
        expected = (expected[out_index] if isinstance(expected, (tuple, list)) else expected).numpy()
        got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        diff = float(np.abs(expected - got).max())
        if diff > 2e-3 * max(1.0, float(np.abs(expected).max())):
            raise SystemExit(f"{name} ONNX ne donne pas les mêmes sorties que PyTorch (écart {diff:.2e})")
        worst = max(worst, diff)
    return worst


def load_classifier(weights: Path):
    import torch

    # fichier officiel de Google (onnx2torch) : un pickle complet est nécessaire
    model = torch.load(weights, map_location="cpu", weights_only=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def export_classifier(model, path: Path) -> float:
    import torch

    example = torch.rand(1, 480, 480, 3)
    torch.onnx.export(model, (example,), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return _check_onnx(path, model, [example, torch.rand(2, 480, 480, 3)], "le classifieur")


def load_detector(weights: Path):
    import torch
    import speciesnet.detector  # noqa: F401  (rend le paquet yolov5 importable pour le pickle)

    model = torch.load(weights, map_location="cpu", weights_only=False)["model"].float().eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None
    return model


def export_detector(model, path: Path) -> dict[str, Any]:
    import torch

    detect = model.model[-1]
    detect.onnx_dynamic = True  # grilles recalculées pour chaque taille d'image
    detect.export = True        # une seule sortie (1, ancres, 5 + classes)
    example = torch.rand(1, 3, 960, 1280)
    torch.onnx.export(model, (example,), str(path), input_names=["images"], output_names=["output"],
                      dynamic_axes={"images": {2: "height", 3: "width"}, "output": {1: "anchors"}},
                      opset_version=17, dynamo=False)
    diff = _check_onnx(path, model, [example, torch.rand(1, 3, 768, 1280)], "le détecteur")
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    return {"classes": names, "stride": int(max(model.stride)), "diff": diff}


# ---------------------------------------------------------------------------
# Noms français (TAXREF, Muséum national d'Histoire naturelle)
# ---------------------------------------------------------------------------

FRENCH_NAMES = HERE / "speciesnet_noms_fr.csv"
FRENCH_COLUMNS = ["taxon", "rang", "nom_scientifique", "nom_francais", "nom_anglais", "taxref_id", "guyane", "source"]
TAXREF_API = "https://taxref.mnhn.fr/api"
TAXREF_RANKS = {"species": "ES", "genus": "GN", "family": "FM", "order": "OR", "class": "CL"}
# statut TAXREF en Guyane (colonne gf) : https://inpn.mnhn.fr/programme/referentiel-taxonomique-taxref
TAXREF_STATUS = {"P": "présent", "E": "endémique", "S": "subendémique", "C": "cryptogène", "I": "introduit",
                 "J": "introduit envahissant", "M": "domestique", "B": "occasionnel", "W": "disparu",
                 "X": "éteint", "Y": "introduit éteint", "Z": "endémique éteint", "D": "douteux",
                 "A": "absent", "Q": "mentionné par erreur"}


def taxon_path(label: str) -> str:
    """'uuid;mammalia;carnivora;felidae;panthera;onca;jaguar' -> 'mammalia;carnivora;felidae;panthera;onca'."""
    return ";".join(label.split(";")[1:6])


def taxon_rank(path: str) -> str:
    parts = path.split(";")
    for rank, i in (("species", 4), ("genus", 3), ("family", 2), ("order", 1), ("class", 0)):
        if parts[i]:
            return rank
    return "kingdom"


def sci_name(path: str) -> str:
    """Nom scientifique : 'Panthera onca', 'Felidae', ou 'Animalia' pour le règne."""
    parts = path.split(";")
    rank = taxon_rank(path)
    if rank == "species":
        return f"{parts[3].capitalize()} {parts[4]}"
    if rank == "kingdom":
        return "Animalia"
    return parts[{"genus": 3, "family": 2, "order": 1, "class": 0}[rank]].capitalize()


def load_french_names(path: Path = FRENCH_NAMES) -> dict[str, str]:
    """taxon -> nom français, depuis le CSV du dépôt (modifiable à la main).

    Familles : la forme française en -idés (Felidae -> Félidés), plus claire
    que les noms TAXREF des familles (« Chats », « Cerfs »), sauf ligne « manuel ».
    """
    import csv

    if not path.is_file():
        return {}
    names = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["rang"] == "family" and row["source"] != "manuel":
                continue
            if row["nom_francais"].strip():
                names[row["taxon"]] = row["nom_francais"]
    return names


def french_fallback(path: str) -> str:
    """Nom quand le CSV n'en donne pas : Félidés, genre Panthera, Accipitriformes, Panthera onca."""
    rank, sci = taxon_rank(path), sci_name(path)
    if rank == "family" and sci.lower().endswith("idae"):
        return sci[:-4] + "idés"
    if rank == "genus":
        return f"genre {sci}"
    return sci  # ordres et classes : même orthographe en français ; espèces : nom scientifique


def _taxref_get(url: str, attempts: int = 4) -> dict[str, Any]:
    import time

    req = urllib.request.Request(url, headers={"Accept": "application/hal+json", "User-Agent": "biowatcher-export"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))  # le service ralentit parfois : on attend avant de réessayer
    raise AssertionError("inaccessible")


def taxref_lookup(sci: str, rank: str) -> dict[str, str] | None:
    """Nom français et statut en Guyane d'un taxon, ou None si TAXREF ne le connaît pas sous ce nom."""
    from urllib.parse import quote

    code = TAXREF_RANKS.get(rank)
    if code is None:
        return None
    found = _taxref_get(f"{TAXREF_API}/taxa/autocomplete?term={quote(sci)}&page=1&size=20&taxonomicRanks={code}")
    match = next((t for t in found.get("_embedded", {}).get("taxa", [])
                  if t["scientificName"].lower() == sci.lower()), None)
    if match is None:
        return None
    ref = match["referenceId"]  # nom valide si `sci` est un synonyme
    rec = _taxref_get(f"{TAXREF_API}/taxa/{ref}")
    name = (rec.get("frenchVernacularName") or "").split(",")[0].strip()
    return {"taxref_id": str(ref), "nom_francais": name, "guyane": TAXREF_STATUS.get(rec.get("gf") or "", "")}


def fetch_french_names(tables: dict[str, Any], path: Path = FRENCH_NAMES) -> None:
    """Complète le CSV avec TAXREF pour toutes les sorties possibles du pays. Les lignes existantes,
    corrigées à la main ou non, sont gardées."""
    import csv
    import time

    rows: dict[str, dict[str, str]] = {}
    if path.is_file():
        with open(path, encoding="utf-8", newline="") as f:
            rows = {row["taxon"]: row for row in csv.DictReader(f)}
    blocked_c, blocked_t = set(tables["blocked_classes"]), set(tables["blocked_taxa"])
    todo: dict[str, str] = {}  # taxon -> nom anglais
    for i, lab in enumerate(tables["class_labels"]):
        if i not in blocked_c:
            todo.setdefault(taxon_path(lab), lab.split(";")[-1])
    for i, lab in enumerate(tables["taxon_labels"]):
        if i not in blocked_t:
            todo.setdefault(taxon_path(lab), lab.split(";")[-1])
    todo = {t: en for t, en in todo.items() if t not in rows and t.split(";")[0] and t.split(";")[3] != "homo"}
    print(f"noms français : {len(todo)} taxon(s) à chercher dans TAXREF ({len(rows)} déjà dans {path.name})")
    for n, (taxon, en) in enumerate(sorted(todo.items()), 1):
        rank, sci = taxon_rank(taxon), sci_name(taxon)
        try:
            hit = taxref_lookup(sci, rank)
        except OSError as exc:
            print(f"  TAXREF injoignable ({exc}) : arrêt, les noms trouvés sont gardés")
            break
        rows[taxon] = {"taxon": taxon, "rang": rank, "nom_scientifique": sci, "nom_anglais": en,
                       "nom_francais": (hit or {}).get("nom_francais", ""), "taxref_id": (hit or {}).get("taxref_id", ""),
                       "guyane": (hit or {}).get("guyane", ""),
                       "source": "taxref" if hit and hit["nom_francais"] else ("taxref sans nom" if hit else "inconnu de taxref")}
        if n % 50 == 0:
            print(f"  {n}/{len(todo)}")
        time.sleep(0.1)  # rester poli avec le service du Muséum
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FRENCH_COLUMNS)
        writer.writeheader()
        for taxon in sorted(rows):
            writer.writerow({c: rows[taxon].get(c, "") for c in FRENCH_COLUMNS})
    named = sum(1 for r in rows.values() if r["nom_francais"].strip())
    print(f"  {named}/{len(rows)} taxons avec un nom français dans {path}")


# ---------------------------------------------------------------------------
# Tables de l'ensemble (taxonomie + geofence du pays)
# ---------------------------------------------------------------------------

def build_tables(model_dir: Path, info: dict[str, Any], country: str,
                 french: dict[str, str] | None = None) -> dict[str, Any]:
    """Tables de speciesnet.json. Noms de sortie en français (speciesnet_noms_fr.csv), anglais à côté."""
    from speciesnet.constants import Classification
    from speciesnet.geofence_utils import should_geofence_animal_classification
    from speciesnet.rollup_utils import ROLLUP_LEVELS, RollupIndex
    from speciesnet.taxonomy_utils import load_taxonomy_from_file

    labels = [line.strip() for line in (model_dir / info["classifier_labels"]).read_text(encoding="utf-8").splitlines()
              if line.strip()]
    taxonomy = load_taxonomy_from_file(model_dir / info["taxonomy"])
    geofence = json.loads((model_dir / info["geofence"]).read_text(encoding="utf-8"))
    index = RollupIndex(labels, taxonomy)

    special_names = {Classification.BLANK.value: "blank", Classification.HUMAN.value: "human",
                     Classification.VEHICLE.value: "vehicle", Classification.ANIMAL.value: "animal",
                     Classification.UNKNOWN.value: "unknown"}
    french = load_french_names() if french is None else french

    def english(label: str) -> str:
        return label_slug(label.split(";")[-1]) or label_slug(sci_name(taxon_path(label)))

    def francais(label: str) -> str:
        path = taxon_path(label)
        return label_slug(french.get(path, "").strip() or french_fallback(path))

    def names(namer) -> tuple[list[str], list[str], list[str]]:
        def base(label: str) -> str:
            if label in special_names:
                return special_names[label]
            if label.split(";")[4] == "homo":  # genre Homo : un humain, pas de la faune
                return "human"
            return namer(label)

        class_names = [base(lab) for lab in labels]
        taxon_names = [base(t) for t in index.taxa]
        # deux taxons différents avec le même nom : on précise par le nom scientifique
        # (un même taxon peut apparaître sous deux identifiants, dans les classes et dans la taxonomie)
        seen: dict[str, set[str]] = {}
        for name, lab in [*zip(class_names, labels), *zip(taxon_names, index.taxa)]:
            seen.setdefault(name, set()).add(taxon_path(lab))
        clashes = {n for n, taxa in seen.items() if len(taxa) > 1 and n not in special_names.values()}

        def unique(name: str, label: str) -> str:
            if name not in clashes:
                return name
            sci = "_".join([p for p in taxon_path(label).split(";") if p][-2:])  # genre + espèce, ou deux derniers rangs
            return f"{name}__{label_slug(sci)}"

        return ([unique(n, lab) for n, lab in zip(class_names, labels)],
                [unique(n, lab) for n, lab in zip(taxon_names, index.taxa)], sorted(clashes))

    class_names, taxon_names, clashes = names(francais)
    class_names_en, taxon_names_en, _ = names(english)

    def blocked(label: str) -> bool:
        return should_geofence_animal_classification(label, country, None, geofence, True)

    membership = index._membership  # (classes, taxons), 0/1
    slices = index._level_to_slice
    return {
        "speciesnet_version": info.get("version"),
        "country": country,
        "class_names": class_names,
        "class_names_en": class_names_en,
        "class_labels": labels,
        "taxon_names": taxon_names,
        "taxon_names_en": taxon_names_en,
        "taxon_labels": index.taxa,
        "levels": {lv: [slices[lv].start, slices[lv].stop] for lv in ROLLUP_LEVELS},
        "class_taxa": [np.flatnonzero(row).tolist() for row in membership],
        "blocked_classes": [i for i, lab in enumerate(labels) if blocked(lab)],
        "blocked_taxa": [i for i, t in enumerate(index.taxa) if blocked(t)],
        "special": {"blank": labels.index(Classification.BLANK.value),
                    "human": labels.index(Classification.HUMAN.value),
                    "vehicle": labels.index(Classification.VEHICLE.value)},
        "animal_name": "animal",
        "unknown_name": "unknown",
        "_clashes": clashes,
    }


def check_rules(model_dir: Path, info: dict[str, Any], tables_raw: dict[str, Any], country: str,
                n: int = 4000, seed: int = 0) -> tuple[int, dict[str, int]]:
    """Compare l'ensemble du serveur à celui du paquet speciesnet sur des sorties tirées au hasard."""
    sys.path.insert(0, str(HERE.parent / "serveur"))
    from mediaserver import speciesnet as sn
    from speciesnet.ensemble import SpeciesNetEnsemble

    ensemble = SpeciesNetEnsemble(str(model_dir), geofence=True)
    tables = sn.Tables(tables_raw)
    labels = tables_raw["class_labels"]
    name_of = _names(tables_raw)
    allowed = [i for i in range(len(labels)) if i not in tables_raw["blocked_classes"]]
    blocked = list(tables_raw["blocked_classes"])
    special = list(tables_raw["special"].values())
    rng = np.random.default_rng(seed)
    mismatches = 0
    sources: dict[str, int] = {}
    for k in range(n):
        logits = rng.normal(0, 1, len(labels)).astype(np.float32)
        # on force des cas utiles : espèce du pays, espèce interdite, vide / humain, plus ou moins sûrs
        pool = (allowed, blocked, special)[k % 3] or allowed
        boost = rng.choice(pool, size=int(rng.integers(1, 4)), replace=False)
        logits[boost] += rng.uniform(4, 14, len(boost))
        if k % 5 == 0:  # une deuxième espèce du même genre, pour exercer les remontées
            logits[rng.choice(allowed)] += rng.uniform(6, 12)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        det_label = ("animal", "human", "vehicle")[int(rng.integers(0, 3))] if k % 4 == 0 else "animal"
        det_conf = float(rng.choice([0.05, 0.15, 0.3, 0.6, 0.9]))
        mine = sn.combine(probs, det_label, det_conf, tables)
        sources[mine.source] = sources.get(mine.source, 0) + 1

        order = np.argsort(-probs)[:5]
        rollup = ensemble.rollup_index.compute(probs[np.newaxis])[0]
        classif = {"classes": [labels[i] for i in order], "scores": [float(probs[i]) for i in order],
                   "rollup_scores": ensemble.rollup_index.to_dict(rollup, sn.ROLLUP_THRESHOLD)}
        det = {"category": "1", "label": det_label, "conf": det_conf, "bbox": [0.1, 0.1, 0.5, 0.5]}
        out = ensemble.combine(
            ["x"], {"x": {"detections": [{**det, "raw_classifications": {k2: v for k2, v in classif.items()
                                                                         if k2 != "rollup_scores"},
                                          "rollup_scores": classif["rollup_scores"]}]}},
            {"x": {"detections": [det]}}, {"x": {"country": country}})[0]
        ref = out["detections"][0]["processed_classification"]
        ref_name = name_of.get(ref["class"], ref["class"])
        if ref_name != mine.name or abs(ref["score"] - mine.score) > 1e-5 or ref["source"] != mine.source:
            mismatches += 1
            if mismatches <= 5:
                print(f"  différence : SpeciesNet {ref_name} {ref['score']:.3f} ({ref['source']}) / "
                      f"serveur {mine.name} {mine.score:.3f} ({mine.source})")
    return mismatches, sources


# ---------------------------------------------------------------------------
# Vérification sur des photos : SpeciesNet d'origine contre pipeline du serveur
# ---------------------------------------------------------------------------

def _names(tables_raw: dict[str, Any]) -> dict[str, str]:
    """Étiquette complète SpeciesNet -> nom de sortie du serveur."""
    from speciesnet.constants import Classification

    names = dict(zip(tables_raw["class_labels"], tables_raw["class_names"]))
    names |= dict(zip(tables_raw["taxon_labels"], tables_raw["taxon_names"]))
    return names | {Classification.ANIMAL.value: "animal", Classification.UNKNOWN.value: "unknown",
                    Classification.BLANK.value: "blank", Classification.HUMAN.value: "human",
                    Classification.VEHICLE.value: "vehicle"}


def check_images(work: Path, meta: dict[str, Any], model_dir: Path, det_weights: Path,
                 images: list[Path], country: str) -> dict[str, Any]:
    from mediaserver import speciesnet as sn
    from mediaserver.models import ModelMeta, SpeciesNetPipeline
    from mediaserver.preprocess import decode_image
    from speciesnet.classifier import SpeciesNetClassifier
    from speciesnet.detector import SpeciesNetDetector
    from speciesnet.ensemble import SpeciesNetEnsemble
    from speciesnet.utils import BBox, load_rgb_image

    (work / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    server = SpeciesNetPipeline(work, ModelMeta.load(work / "meta.json"))
    names = _names(json.loads((work / "speciesnet.json").read_text(encoding="utf-8")))
    # copie locale du modèle SpeciesNet, pointée sur le détecteur déjà téléchargé
    local = work / "speciesnet_ref"
    shutil.copytree(model_dir, local, dirs_exist_ok=True)
    info = json.loads((local / "info.json").read_text(encoding="utf-8"))
    info["detector"] = str(det_weights)
    (local / "info.json").write_text(json.dumps(info), encoding="utf-8")
    detector = SpeciesNetDetector(str(local))
    classifier = SpeciesNetClassifier(str(local), device="cpu")
    ensemble = SpeciesNetEnsemble(str(local), geofence=True)

    def reference(path: Path):
        """SpeciesNet d'origine, limité comme le serveur à la meilleure boîte d'animal."""
        img = load_rgb_image(str(path))
        dets = detector.predict(str(path), detector.preprocess(img)).get("detections", [])
        animals = [d for d in dets if d["label"] == "animal" and d["conf"] >= sn.DETECTION_THRESHOLD]
        if not animals:
            return None
        d = animals[0]  # triées par confiance
        pred = classifier.predict(str(path), classifier.preprocess(img, [BBox(*d["bbox"])]),
                                  num_classes=5, min_rollup_score=sn.ROLLUP_THRESHOLD)
        c = pred["classifications_list"][0]
        classified = {**d, "raw_classifications": {"classes": c["classes"], "scores": c["scores"]},
                      "rollup_scores": c["rollup_scores"]}
        out = ensemble.combine([str(path)], {str(path): {"detections": [classified]}},
                               {str(path): {"detections": [d]}}, {str(path): {"country": country}})[0]
        pc = out["detections"][0]["processed_classification"]
        W, H = img.size
        x, y, w, h = d["bbox"]
        return names.get(pc["class"], pc["class"]), float(pc["score"]), [x * W, y * H, (x + w) * W, (y + h) * H]

    stats = {"images": 0, "same_empty": 0, "both_animal": 0, "same_label": 0, "min_box_iou": 1.0,
             "max_score_diff": 0.0, "differences": []}
    for path in images:
        ref = reference(path)
        best, mine = server.analyse(decode_image(path.read_bytes()))
        stats["images"] += 1
        ref_fauna = ref is not None and ref[0] not in sn.NOT_FAUNA
        mine_fauna = mine is not None and mine.name not in sn.NOT_FAUNA
        stats["same_empty"] += ref_fauna == mine_fauna
        if ref_fauna and mine_fauna:
            stats["both_animal"] += 1
            stats["min_box_iou"] = min(stats["min_box_iou"], iou(ref[2], [float(v) for v in best.box]))
            if ref[0] == mine.name:
                stats["same_label"] += 1
                stats["max_score_diff"] = max(stats["max_score_diff"], abs(ref[1] - mine.score))
        ref_txt = f"{ref[0]} {ref[1]:.2f}" if ref else "rien"
        mine_txt = f"{mine.name} {mine.score:.2f}" if mine else "rien"
        if (ref[0] if ref else None) != (mine.name if mine else None):
            stats["differences"].append(f"{path.name} : SpeciesNet {ref_txt} / serveur {mine_txt}")
        print(f"  {path.name} : {mine_txt}")
    return stats


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def label_columns(tables: dict[str, Any]) -> dict[str, list[str]]:
    """labels (français), labels_en et labels_sci de meta.json, dans le même ordre."""
    sys.path.insert(0, str(HERE.parent / "serveur"))
    from mediaserver.speciesnet import Tables

    info = {"animal": ("animal", "Animalia")}
    for kind in ("class", "taxon"):
        for fr, en, lab in zip(tables[f"{kind}_names"], tables[f"{kind}_names_en"], tables[f"{kind}_labels"]):
            info.setdefault(fr, (en, sci_name(taxon_path(lab))))
    outputs = Tables(tables).outputs()
    return {"labels": ["background", *outputs],
            "labels_en": ["background", *(info[n][0] for n in outputs)],
            "labels_sci": ["background", *(info[n][1] for n in outputs)]}


def rebuild_tables(out: Path, work: Path, tables: dict[str, Any]) -> None:
    """--tables-only : nouvelles tables et nouveaux labels pour un modèle déjà exporté."""
    meta_path = out / "meta.json"
    if not meta_path.is_file() or not (out / "classifier.onnx").is_file():
        raise SystemExit(f"--tables-only : pas de modèle exporté dans {out}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("region", {}).get("country") != tables["country"]:
        raise SystemExit("--tables-only ne change pas de pays : refaire l'export complet")
    meta.update(label_columns(tables))
    meta["tables_rebuilt_at"] = datetime.now().isoformat(timespec="seconds")
    meta_text = json.dumps(meta, indent=2, ensure_ascii=False)
    backup(out, ["speciesnet.json", "meta.json"])
    (work / "speciesnet.json").replace(out / "speciesnet.json")
    meta_path.write_text(meta_text, encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"tables refaites dans {out} ({len(meta['labels']) - 1} sorties possibles)")


# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"modèle Kaggle ou dossier local déjà téléchargé (défaut {DEFAULT_MODEL})")
    p.add_argument("--country", default="GUF", choices=sorted(REGIONS),
                   help="pays ISO 3166-1 alpha-3 dont on garde les espèces (GUF = Guyane)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--check-images", type=Path, help="dossier de photos pour comparer avec SpeciesNet d'origine")
    p.add_argument("--max-check", type=int, default=50, help="nombre maximal de photos vérifiées")
    p.add_argument("--fetch-french-names", action="store_true",
                   help="compléter speciesnet_noms_fr.csv avec TAXREF (internet) avant de construire les tables")
    p.add_argument("--tables-only", action="store_true",
                   help="refaire seulement speciesnet.json et les labels de meta.json (réseaux ONNX gardés)")
    args = p.parse_args()

    model_dir = fetch_model(args.model)
    info = json.loads((model_dir / "info.json").read_text(encoding="utf-8"))
    if info.get("type") != "always_crop":
        raise SystemExit(f"modèle {info.get('type')} : seul le classifieur « always_crop » (variante a) est géré")
    det_weights = fetch_detector(info["detector"]) if str(info["detector"]).startswith("http") \
        else model_dir / info["detector"]
    region = REGIONS[args.country]
    print(f"SpeciesNet {info['version']} ({model_dir}), détecteur {det_weights.name}, pays {args.country}")

    work = args.out / ".export_tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    print("tables de l'ensemble (taxonomie, espèces du pays)...")
    tables = build_tables(model_dir, info, args.country)
    if args.fetch_french_names:
        fetch_french_names(tables)
        tables = build_tables(model_dir, info, args.country)
    clashes = tables.pop("_clashes")
    if clashes:
        print(f"  {len(clashes)} nom(s) commun(s) partagé(s), précisés par le nom scientifique : {clashes[:5]}")
    n_allowed = len(tables["class_names"]) - len(tables["blocked_classes"])
    print(f"  {n_allowed} classes possibles sur {len(tables['class_names'])} en {args.country}")
    print("vérification des règles de l'ensemble contre le paquet speciesnet...")
    mismatches, sources = check_rules(model_dir, info, tables, args.country)
    if mismatches:
        raise SystemExit(f"{mismatches} différence(s) entre les règles du serveur et celles de SpeciesNet")
    print("  règles identiques sur 4000 cas tirés au hasard ; règles appliquées :")
    for source, count in sorted(sources.items(), key=lambda kv: -kv[1]):
        print(f"    {count:5d}  {source}")
    (work / "speciesnet.json").write_text(json.dumps(tables, ensure_ascii=False), encoding="utf-8")
    if args.tables_only:
        rebuild_tables(args.out, work, tables)
        return

    print("export du classifieur (EfficientNetV2-M, ~ 220 Mo)...")
    classifier = load_classifier(model_dir / info["classifier"])
    diff_c = export_classifier(classifier, work / "classifier.onnx")
    print(f"  classifieur ONNX vérifié (écart max {diff_c:.1e})")
    print("export du détecteur (MegaDetector v5a, ~ 280 Mo)...")
    det_info = export_detector(load_detector(det_weights), work / "detector.onnx")
    print(f"  détecteur ONNX vérifié (écart max {det_info['diff']:.1e})")

    meta = {
        "task": "fauna",
        "kind": "image",
        "pipeline": "speciesnet",
        "region": {**region, "country": args.country},
        **label_columns(tables),
        "version": f"{datetime.now():%Y%m%d-%H%M}-speciesnet-{info['version']}",
        "detector": {
            "file": "detector.onnx", "format": "yolov5", "size": 1280, "stride": det_info["stride"], "auto": True,
            "pad_value": 114, "min_conf": 0.01, "classify_threshold": 0.1, "animal_class": 0,
            "classes": det_info["classes"],
        },
        "classifier": {"file": "classifier.onnx", "tables": "speciesnet.json", "size": 480,
                       "input": "NHWC float32 [0, 1]", "output": "logits"},
        "verify_labels": VERIFY_LABELS,
        "source": {**SOURCE, "release": info["version"], "kaggle": args.model,
                   "classifier_weights": info["classifier"], "detector_weights": det_weights.name,
                   "sha256": {info["classifier"]: sha256(model_dir / info["classifier"]),
                              det_weights.name: sha256(det_weights)}},
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }

    if args.check_images:
        images = sorted(f for f in args.check_images.expanduser().rglob("*") if f.suffix.lower() in IMAGE_EXT)
        images = images[:args.max_check]
        if not images:
            raise SystemExit(f"aucune photo dans {args.check_images}")
        print(f"vérification sur {len(images)} photos (SpeciesNet d'origine contre serveur)...")
        stats = check_images(work, meta, model_dir, det_weights, images, args.country)
        n = stats["images"]
        print(f"  animal / rien identique : {stats['same_empty']}/{n}")
        print(f"  même nom                : {stats['same_label']}/{stats['both_animal']}")
        print(f"  IoU minimale des boîtes : {stats['min_box_iou']:.3f}")
        print(f"  écart max de score      : {stats['max_score_diff']:.3f}")
        for line in stats["differences"]:
            print(f"  différence : {line}")
        meta["check"] = {k: v for k, v in stats.items() if k != "differences"} | {"differences": len(stats["differences"])}
        shutil.rmtree(work / "speciesnet_ref", ignore_errors=True)
    else:
        print("pas de --check-images : l'équivalence sur de vraies photos n'est pas vérifiée")

    meta_text = json.dumps(meta, indent=2, ensure_ascii=False)
    args.out.mkdir(parents=True, exist_ok=True)
    backup(args.out, ["detector.onnx", "classifier.onnx", "speciesnet.json", "meta.json"])
    for name in ("detector.onnx", "classifier.onnx", "speciesnet.json"):
        (work / name).replace(args.out / name)
    (args.out / "meta.json").write_text(meta_text, encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nmodèle faune Guyane écrit dans {args.out} (version {meta['version']})")
    print("le serveur le charge au prochain démarrage : python -m mediaserver")


if __name__ == "__main__":
    sys.exit(main())
