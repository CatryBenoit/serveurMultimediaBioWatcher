"""Importe Pyro-SDIS (Pyronear, caméras de surveillance des SDIS) et range les images en smoke / background.

    python import_smoke_datasets.py                       # ~ 1,3 Go depuis Hugging Face, une seule fois
    python prepare_dataset.py data/raw/smoke data/smoke --group-by-folder
    python train_image.py --task smoke --data data/smoke --size 320

Fichiers déjà téléchargés (pas d'accès à Hugging Face, autre version...) :

    python import_smoke_datasets.py --parquet chemin/train-00000-of-00003.parquet chemin/val-00000-of-00001.parquet

Résultat : data/raw/smoke/<classe>/<groupe>/<fichier>.jpg

- une image avec au moins une boîte (format YOLO) -> `smoke` ;
- une image sans annotation -> `background`. Ce sont des fausses alertes du
  système Pyronear (nuages, brume, contre-jour...) : les fonds les plus utiles.

Le « groupe » rassemble les images qui se ressemblent trop pour être séparées
entre train et test. Par défaut, une caméra = un groupe (`--group camera`) :
le score de test mesure alors le modèle sur des caméras qu'il n'a jamais vues,
comme les futures caméras BioWatcher. `--group sequence` coupe plutôt chaque
caméra en séquences (images à moins de 30 min d'intervalle) : plus de groupes,
mais un score un peu plus optimiste. Dans les deux cas, utiliser
`prepare_dataset.py --group-by-folder`.

Pyro-SDIS v2.0 contient environ 10 700 images de fumée pour 1 600 fonds : les
poids de classe de `train_image.py` compensent, mais il est conseillé
d'ajouter d'autres fonds (paysages forestiers, FIgLib avant l'ignition...).

Licence (à citer dans le rapport, voir data/raw/smoke/SOURCES.md) :
- Pyro-SDIS, Pyronear Team, Hugging Face (pyronear/pyro-sdis) — Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import unicodedata
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Iterator

from import_sound_datasets import USER_AGENT, download_file

HERE = Path(__file__).resolve().parent

HF_REPO = "pyronear/pyro-sdis"
HF_PAGE = f"https://huggingface.co/datasets/{HF_REPO}"
HF_API = "https://huggingface.co/api/datasets/" + HF_REPO + "/revision/{revision}"
HF_FILE = "https://huggingface.co/datasets/" + HF_REPO + "/resolve/{sha}/{name}"

SMOKE, BACKGROUND = "smoke", "background"
PREFIX = "pyro_"  # tous les dossiers créés par ce script commencent ainsi
DATE_FORMAT = "%Y-%m-%dT%H-%M-%S"
SEQUENCE_GAP = timedelta(minutes=30)
METADATA_COLUMNS = ["annotations", "image_name", "partner", "camera", "date"]

SOURCES_MD = """# Sources des images de fumée

## Pyro-SDIS
Pyronear Team. *Pyro-SDIS Dataset.* Hugging Face, {url}
Révision : {revision} (commit {sha}) — licence Apache-2.0.
Images des caméras de détection de feux de forêt des SDIS français, annotées
au format YOLO (classe unique : fumée). Les images sans annotation sont des
fausses alertes du système Pyronear.

Utilisation : image annotée -> `smoke`, image sans annotation -> `background`.
Regroupement des images : par {group}.

Modifications : images extraites des fichiers parquet, renommées et rangées
par classe BioWatcher ; annotations (boîtes) non utilisées.
"""


@dataclass(frozen=True)
class Row:
    source: str           # nom du fichier parquet
    index: int            # numéro de ligne dans ce fichier
    image_name: str
    partner: str
    camera: str
    date: datetime | None
    label: str | None     # None : annotation illisible, image ignorée


# ---------------------------------------------------------------------------
# Lecture des métadonnées et décisions (sans pyarrow : testable seul)
# ---------------------------------------------------------------------------

def label_of(annotations: str | None) -> str | None:
    """Chaîne YOLO « classe xc yc w h » par ligne ; vide = pas de fumée."""
    lines = [line.split() for line in (annotations or "").strip().splitlines() if line.strip()]
    if not lines:
        return BACKGROUND
    try:
        for parts in lines:
            if len(parts) != 5:
                return None
            [float(v) for v in parts]
    except ValueError:
        return None
    return SMOKE


def parse_date(value: str | None) -> datetime | None:
    try:
        return datetime.strptime((value or "").strip(), DATE_FORMAT)
    except ValueError:
        return None


def slug(text: str | None, default: str = "inconnu") -> str:
    """Minuscules, sans accent ni espace : utilisable comme nom de dossier."""
    ascii_text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    cleaned = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return cleaned or default


def make_row(source: str, index: int, record: dict) -> Row:
    return Row(source=source, index=index,
               image_name=str(record.get("image_name") or f"{source}_{index}"),
               partner=str(record.get("partner") or ""), camera=str(record.get("camera") or ""),
               date=parse_date(record.get("date")), label=label_of(record.get("annotations")))


def camera_key(row: Row) -> str:
    return f"{PREFIX}{slug(row.partner)}_{slug(row.camera)}"


def assign_groups(rows: Iterable[Row], mode: str) -> dict[Row, str]:
    """Dossier de groupe de chaque image : par caméra, ou par séquence dans chaque caméra."""
    rows = list(rows)
    if mode == "camera":
        return {row: camera_key(row) for row in rows}
    if mode != "sequence":
        raise ValueError(mode)

    by_camera: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_camera[camera_key(row)].append(row)
    groups: dict[Row, str] = {}
    for cam, cam_rows in by_camera.items():
        dated = sorted((r for r in cam_rows if r.date is not None), key=lambda r: (r.date, r.source, r.index))
        seq, previous = 0, None
        for row in dated:
            if previous is not None and row.date - previous > SEQUENCE_GAP:
                seq += 1
            groups[row] = f"{cam}_{seq:04d}"
            previous = row.date
        for row in cam_rows:
            groups.setdefault(row, f"{cam}_sans_date")
    return groups


def subsample(rows: list[Row], max_per_class: int | None, seed: int) -> list[Row]:
    """Tirage aléatoire reproductible d'au plus `max_per_class` images par classe."""
    if not max_per_class:
        return rows
    rng = random.Random(seed)
    kept: list[Row] = []
    for label in sorted({r.label for r in rows}):
        of_label = [r for r in rows if r.label == label]
        if len(of_label) > max_per_class:
            of_label = rng.sample(of_label, max_per_class)
        kept.extend(of_label)
    return sorted(kept, key=lambda r: (r.source, r.index))


def image_extension(data: bytes, image_name: str) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    suffix = Path(image_name).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} else None


def image_bytes(value) -> bytes | None:
    """Colonne `image` d'un parquet Hugging Face : {"bytes": ..., "path": ...} ou directement des octets."""
    if isinstance(value, dict):
        value = value.get("bytes")
    return bytes(value) if value else None


def write_images(dest: Path, plan: dict[Row, str],
                 images: Callable[[str], Iterator[tuple[int, object]]]) -> dict[str, int]:
    """Écrit chaque image prévue dans dest/<classe>/<groupe>/. `images(source)` donne (ligne, valeur)."""
    # on repart de zéro : les groupes dépendent de l'ensemble des images
    for old in dest.glob(f"*/{PREFIX}*"):
        shutil.rmtree(old)

    wanted: dict[str, dict[int, Row]] = defaultdict(dict)
    for row in plan:
        wanted[row.source][row.index] = row

    counts: dict[str, int] = defaultdict(int)
    used: set[Path] = set()
    for source in sorted(wanted):
        rows = wanted[source]
        for index, value in images(source):
            row = rows.get(index)
            if row is None:
                continue
            data = image_bytes(value)
            ext = image_extension(data, row.image_name) if data else None
            if ext is None:
                print(f"ignoré (image illisible) : {source} ligne {index}")
                counts["illisibles"] += 1
                continue
            folder = dest / row.label / plan[row]
            out = folder / f"{PREFIX}{slug(Path(row.image_name).stem, f'{index}')}{ext}"
            if out in used:  # même nom d'origine dans deux lignes
                out = folder / f"{out.stem}_{slug(Path(source).stem)}_{index}{ext}"
            used.add(out)
            folder.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            counts[row.label] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Hugging Face et parquet
# ---------------------------------------------------------------------------

def resolve_revision(revision: str) -> tuple[str, list[str]]:
    """Commit exact de la révision demandée et liste de ses fichiers parquet de données."""
    req = urllib.request.Request(HF_API.format(revision=revision), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = json.load(resp)
    names = sorted(s["rfilename"] for s in info.get("siblings", [])
                   if s["rfilename"].startswith("data/") and s["rfilename"].endswith(".parquet"))
    if not names:
        raise SystemExit(f"aucun fichier parquet dans {HF_PAGE} (révision {revision})")
    return info["sha"], names


def download_parquets(downloads: Path, revision: str) -> tuple[str, list[Path]]:
    sha, names = resolve_revision(revision)
    folder = downloads / "pyro-sdis" / sha[:12]
    paths = []
    for name in names:
        path = folder / Path(name).name
        download_file(HF_FILE.format(sha=sha, name=name), path)
        paths.append(path)
    return sha, paths


def _pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("pyarrow manque : pip install -r requirements.txt") from None
    return pq


def read_rows(paths: list[Path]) -> list[Row]:
    pq = _pyarrow()
    rows = []
    for path in paths:
        pf = pq.ParquetFile(path)
        columns = [c for c in METADATA_COLUMNS if c in pf.schema_arrow.names]
        if "annotations" not in columns:
            raise SystemExit(f"{path} : colonne « annotations » absente, ce n'est pas un fichier Pyro-SDIS")
        index = 0
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            for record in batch.to_pylist():
                rows.append(make_row(path.name, index, record))
                index += 1
    return rows


def parquet_images(paths: list[Path]) -> Callable[[str], Iterator[tuple[int, object]]]:
    pq = _pyarrow()
    by_name = {p.name: p for p in paths}

    def images(source: str) -> Iterator[tuple[int, object]]:
        index = 0
        # petits lots : les images font plusieurs centaines de Ko
        for batch in pq.ParquetFile(by_name[source]).iter_batches(batch_size=64, columns=["image"]):
            for value in batch.column("image").to_pylist():
                yield index, value
                index += 1
    return images


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=HERE / "data" / "raw" / "smoke")
    p.add_argument("--downloads", type=Path, default=HERE / "data" / "downloads",
                   help="où garder les fichiers parquet téléchargés")
    p.add_argument("--revision", default="main",
                   help="branche, tag (ex. v1.0) ou commit Hugging Face ; le commit exact est noté dans SOURCES.md")
    p.add_argument("--parquet", type=Path, nargs="+",
                   help="fichiers parquet Pyro-SDIS déjà téléchargés (pas de téléchargement)")
    p.add_argument("--group", choices=["camera", "sequence"], default="camera",
                   help="ce qui ne doit jamais être coupé entre train et test (défaut : caméra)")
    p.add_argument("--max-per-class", type=int,
                   help="nombre maximal d'images gardées par classe (tirage aléatoire)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delete-archives", action="store_true", help="supprimer les parquet après import")
    args = p.parse_args()

    if args.parquet:
        missing = [str(x) for x in args.parquet if not x.is_file()]
        if missing:
            raise SystemExit(f"fichiers introuvables : {', '.join(missing)}")
        if len({x.name for x in args.parquet}) != len(args.parquet):
            raise SystemExit("deux fichiers parquet portent le même nom")
        paths, sha, revision = list(args.parquet), "inconnu (fichiers locaux)", "fichiers locaux"
    else:
        sha, paths = download_parquets(args.downloads, args.revision)
        revision = args.revision

    rows = read_rows(paths)
    unreadable = [r for r in rows if r.label is None]
    if unreadable:
        print(f"{len(unreadable)} images ignorées (annotation illisible)")
    rows = subsample([r for r in rows if r.label is not None], args.max_per_class, args.seed)
    plan = assign_groups(rows, args.group)
    counts = write_images(args.dest, plan, parquet_images(paths))

    if args.delete_archives and not args.parquet:
        shutil.rmtree(paths[0].parent, ignore_errors=True)

    args.dest.mkdir(parents=True, exist_ok=True)
    group_text = "caméra" if args.group == "camera" else "séquence (même caméra, moins de 30 min d'écart)"
    (args.dest / "SOURCES.md").write_text(
        SOURCES_MD.format(url=HF_PAGE, revision=revision, sha=sha, group=group_text), encoding="utf-8")

    n_groups = {label: len({g for r, g in plan.items() if r.label == label}) for label in (BACKGROUND, SMOKE)}
    print("\nimages par classe :")
    for label in (BACKGROUND, SMOKE):
        print(f"  {label:<11} {counts.get(label, 0):>6}  ({n_groups[label]} groupes)")
    if counts.get("illisibles"):
        print(f"  illisibles  {counts['illisibles']:>6}")
    print(f"\nrangées dans {args.dest}")
    print("suite : python prepare_dataset.py data/raw/smoke data/smoke --group-by-folder")
    print("        python train_image.py --task smoke --data data/smoke --size 320")


if __name__ == "__main__":
    sys.exit(main())
