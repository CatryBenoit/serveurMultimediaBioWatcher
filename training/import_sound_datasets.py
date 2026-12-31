"""Importe ESC-50, les tirs du Vietnam (Vu 2024) et de Belize (Katsis 2022) et les range par classe.

    python import_sound_datasets.py                       # ESC-50 (GitHub) + Vietnam (Zenodo, 378 Mo), automatique
    python import_sound_datasets.py --only katsis --katsis ~/Téléchargements/x48cwz364j-3.zip
    python prepare_dataset.py data/raw/sound data/sound --group-by-folder
    python train_audio.py --data data/sound --sample-rate 8000

Résultat : data/raw/sound/<classe>/<groupe>/<fichier>.wav

Le « groupe » rassemble les extraits qui viennent d'un même enregistrement
(même source ESC-50, même rafale Katsis — un tir contrôlé a été capté par
13 micros en même temps). Avec `prepare_dataset.py --group-by-folder`, un
groupe ne se retrouve jamais à la fois dans train et dans test : sinon le
score de test serait faussement bon.

IMPORTANT : les fichiers Katsis sont enregistrés à 8 kHz, ESC-50 à 44,1 kHz.
Entraîner avec `--sample-rate 8000` : tous les sons sont alors ramenés à la
même bande de fréquences, sinon le modèle apprendrait « son étouffé = coup
de feu » au lieu de reconnaître le tir.

L'archive Vietnam contient aussi 510 tirs Katsis : le jeu complet Katsis
(Mendeley, téléchargement manuel) n'apporte en plus que ses 35 000 fonds
sonores du Belize. Avec --katsis, les tirs Katsis viennent de Mendeley et ceux
de l'archive Vietnam sont ignorés, pour ne pas les compter deux fois.

Licences (à citer dans le rapport, voir data/raw/sound/SOURCES.md) :
- ESC-50 : K. J. Piczak, ACM Multimedia 2015 — CC BY-NC 3.0
- Vu et al., Ecological Indicators (2024), données Zenodo
  doi:10.5281/zenodo.13893977 — CC BY 4.0
- Katsis et al., Ecological Indicators 141 (2022), données Mendeley
  doi:10.17632/x48cwz364j.3 — CC BY 4.0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER_AGENT = "biowatcher-training/0.1 (dataset import)"

# ---------------------------------------------------------------------------
# ESC-50 : catégorie d'origine -> classe BioWatcher
# ---------------------------------------------------------------------------
ESC50_URL = "https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master"
ESC50_CLASSES = {
    "chainsaw": "tronconneuse",
    "engine": "moteur",
    # bruits de forêt sans événement à signaler
    "rain": "background",
    "wind": "background",
    "crickets": "background",
    "insects": "background",
    "chirping_birds": "background",
    "thunderstorm": "background",
    "crow": "background",
    "frog": "background",
    "water_drops": "background",
}

# ---------------------------------------------------------------------------
# Katsis : à télécharger à la main (Mendeley protège ses fichiers par une
# vérification anti-robot), puis ce script les range.
# ---------------------------------------------------------------------------
KATSIS_PAGE = "https://data.mendeley.com/datasets/x48cwz364j/3"
# écart (en secondes) au-delà duquel deux enregistrements appartiennent à des événements différents
KATSIS_GAP_SECONDS = 10

# ---------------------------------------------------------------------------
# Vietnam (Vu et al. 2024) : téléchargé automatiquement depuis Zenodo.
# Contient aussi 510 coups de feu Katsis (Belize), reconnaissables à leur nom
# hexadécimal : on les range comme Katsis, sauf --vietnam-no-belize.
# ---------------------------------------------------------------------------
VIETNAM_URL = "https://zenodo.org/records/13893977/files/clipsforzenodo.zip?download=1"
VIETNAM_MD5 = "beaa5e5711246cea2dbad361ffb7cf02"
VIETNAM_LABELS = {"gunshot": "coup_de_feu", "noise": "background"}
VIETNAM_RECORDING = re.compile(r"(\d{8}_\d{6})")

SOURCES_MD = """# Sources des sons

## ESC-50
K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.*
Proceedings of the 23rd ACM International Conference on Multimedia, 2015.
https://github.com/karolpiczak/ESC-50 — licence CC BY-NC 3.0 (usage non commercial).
Catégories utilisées : {esc}

## Tropical forest gunshot classification training audio dataset
L. Katsis et al. Mendeley Data, v3, 2022. doi:10.17632/x48cwz364j.3 — licence CC BY 4.0.
Article : Katsis et al., *Automated detection of gunshots in tropical forests using
convolutional neural networks*, Ecological Indicators 141 (2022).
Enregistrements AudioMoth à 8 kHz, Belize. Fichiers utilisés : tous les coups de feu
(train + validation) et un tirage aléatoire des fonds sonores.

## Gunshot sound files from passive acoustic monitoring data in Vietnam
T. T. Vu, D. V. Phan, T. S. Le, D. J. Clink. Zenodo, 2024. doi:10.5281/zenodo.13893977 —
licence CC BY 4.0. Article : Vu et al., *Investigating hunting in a protected area in
Southeast Asia using passive acoustic monitoring with mobile smartphones and deep
learning*, Ecological Indicators (2024).
Parc national de Chu Mom Ray (Vietnam), smartphones à 16 kHz, extraits de 3 s
annotés à la main. Fichiers utilisés : tous les coups de feu, un tirage aléatoire
des fonds sonores (`vietnam_*`) et les coups de feu Katsis livrés dans la même
archive (`belize_*`).

Modifications : fichiers renommés et rangés par classe BioWatcher.
"""


def download_file(url: str, path: Path) -> None:
    if path.exists():
        print(f"déjà téléchargé : {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"téléchargement de {url}")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:7.1f} Mo", end="", flush=True)
    print()
    tmp.replace(path)


def import_esc50(dest: Path, downloads: Path) -> dict[str, int]:
    archive = downloads / "ESC-50-master.zip"
    download_file(ESC50_URL, archive)
    counts: dict[str, int] = {}
    with zipfile.ZipFile(archive) as zf:
        meta_name = next(n for n in zf.namelist() if n.endswith("meta/esc50.csv"))
        audio_dir = meta_name.rsplit("meta/", 1)[0] + "audio/"
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open(meta_name), encoding="utf-8")))
        for row in rows:
            target = ESC50_CLASSES.get(row["category"])
            if target is None:
                continue
            # un groupe = un enregistrement Freesound d'origine (src_file)
            out = dest / target / f"esc50_{row['src_file']}" / f"esc50_{row['category']}_{row['filename']}"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(audio_dir + row["filename"]))
            counts[target] = counts.get(target, 0) + 1
    return counts


def katsis_timestamp(filename: str) -> int | None:
    """Les 8 premiers caractères du nom = horodatage UNIX en hexadécimal."""
    try:
        return int(filename[:8], 16)
    except ValueError:
        return None


def katsis_groups(names: list[str]) -> dict[str, str]:
    """Regroupe les enregistrements proches dans le temps (un même tir capté par plusieurs micros)."""
    stamped = sorted((katsis_timestamp(n), n) for n in names if katsis_timestamp(n) is not None)
    groups, group, previous = {}, 0, None
    for ts, name in stamped:
        if previous is not None and ts - previous > KATSIS_GAP_SECONDS:
            group += 1
        groups[name] = f"katsis_{group:05d}"
        previous = ts
    for name in names:
        groups.setdefault(name, "katsis_sans_date")
    return groups


def katsis_label(parts: tuple[str, ...]) -> str | None:
    lowered = [p.lower() for p in parts]
    if "gunshot" in lowered:
        return "coup_de_feu"
    if "background" in lowered or "background.zip" in lowered:
        return "background"
    return None


def collect_katsis(source: Path, work: Path) -> dict[str, list[tuple[str, Path]]]:
    """Trouve les WAV Katsis dans un dossier ou un zip « Download All » (zips imbriqués compris).

    Renvoie {classe: [(nom de fichier, chemin local)]}.
    """
    if source.is_file() and zipfile.is_zipfile(source):
        target = work / "katsis"
        if not target.exists():
            print(f"décompression de {source} dans {target}")
            _safe_extract(source, target)
        source = target
    if not source.is_dir():
        raise SystemExit(f"{source} n'est ni un dossier ni un zip")

    # les fonds sonores d'entraînement sont livrés dans un zip imbriqué (background.zip)
    for inner in list(source.rglob("*.zip")):
        target = inner.with_suffix("")
        if not target.exists():
            print(f"décompression de {inner}")
            _safe_extract(inner, target / "Background")

    found: dict[str, list[tuple[str, Path]]] = {}
    seen: set[str] = set()
    for wav in sorted(source.rglob("*")):
        if wav.suffix.lower() != ".wav" or not wav.is_file():
            continue
        label = katsis_label(wav.relative_to(source).parts)
        # un même enregistrement peut apparaître deux fois (zip + dossier) : on ne le garde qu'une fois
        if label is not None and wav.name.lower() not in seen:
            seen.add(wav.name.lower())
            found.setdefault(label, []).append((wav.name, wav))
    return found


def _safe_extract(archive: Path, target: Path) -> None:
    """Extrait seulement les .wav et .zip, à plat par dossier, sans jamais sortir de target."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in Path(info.filename).parts if p not in ("", ".", "..", "/")]
            if not parts or Path(parts[-1]).suffix.lower() not in (".wav", ".zip"):
                continue
            out = target.joinpath(*parts)
            if target.resolve() not in out.resolve().parents:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)


def import_katsis(dest: Path, source: Path, work: Path, max_background: int, seed: int) -> dict[str, int]:
    found = collect_katsis(source, work)
    if not found:
        raise SystemExit(f"aucun fichier Katsis (dossiers Gunshot / Background) trouvé dans {source}")

    # on repart de zéro pour Katsis : les groupes dépendent de l'ensemble des fichiers
    for old in dest.glob("*/katsis_*"):
        shutil.rmtree(old)

    counts: dict[str, int] = {}
    rng = random.Random(seed)
    for label, files in found.items():
        files = sorted(files)
        if label == "background" and len(files) > max_background:
            # 35 000 fonds écraseraient les autres classes : tirage aléatoire reproductible
            files = sorted(rng.sample(files, max_background))
        groups = katsis_groups([name for name, _ in files])
        kept = 0
        for name, path in files:
            with open(path, "rb") as f:
                if f.read(4) != b"RIFF":
                    print(f"ignoré (pas un WAV) : {path}")
                    continue
            out = dest / label / groups[name] / f"katsis_{Path(name).stem}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
            kept += 1
        counts[label] = kept
    return counts


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def vietnam_entries(archive: Path, keep_belize: bool) -> dict[str, dict[str, tuple[str, zipfile.ZipInfo]]]:
    """{classe: {nom de fichier: (groupe, entrée du zip)}}, sans doublons (un même clip est
    livré dans plusieurs dossiers de l'archive) ni fichiers macOS (__MACOSX, ._*)."""
    found: dict[str, dict[str, tuple[str, zipfile.ZipInfo]]] = {}
    belize: dict[str, zipfile.ZipInfo] = {}
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = info.filename.split("/")
            name = parts[-1]
            if (info.is_dir() or "__MACOSX" in parts or name.startswith(".")
                    or not name.lower().endswith(".wav") or len(parts) < 2):
                continue
            label = VIETNAM_LABELS.get(parts[-2].lower())
            if label is None:
                continue
            m = VIETNAM_RECORDING.search(name)
            if m is None:
                if label == "coup_de_feu" and katsis_timestamp(name) is not None:
                    belize.setdefault(name, info)
                continue
            # un groupe = un enregistrement d'origine (date_heure dans le nom)
            found.setdefault(label, {}).setdefault(name, (f"vietnam_{m.group(1)}", info))
    if keep_belize and belize:
        groups = katsis_groups(sorted(belize))
        for name, info in belize.items():
            found.setdefault("coup_de_feu", {})[name] = (groups[name].replace("katsis_", "belize_"), info)
    return found


def import_vietnam(dest: Path, downloads: Path, max_background: int, seed: int, keep_belize: bool) -> dict[str, int]:
    archive = downloads / "vietnam" / "clipsforzenodo.zip"
    download_file(VIETNAM_URL, archive)
    if file_md5(archive) != VIETNAM_MD5:
        raise SystemExit(f"{archive} : somme de contrôle incorrecte (téléchargement abîmé ?), le supprimer et relancer")
    found = vietnam_entries(archive, keep_belize)

    for old in [*dest.glob("*/vietnam_*"), *dest.glob("*/belize_*")]:
        shutil.rmtree(old)

    counts: dict[str, int] = {}
    rng = random.Random(seed)
    with zipfile.ZipFile(archive) as zf:
        for label, files in found.items():
            names = sorted(files)
            if label == "background" and len(names) > max_background:
                names = sorted(rng.sample(names, max_background))
            kept = 0
            for name in names:
                group, info = files[name]
                data = zf.read(info)
                if data[:4] != b"RIFF":
                    print(f"ignoré (pas un WAV) : {info.filename}")
                    continue
                prefix = "belize" if group.startswith("belize_") else "vietnam"
                out = dest / label / group / f"{prefix}_{Path(name).stem}.wav"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                kept += 1
            counts[label] = kept
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=HERE / "data" / "raw" / "sound")
    p.add_argument("--downloads", type=Path, default=HERE / "data" / "downloads",
                   help="où garder les archives téléchargées")
    p.add_argument("--only", choices=["esc50", "katsis", "vietnam"], action="append",
                   help="ne traiter que ce jeu (répétable)")
    p.add_argument("--vietnam-max-background", type=int, default=1000,
                   help="nombre maximal de fonds sonores vietnamiens gardés (tirage aléatoire)")
    p.add_argument("--vietnam-no-belize", action="store_true",
                   help="ignorer les tirs Katsis livrés avec le jeu Vietnam (si Katsis est déjà importé)")
    p.add_argument("--katsis", type=Path,
                   help=f"zip « Download All » ou dossier décompressé du jeu Katsis ({KATSIS_PAGE})")
    p.add_argument("--katsis-max-background", type=int, default=1500,
                   help="nombre maximal de fonds sonores Katsis gardés (tirage aléatoire)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--delete-archives", action="store_true", help="supprimer le zip ESC-50 après import")
    args = p.parse_args()

    wanted = set(args.only or ["esc50", "vietnam", "katsis"])
    total: dict[str, dict[str, int]] = {}
    if "esc50" in wanted:
        total["ESC-50"] = import_esc50(args.dest, args.downloads)
        if args.delete_archives:
            shutil.rmtree(args.downloads, ignore_errors=True)
    if "vietnam" in wanted:
        total["Vietnam"] = import_vietnam(args.dest, args.downloads, args.vietnam_max_background, args.seed,
                                          keep_belize=not args.vietnam_no_belize and args.katsis is None)
    if "katsis" in wanted:
        if args.katsis is None and "vietnam" in wanted:
            print("\nKatsis : coups de feu déjà fournis par l'archive Vietnam (dossiers belize_*).")
        elif args.katsis is None:
            print(f"\nKatsis : télécharger le jeu à la main sur {KATSIS_PAGE} (bouton « Download All »),")
            print("puis relancer avec --only katsis --katsis <chemin du zip ou du dossier>")
        else:
            total["Katsis"] = import_katsis(args.dest, args.katsis, args.downloads,
                                            args.katsis_max_background, args.seed)

    args.dest.mkdir(parents=True, exist_ok=True)
    esc = ", ".join(f"{k} -> {v}" for k, v in ESC50_CLASSES.items())
    (args.dest / "SOURCES.md").write_text(SOURCES_MD.format(esc=esc), encoding="utf-8")

    print("\nfichiers par classe :")
    classes = sorted({c for counts in total.values() for c in counts})
    for c in classes:
        detail = ", ".join(f"{src} {counts[c]}" for src, counts in total.items() if c in counts)
        print(f"  {c:<14} {sum(counts.get(c, 0) for counts in total.values()):>5}  ({detail})")
    print(f"\nrangés dans {args.dest}")
    print("suite : python prepare_dataset.py data/raw/sound data/sound --group-by-folder")
    print("        python train_audio.py --data data/sound --sample-rate 8000")


if __name__ == "__main__":
    sys.exit(main())
