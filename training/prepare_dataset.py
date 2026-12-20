"""Répartit un dossier brut « un sous-dossier par classe » en train / val / test.

    python prepare_dataset.py data/raw/fauna data/fauna
    python prepare_dataset.py data/raw/sound data/sound --val 0.15 --test 0.15

Entrée :  data/raw/fauna/chevreuil/*.jpg, data/raw/fauna/background/*.jpg, ...
Sortie :  data/fauna/train/chevreuil/..., data/fauna/val/..., data/fauna/test/...

La répartition est faite classe par classe (chaque classe garde les mêmes
proportions) et toujours de la même façon pour une graine donnée. Les fichiers
sont copiés (ou liés avec --link pour économiser la place).

Attention aux images quasi identiques (rafale d'un piège photo, même vidéo) :
si elles tombent à la fois dans train et test, le score de test est trop
optimiste. Mettre chaque rafale dans un sous-dossier : `--group-by-folder`
garde alors tout le sous-dossier du même côté.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".wav"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--link", action="store_true", help="liens symboliques au lieu de copies")
    p.add_argument("--group-by-folder", action="store_true",
                   help="les fichiers d'un même sous-dossier de classe restent ensemble")
    p.add_argument("--force", action="store_true", help="écraser dst s'il existe")
    args = p.parse_args()

    if args.dst.exists():
        if not args.force:
            raise SystemExit(f"{args.dst} existe déjà (utiliser --force pour le remplacer)")
        shutil.rmtree(args.dst)

    rng = random.Random(args.seed)
    classes = sorted(d for d in args.src.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise SystemExit(f"aucun sous-dossier de classe dans {args.src}")

    print(f"{'classe':<22}{'train':>7}{'val':>7}{'test':>7}")
    for cls in classes:
        groups: dict[str, list[Path]] = defaultdict(list)
        for f in sorted(cls.rglob("*")):
            if f.is_file() and f.suffix.lower() in EXTENSIONS:
                key = str(f.parent.relative_to(cls)) if args.group_by_folder else str(f.relative_to(cls))
                groups[key].append(f)
        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(keys)
        n_test = round(n * args.test)
        n_val = round(n * args.val)
        if n >= 3:  # au moins un exemple de chaque côté quand c'est possible
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        splits = {"test": keys[:n_test], "val": keys[n_test:n_test + n_val], "train": keys[n_test + n_val:]}

        counts = {}
        for split, split_keys in splits.items():
            out_dir = args.dst / split / cls.name
            out_dir.mkdir(parents=True, exist_ok=True)
            count = 0
            for key in split_keys:
                for f in groups[key]:
                    target = out_dir / str(f.relative_to(cls)).replace(os.sep, "__")
                    if args.link:
                        target.symlink_to(f.resolve())
                    else:
                        shutil.copy2(f, target)
                    count += 1
            counts[split] = count
        print(f"{cls.name:<22}{counts['train']:>7}{counts['val']:>7}{counts['test']:>7}")


if __name__ == "__main__":
    main()
