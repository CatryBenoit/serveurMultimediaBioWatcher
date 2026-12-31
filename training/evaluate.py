"""Évalue un modèle exporté exactement comme le serveur l'utilise (ONNX + seuils).

    python evaluate.py --task fauna --data data/fauna/test
    python evaluate.py --task sound --data data/sound/test --report 0.5 --confident 0.8

Contrairement au score affiché à la fin de l'entraînement (calculé par
PyTorch), ce script passe par `mediaserver` : chargement ONNX, prétraitement,
découpage des sons en fenêtres, seuils de décision. C'est le chiffre à mettre
dans le rapport. Il permet aussi de choisir les seuils (--report, --confident).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import common
from mediaserver.analysis import STATUS_DETECTED, STATUS_NOTHING, STATUS_TO_VERIFY, decode, run_task
from mediaserver.config import DEFAULT_THRESHOLDS, TASK_MEDIA, Thresholds
from mediaserver.models import BACKGROUND, load_models


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(TASK_MEDIA))
    p.add_argument("--data", type=Path, required=True, help="dossier un-sous-dossier-par-classe (ex. data/fauna/test)")
    p.add_argument("--models", type=Path, default=Path(__file__).resolve().parent.parent / "serveur" / "models")
    p.add_argument("--report", type=float, help="seuil de signalement (défaut : celui du serveur)")
    p.add_argument("--confident", type=float, help="seuil de détection sûre (défaut : celui du serveur)")
    args = p.parse_args()

    models = load_models(args.models)
    if args.task not in models:
        raise SystemExit(f"aucun modèle {args.task} dans {args.models}")
    model = models[args.task]
    labels = model.meta.labels
    default = DEFAULT_THRESHOLDS[args.task]
    thresholds = Thresholds(report=args.report if args.report is not None else default.report,
                            confident=args.confident if args.confident is not None else default.confident,
                            # --confident s'applique à toutes les classes, sinon mêmes seuils que le serveur
                            by_label={} if args.confident is not None else default.by_label)
    print(f"modèle {args.task} version {model.meta.version}, seuils {thresholds}")

    kind = TASK_MEDIA[args.task]
    ext = common.IMAGE_EXT if kind == "image" else common.AUDIO_EXT
    folders = sorted(d.name for d in args.data.iterdir() if d.is_dir())
    unknown = [c for c in folders if c not in labels]
    if unknown:
        print(f"attention : classes inconnues du modèle ignorées : {unknown}")
    samples = common.list_samples(args.data, labels, ext)

    y_true, y_pred = [], []
    outcome = Counter()
    for path, y in samples:
        res = run_task(args.task, model, decode(kind, path.read_bytes()), thresholds)
        truth = labels[y]
        predicted = res.label if res.status != STATUS_NOTHING else BACKGROUND
        y_true.append(y)
        y_pred.append(labels.index(predicted) if predicted in labels else 0)
        if truth == BACKGROUND:
            outcome["fausse alerte" if res.status == STATUS_DETECTED else
                    "fausse alerte à vérifier" if res.status == STATUS_TO_VERIFY else "rien, correct"] += 1
        elif res.status == STATUS_NOTHING:
            outcome["manqué"] += 1
        elif res.label != truth:
            outcome[f"mauvaise classe ({res.status})"] += 1
        else:
            outcome["détecté, correct" if res.status == STATUS_DETECTED else "à vérifier, correct"] += 1

    rep = common.report(np.asarray(y_true), np.asarray(y_pred), labels)
    common.print_report(rep, labels)
    print("issues (comme le serveur les enverrait) :")
    total = sum(outcome.values())
    for name, n in outcome.most_common():
        print(f"  {name:<28} {n:>5}  ({100 * n / total:.1f} %)")


if __name__ == "__main__":
    main()
