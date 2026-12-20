"""Entraîne le classifieur de sons (coup de feu, tronçonneuse, moteur, oiseaux...).

    python train_audio.py --data data/sound
    python train_audio.py --data data/sound --clip-seconds 3 --epochs 40

`--data` contient train/, val/ (et éventuellement test/), un sous-dossier par
classe, fichiers WAV. `background` = bruit de forêt sans événement (vent,
pluie, insectes) : il sert aussi à « salir » les autres sons pendant
l'entraînement pour que le modèle tienne en conditions réelles.

Le son est transformé en spectrogramme log-mel (image temps × fréquence)
par `mediaserver.preprocess.log_mel`, puis classé par un petit réseau
convolutif, assez léger pour tourner sur le CPU du serveur.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import common
from datasets import AudioFolderDataset
from mediaserver import preprocess as pp


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SoundCNN(nn.Module):
    """Entrée (N, 1, n_mels, frames) -> logits (N, classes). Accepte des durées variables."""

    def __init__(self, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, width), conv_block(width, width * 2),
            conv_block(width * 2, width * 4), conv_block(width * 4, width * 4),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 4, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        # moyenne sur les fréquences puis max sur le temps : un son bref reste visible
        x = x.mean(dim=2).amax(dim=2)
        return self.head(x)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="dossier contenant train/ val/ [test/]")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "serveur" / "models",
                   help="dossier des modèles du serveur (défaut ../serveur/models)")
    p.add_argument("--clip-seconds", type=float, default=pp.AUDIO_DEFAULTS["clip_seconds"])
    p.add_argument("--sample-rate", type=int, default=pp.AUDIO_DEFAULTS["sample_rate"])
    p.add_argument("--n-mels", type=int, default=pp.AUDIO_DEFAULTS["n_mels"])
    p.add_argument("--width", type=int, default=32, help="nombre de filtres du premier bloc")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--mix-background", type=float, default=0.5,
                   help="probabilité de mélanger un son d'entraînement avec du bruit de fond")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="entraîne et évalue sans écrire le modèle")
    return p.parse_args()


def main() -> None:
    common.setup_logging()
    args = parse_args()
    common.set_seed(args.seed)
    device = common.pick_device(args.device)

    classes = common.list_classes(args.data / "train")
    train_samples = common.list_samples(args.data / "train", classes, common.AUDIO_EXT)
    val_samples = common.list_samples(args.data / "val", classes, common.AUDIO_EXT)
    counts = common.class_counts(train_samples, len(classes))
    common.log.info("sons : %d classes %s", len(classes), dict(zip(classes, counts)))
    common.log.info("%d extraits d'entraînement, %d de validation, sur %s", len(train_samples),
                    len(val_samples), device)

    params = {
        **pp.AUDIO_DEFAULTS,
        "sample_rate": args.sample_rate,
        "clip_seconds": args.clip_seconds,
        "hop_seconds": args.clip_seconds / 2,
        "n_mels": args.n_mels,
        "fmax": min(pp.AUDIO_DEFAULTS["fmax"], args.sample_rate / 2),
    }
    train_loader = DataLoader(
        AudioFolderDataset(train_samples, classes, params, train=True, mix_background=args.mix_background),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(AudioFolderDataset(val_samples, classes, params, train=False),
                            batch_size=args.batch_size, num_workers=args.workers)

    model = SoundCNN(len(classes), width=args.width).to(device)
    criterion = nn.CrossEntropyLoss(weight=common.class_weights(counts).to(device), label_smoothing=0.05)
    model, history = common.fit(model, train_loader, val_loader, criterion, device, args.epochs, args.lr,
                                args.patience)

    metrics: dict = {"val_accuracy": history["val_accuracy"], "best_epoch": history["best_epoch"]}
    test_dir = args.data / "test"
    if test_dir.is_dir():
        test_samples = common.list_samples(test_dir, classes, common.AUDIO_EXT)
        test_loader = DataLoader(AudioFolderDataset(test_samples, classes, params, train=False),
                                 batch_size=args.batch_size, num_workers=args.workers)
        _, y_true, y_pred = common.run_epoch(model, test_loader, criterion, device)
        rep = common.report(y_true, y_pred, classes)
        common.print_report(rep, classes)
        metrics["test"] = rep

    if args.dry_run:
        common.log.info("--dry-run : modèle non exporté")
        return

    # le serveur découpe toujours les extraits en fenêtres de clip_seconds : taille d'entrée fixe
    silence = np.zeros(int(round(params["clip_seconds"] * params["sample_rate"])), dtype=np.float32)
    example = torch.from_numpy(pp.log_mel(silence, params))[None]
    common.export_model(model, example, args.out, {
        "task": "sound",
        "kind": "audio",
        "labels": classes,
        "preprocess": params,
        "version": common.version_tag(f"soundcnn{args.width}"),
        "arch": f"SoundCNN(width={args.width})",
        "train_counts": dict(zip(classes, counts)),
        "metrics": metrics,
        "history": history["history"],
    })


if __name__ == "__main__":
    main()
