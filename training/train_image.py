"""Entraîne un classifieur d'images (fumée ou faune) et l'exporte pour le serveur.

    python train_image.py --task fauna --data data/fauna
    python train_image.py --task smoke --data data/smoke --epochs 20

`--data` contient train/, val/ (et éventuellement test/), avec un sous-dossier
par classe ; `background` = images sans fumée / sans animal. Voir README.md.

Méthode : transfert d'apprentissage. On part d'un réseau pré-entraîné sur
ImageNet (MobileNetV3 par défaut, rapide sur CPU), on n'entraîne d'abord que
la dernière couche, puis tout le réseau avec un pas plus faible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

import common
from datasets import ImageFolderDataset
from mediaserver import preprocess as pp

ARCHS = {
    # nom: (constructeur torchvision, poids pré-entraînés ImageNet)
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


def build_model(arch: str, n_classes: int, pretrained: bool) -> tuple[nn.Module, nn.Module]:
    """Renvoie (modèle, tête de classification) avec une nouvelle tête à n_classes sorties."""
    ctor, weights = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    if arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        head = model.fc
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, n_classes)
        head = model.classifier
    return model, head


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=["smoke", "fauna"])
    p.add_argument("--data", type=Path, required=True, help="dossier contenant train/ val/ [test/]")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "serveur" / "models",
                   help="dossier des modèles du serveur (défaut ../serveur/models)")
    p.add_argument("--arch", choices=sorted(ARCHS), default="mobilenet_v3_small")
    p.add_argument("--size", type=int, default=224, help="côté de l'image en entrée du réseau")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--freeze-epochs", type=int, default=3, help="epochs où seule la dernière couche apprend")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=5, help="arrêt anticipé")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true",
                   help="partir de zéro (hors-ligne ou test ; résultats bien moins bons)")
    p.add_argument("--dry-run", action="store_true", help="entraîne et évalue sans écrire le modèle")
    return p.parse_args()


def main() -> None:
    common.setup_logging()
    args = parse_args()
    common.set_seed(args.seed)
    device = common.pick_device(args.device)

    classes = common.list_classes(args.data / "train")
    train_samples = common.list_samples(args.data / "train", classes, common.IMAGE_EXT)
    val_samples = common.list_samples(args.data / "val", classes, common.IMAGE_EXT)
    counts = common.class_counts(train_samples, len(classes))
    common.log.info("tâche %s : %d classes %s", args.task, len(classes), dict(zip(classes, counts)))
    common.log.info("%d images d'entraînement, %d de validation, sur %s", len(train_samples),
                    len(val_samples), device)

    params = {**pp.IMAGE_DEFAULTS, "size": args.size}
    train_loader = DataLoader(ImageFolderDataset(train_samples, params, train=True),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(ImageFolderDataset(val_samples, params, train=False),
                            batch_size=args.batch_size, num_workers=args.workers)

    model, head = build_model(args.arch, len(classes), pretrained=not args.no_pretrained)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=common.class_weights(counts).to(device), label_smoothing=0.05)

    freeze = args.freeze_epochs if not args.no_pretrained else 0

    def on_epoch_start(epoch: int, m: nn.Module):
        if epoch == 1 and freeze > 0:
            for p in m.parameters():
                p.requires_grad = False
            for p in head.parameters():
                p.requires_grad = True
            common.log.info("epochs 1-%d : seule la dernière couche apprend", freeze)
            return torch.optim.AdamW(head.parameters(), lr=args.lr)
        if epoch == freeze + 1 and freeze > 0:
            for p in m.parameters():
                p.requires_grad = True
            common.log.info("epoch %d : tout le réseau apprend (pas / 10)", epoch)
            return torch.optim.AdamW(m.parameters(), lr=args.lr / 10, weight_decay=1e-4)
        return None

    model, history = common.fit(model, train_loader, val_loader, criterion, device, args.epochs, args.lr,
                                args.patience, on_epoch_start=on_epoch_start)

    metrics: dict = {"val_accuracy": history["val_accuracy"], "best_epoch": history["best_epoch"]}
    test_dir = args.data / "test"
    if test_dir.is_dir():
        test_samples = common.list_samples(test_dir, classes, common.IMAGE_EXT)
        test_loader = DataLoader(ImageFolderDataset(test_samples, params, train=False),
                                 batch_size=args.batch_size, num_workers=args.workers)
        _, y_true, y_pred = common.run_epoch(model, test_loader, criterion, device)
        rep = common.report(y_true, y_pred, classes)
        common.print_report(rep, classes)
        metrics["test"] = rep

    if args.dry_run:
        common.log.info("--dry-run : modèle non exporté")
        return

    example = torch.zeros(1, 3, args.size, args.size)
    common.export_model(model, example, args.out, {
        "task": args.task,
        "kind": "image",
        "labels": classes,
        "preprocess": params,
        "version": common.version_tag(args.arch),
        "arch": args.arch,
        "pretrained": not args.no_pretrained,
        "train_counts": dict(zip(classes, counts)),
        "metrics": metrics,
        "history": history["history"],
    })


if __name__ == "__main__":
    main()
