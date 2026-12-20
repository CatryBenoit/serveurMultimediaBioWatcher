"""Outils communs aux scripts d'entraînement : jeux de données, boucle, métriques, export.

Le prétraitement vient du paquet `mediaserver` (dossier ../serveur), installé
avec `pip install -e ../serveur` : le modèle est entraîné sur exactement les
mêmes entrées que celles qu'il recevra en production.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mediaserver.models import BACKGROUND

log = logging.getLogger("training")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".wav"}


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Jeux de données « un dossier par classe »
# --------------------------------------------------------------------------

def list_classes(split_dir: Path) -> list[str]:
    """Classes = sous-dossiers, triés ; `background` en premier pour la lisibilité."""
    if not split_dir.is_dir():
        raise SystemExit(f"dossier introuvable : {split_dir}")
    classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not classes:
        raise SystemExit(f"aucune classe (sous-dossier) dans {split_dir}")
    if BACKGROUND in classes:
        classes.remove(BACKGROUND)
        classes.insert(0, BACKGROUND)
    else:
        log.warning("pas de classe '%s' dans %s : le modèle ne saura jamais répondre « rien »",
                    BACKGROUND, split_dir)
    return classes


def list_samples(split_dir: Path, classes: list[str], extensions: set[str]) -> list[tuple[Path, int]]:
    samples = []
    for idx, name in enumerate(classes):
        folder = split_dir / name
        if not folder.is_dir():
            continue
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() in extensions and f.is_file():
                samples.append((f, idx))
    if not samples:
        raise SystemExit(f"aucun fichier {sorted(extensions)} dans {split_dir}")
    return samples


def class_counts(samples: list[tuple[Path, int]], n_classes: int) -> list[int]:
    counts = [0] * n_classes
    for _, y in samples:
        counts[y] += 1
    return counts


def class_weights(counts: list[int]) -> torch.Tensor:
    """Poids inverses de la fréquence : une classe rare (lynx) compte autant qu'une fréquente."""
    c = np.asarray(counts, dtype=np.float64)
    w = np.where(c > 0, c.sum() / (len(c) * np.maximum(c, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------

@dataclass
class EpochStats:
    loss: float
    accuracy: float


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> tuple[EpochStats, np.ndarray, np.ndarray]:
    """Une passe sur `loader` ; entraîne si un optimiseur est donné. Renvoie stats, vérités, prédictions."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    ys, preds = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu().numpy())
            preds.append(logits.argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(ys), np.concatenate(preds)
    return EpochStats(total_loss / max(n, 1), float((y_true == y_pred).mean())), y_true, y_pred


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, criterion: nn.Module,
        device: torch.device, epochs: int, lr: float, patience: int,
        on_epoch_start: Callable[[int, nn.Module], torch.optim.Optimizer | None] | None = None,
        weight_decay: float = 1e-4) -> tuple[nn.Module, dict[str, Any]]:
    """Boucle d'entraînement avec arrêt anticipé ; garde les poids du meilleur epoch (validation)."""
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    best_state, best_acc, best_epoch, waited = copy.deepcopy(model.state_dict()), -1.0, 0, 0
    history = []

    for epoch in range(1, epochs + 1):
        if on_epoch_start is not None:
            new_opt = on_epoch_start(epoch, model)
            if new_opt is not None:
                optimizer = new_opt
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - epoch + 1, 1))
        t0 = time.time()
        train, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": round(train.loss, 4), "train_acc": round(train.accuracy, 4),
                        "val_loss": round(val.loss, 4), "val_acc": round(val.accuracy, 4)})
        log.info("epoch %2d/%d  train loss %.3f acc %.3f | val loss %.3f acc %.3f  (%.0f s)",
                 epoch, epochs, train.loss, train.accuracy, val.loss, val.accuracy, time.time() - t0)
        if val.accuracy > best_acc:
            best_acc, best_epoch, waited = val.accuracy, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= patience:
                log.info("arrêt anticipé : pas de progrès depuis %d epochs", patience)
                break

    model.load_state_dict(best_state)
    log.info("meilleur epoch : %d (val acc %.3f)", best_epoch, best_acc)
    return model, {"best_epoch": best_epoch, "val_accuracy": round(best_acc, 4), "history": history}


# --------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Précision / rappel par classe + matrice de confusion (lignes = vérité, colonnes = prédiction)."""
    m = confusion_matrix(y_true, y_pred, len(classes))
    per_class = {}
    for i, name in enumerate(classes):
        tp = m[i, i]
        precision = tp / m[:, i].sum() if m[:, i].sum() else 0.0
        recall = tp / m[i, :].sum() if m[i, :].sum() else 0.0
        per_class[name] = {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
                           "support": int(m[i, :].sum())}
    return {"accuracy": round(float(np.trace(m) / max(m.sum(), 1)), 4), "per_class": per_class,
            "confusion": m.tolist()}


def print_report(rep: dict[str, Any], classes: list[str]) -> None:
    width = max(len(c) for c in classes) + 2
    print(f"\nexactitude globale : {rep['accuracy']:.3f}\n")
    print(f"{'classe':<{width}} précision  rappel  effectif")
    for name in classes:
        r = rep["per_class"][name]
        print(f"{name:<{width}} {r['precision']:>9.3f} {r['recall']:>7.3f} {r['support']:>9d}")
    print("\nmatrice de confusion (lignes = vraie classe, colonnes = prédiction)")
    print(" " * width + " ".join(f"{c[:6]:>6}" for c in classes))
    for name, row in zip(classes, rep["confusion"]):
        print(f"{name:<{width}}" + " ".join(f"{v:>6d}" for v in row))
    print()


# --------------------------------------------------------------------------
# Export vers le serveur
# --------------------------------------------------------------------------

def export_model(model: nn.Module, example: torch.Tensor, out_dir: Path, meta: dict[str, Any],
                 dynamic_time: bool = False) -> Path:
    """Exporte en ONNX + meta.json dans out_dir/<tâche>/, puis vérifie avec onnxruntime.

    L'ancien modèle est gardé en model.prev.onnx / meta.prev.json pour pouvoir revenir en arrière.
    """
    import onnxruntime as ort

    task_dir = out_dir / meta["task"]
    task_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, meta_path = task_dir / "model.onnx", task_dir / "meta.json"
    tmp_path = task_dir / "model.onnx.tmp"

    model = model.eval().cpu()
    example = example.cpu()
    dynamic = {"input": {0: "batch"}, "logits": {0: "batch"}}
    if dynamic_time:
        dynamic["input"][3] = "time"
    torch.onnx.export(model, (example,), str(tmp_path), input_names=["input"], output_names=["logits"],
                      dynamic_axes=dynamic, opset_version=18, external_data=False)

    # vérification : onnxruntime doit donner les mêmes sorties que PyTorch
    sess = ort.InferenceSession(str(tmp_path), providers=["CPUExecutionProvider"])
    batch = torch.cat([example, example + 0.1 * torch.randn_like(example)])
    with torch.no_grad():
        expected = model(batch).numpy()
    got = sess.run(None, {"input": batch.numpy()})[0]
    diff = float(np.abs(expected - got).max())
    if diff > 1e-3:
        raise RuntimeError(f"l'export ONNX ne donne pas les mêmes résultats que PyTorch (écart {diff:.2e})")
    log.info("export ONNX vérifié (écart max %.1e)", diff)

    if onnx_path.exists():
        onnx_path.replace(task_dir / "model.prev.onnx")
    if meta_path.exists():
        meta_path.replace(task_dir / "meta.prev.json")
    tmp_path.replace(onnx_path)
    leftover = task_dir / "model.onnx.tmp.data"
    if leftover.exists():
        leftover.unlink()
    meta = {**meta, "output": "logits", "trained_at": datetime.now().isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("modèle écrit dans %s", task_dir)
    return task_dir


def version_tag(arch: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M}-{arch}"

