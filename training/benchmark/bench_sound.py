"""Banc d'essai des modèles de sons, sur nos données (data/raw/sound).

    python benchmark/bench_sound.py                          # tous les candidats
    python benchmark/bench_sound.py --only soundcnn ast clap_probe
    python benchmark/bench_sound.py --folds 5 --epochs 25

Protocole, identique pour tous les candidats :
- validation croisée en K plis groupés et stratifiés : les extraits d'un
  même enregistrement source (ESC-50) ou d'une même rafale de tirs (Katsis)
  sont toujours du même côté. Sans ça, les scores seraient trop beaux ;
- tous les sons sont d'abord ramenés à 8 kHz (comme en production), puis
  rééchantillonnés à la fréquence attendue par chaque modèle : aucun modèle
  ne peut tricher sur la qualité d'enregistrement ;
- métriques : F1 macro (classes rares comptées autant que les fréquentes),
  exactitude équilibrée, rappel des coups de feu, taux de fausses alertes
  (fond sonore pris pour un événement), latence CPU pour un extrait de 5 s,
  taille du modèle.

Familles de candidats :
- entraînés de bout en bout sur nos données (soundcnn, mobilenet_mel) ;
- « sonde linéaire » : un grand modèle pré-entraîné sur AudioSet produit
  un vecteur (embedding) par extrait, puis une régression logistique apprend
  nos classes (ast_probe, clap_probe, panns_probe) ;
- zéro-shot : CLAP compare le son à des descriptions textuelles, sans aucun
  entraînement (clap_zeroshot).

Résultats : benchmark/results/sound-<date>.json et benchmark/RESULTATS_SONS.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(TRAINING))

from mediaserver import preprocess as pp  # noqa: E402
from mediaserver.models import BACKGROUND  # noqa: E402

BAND_RATE = 8000  # fréquence de production : tout passe d'abord par là
CLIP_SECONDS = 5.0


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    files: list[Path]
    labels: np.ndarray
    groups: np.ndarray
    classes: list[str]
    cache: dict[Path, np.ndarray] = field(default_factory=dict)

    def wave(self, i: int, rate: int) -> np.ndarray:
        """Extrait i à `rate` Hz, après passage obligatoire par 8 kHz."""
        key = (self.files[i], rate)
        if key not in self.cache:
            samples, sr = pp.decode_wav(self.files[i].read_bytes())
            band = pp.resample(samples, sr, BAND_RATE)
            self.cache[key] = pp.resample(band, BAND_RATE, rate) if rate != BAND_RATE else band
        return self.cache[key]


def load_dataset(root: Path) -> Dataset:
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if BACKGROUND in classes:
        classes.remove(BACKGROUND)
        classes.insert(0, BACKGROUND)
    files, labels, groups = [], [], []
    for ci, name in enumerate(classes):
        for f in sorted((root / name).rglob("*.wav")):
            files.append(f)
            labels.append(ci)
            rel = f.relative_to(root / name)
            groups.append(f"{name}/{rel.parts[0]}" if len(rel.parts) > 1 else f"{name}/{f.stem}")
    return Dataset(files, np.asarray(labels), np.asarray(groups), classes)


def make_folds(ds: Dataset, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(ds.labels)), ds.labels, ds.groups))


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    bg = classes.index(BACKGROUND) if BACKGROUND in classes else None
    out = {
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if bg is not None:
        is_bg = y_true == bg
        out["false_alarm_rate"] = float((y_pred[is_bg] != bg).mean()) if is_bg.any() else 0.0
        events = ~is_bg
        out["missed_event_rate"] = float((y_pred[events] == bg).mean()) if events.any() else 0.0
    return out


# ---------------------------------------------------------------------------
# Candidats « sonde linéaire » : embedding figé + régression logistique
# ---------------------------------------------------------------------------

class Embedder:
    name = ""
    rate = 16000
    description = ""

    def load(self) -> None: ...

    def embed(self, waves: list[np.ndarray]) -> np.ndarray: ...

    def n_params(self) -> int: ...


class ASTEmbedder(Embedder):
    name = "ast_probe"
    rate = 16000
    checkpoint = "MIT/ast-finetuned-audioset-10-10-0.4593"
    description = "Audio Spectrogram Transformer (MIT), pré-entraîné AudioSet, embedding 768 + régression logistique"

    def load(self):
        import torch
        from transformers import ASTFeatureExtractor, ASTModel
        self.torch = torch
        self.fe = ASTFeatureExtractor.from_pretrained(self.checkpoint)
        self.model = ASTModel.from_pretrained(self.checkpoint).eval()

    def embed(self, waves):
        inputs = self.fe(waves, sampling_rate=self.rate, return_tensors="pt")
        with self.torch.no_grad():
            return self.model(**inputs).pooler_output.numpy()

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())


class CLAPEmbedder(Embedder):
    name = "clap_probe"
    rate = 48000
    checkpoint = "laion/clap-htsat-unfused"
    description = "CLAP (LAION, encodeur audio HTSAT), embedding 512 + régression logistique"

    def load(self):
        import torch
        from transformers import ClapModel, ClapProcessor
        self.torch = torch
        self.processor = ClapProcessor.from_pretrained(self.checkpoint)
        self.model = ClapModel.from_pretrained(self.checkpoint).eval()

    def embed(self, waves):
        inputs = self.processor(audio=waves, sampling_rate=self.rate, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.get_audio_features(**inputs)
        out = out if isinstance(out, self.torch.Tensor) else out.pooler_output
        return self.torch.nn.functional.normalize(out, dim=-1).numpy()

    def embed_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            out = self.model.get_text_features(**inputs)
        out = out if isinstance(out, self.torch.Tensor) else out.pooler_output
        return self.torch.nn.functional.normalize(out, dim=-1).numpy()

    def n_params(self):
        # seul l'encodeur audio sert en production
        return sum(p.numel() for n, p in self.model.named_parameters() if n.startswith(("audio_model", "audio_projection")))


class PANNsEmbedder(Embedder):
    name = "panns_probe"
    rate = 32000
    description = "PANNs CNN14 (Kong et al.), pré-entraîné AudioSet, embedding 2048 + régression logistique"

    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint

    def load(self):
        import importlib.util
        import types

        import torch
        # on n'importe pas le paquet panns_inference lui-même : son __init__ lance un `wget`
        # (liste des labels AudioSet) ; seule la définition du réseau nous intéresse
        spec = importlib.util.find_spec("panns_inference")
        pkg = types.ModuleType("panns_inference")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules.setdefault("panns_inference", pkg)
        from panns_inference.models import Cnn14
        self.torch = torch
        self.model = Cnn14(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                           classes_num=527)
        state = safe_legacy_load(self.checkpoint)
        self.model.load_state_dict(state["model"])
        self.model.eval()

    def embed(self, waves):
        length = max(len(w) for w in waves)
        batch = np.stack([np.pad(w, (0, length - len(w))) for w in waves]).astype(np.float32)
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(batch))["embedding"].numpy()

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())


class _RestrictedUnpickler:
    """Module « pickle » minimal pour torch.load : n'autorise que tenseurs, stockages et dictionnaires.

    Le checkpoint PANNs officiel (Zenodo) est dans l'ancien format de PyTorch, que
    `weights_only=True` refuse. Plutôt que de désactiver la protection (un pickle peut
    exécuter du code), on n'accepte que les classes nécessaires à des poids.
    """

    import pickle as _pickle

    ALLOWED = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch", "FloatStorage"), ("torch", "DoubleStorage"), ("torch", "HalfStorage"),
        ("torch", "LongStorage"), ("torch", "IntStorage"), ("torch", "ShortStorage"),
        ("torch", "CharStorage"), ("torch", "ByteStorage"), ("torch", "BoolStorage"),
    }

    class Unpickler(_pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in _RestrictedUnpickler.ALLOWED:
                raise _RestrictedUnpickler._pickle.UnpicklingError(f"classe refusée : {module}.{name}")
            return super().find_class(module, name)

    @staticmethod
    def load(f, **kwargs):
        return _RestrictedUnpickler.Unpickler(f, **kwargs).load()


def safe_legacy_load(path: Path) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_RestrictedUnpickler)


# ---------------------------------------------------------------------------
# Contrôle de biais : l'ambiance seule d'un enregistrement de tir
# ---------------------------------------------------------------------------

def ambience_segments(ds: Dataset, min_seconds: float = 1.0, guard: float = 0.4) -> dict[int, np.ndarray]:
    """Pour chaque coup de feu Katsis, la plus longue portion SANS la détonation (8 kHz).

    Tous nos tirs viennent du même enregistreur, dans la même forêt. Un modèle peut donc
    apprendre « ambiance du Belize = tir » au lieu de reconnaître la détonation.
    Ces morceaux ne contiennent que l'ambiance : un modèle sain doit répondre « background ».
    """
    if "coup_de_feu" not in ds.classes:
        return {}
    gun = ds.classes.index("coup_de_feu")
    frame = int(0.05 * BAND_RATE)
    out = {}
    for i in np.where(ds.labels == gun)[0]:
        if not ds.files[i].name.startswith("katsis_"):
            continue
        w = ds.wave(i, BAND_RATE)
        n = len(w) // frame
        energy = (w[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
        peak = int(energy.argmax()) * frame
        cut = int(guard * BAND_RATE)
        left, right = w[: max(0, peak - cut)], w[peak + frame + cut:]
        seg = left if len(left) >= len(right) else right
        if len(seg) >= min_seconds * BAND_RATE:
            out[int(i)] = seg.astype(np.float32)
    return out


def compute_embeddings(emb: Embedder, ds: Dataset, cache_dir: Path, batch: int = 8) -> tuple[np.ndarray, float]:
    """Embeddings de tout le jeu (mis en cache sur disque). Renvoie aussi la latence d'un extrait de 5 s."""
    cache = cache_dir / f"{emb.name}.npz"
    emb.load()
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if list(data["files"]) == [str(f) for f in ds.files]:
            print(f"  embeddings {emb.name} relus depuis {cache}")
            return data["X"], latency(lambda w: emb.embed([w]), emb.rate)
    X = []
    t0 = time.time()
    for start in range(0, len(ds.files), batch):
        waves = [ds.wave(i, emb.rate) for i in range(start, min(start + batch, len(ds.files)))]
        X.append(emb.embed(waves))
        print(f"\r  {emb.name} : {min(start + batch, len(ds.files))}/{len(ds.files)} "
              f"({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    X = np.concatenate(X).astype(np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, files=np.asarray([str(f) for f in ds.files]))
    return X, latency(lambda w: emb.embed([w]), emb.rate)


def latency(fn: Callable[[np.ndarray], object], rate: int, repeat: int = 7) -> float:
    """Temps médian (ms) pour analyser un extrait de 5 s sur CPU."""
    wave = (0.1 * np.random.default_rng(0).standard_normal(int(CLIP_SECONDS * rate))).astype(np.float32)
    fn(wave)  # échauffement
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(wave)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def linear_probe(X: np.ndarray, ds: Dataset, folds, amb_X: np.ndarray | None,
                 amb_index: dict[int, int]) -> tuple[list, list[int]]:
    """Renvoie les prédictions par pli et celles sur les morceaux d'ambiance (modèle du pli où le tir était en test)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    preds, amb_pred = [], []
    for train, test in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))
        clf.fit(X[train], ds.labels[train])
        preds.append((ds.labels[test], clf.predict(X[test])))
        idx = [i for i in test if int(i) in amb_index]
        if idx and amb_X is not None:
            amb_pred += clf.predict(amb_X[[amb_index[int(i)] for i in idx]]).tolist()
    return preds, amb_pred


CLAP_PROMPTS = {
    "background": ["the sound of a quiet forest", "wind blowing through trees", "rain falling in a forest",
                   "insects and birds in nature", "ambient nature sounds"],
    "coup_de_feu": ["a gunshot", "the sound of a gun firing", "a rifle shot in the distance"],
    "moteur": ["a car engine running", "the sound of a vehicle engine", "a motorbike engine"],
    "tronconneuse": ["a chainsaw cutting wood", "the sound of a chainsaw", "a power saw running"],
    "chouette_hulotte": ["a tawny owl hooting", "an owl calling at night"],
}


def clap_zeroshot(emb: CLAPEmbedder, X: np.ndarray, ds: Dataset, folds, amb_X: np.ndarray | None):
    missing = [c for c in ds.classes if c not in CLAP_PROMPTS]
    if missing:
        raise SystemExit(f"pas de description textuelle pour {missing} (CLAP_PROMPTS)")
    text = np.stack([emb.embed_text(CLAP_PROMPTS[c]).mean(axis=0) for c in ds.classes])
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    pred_all = (X @ text.T).argmax(axis=1)
    amb_pred = (amb_X @ text.T).argmax(axis=1).tolist() if amb_X is not None and len(amb_X) else []
    return [(ds.labels[test], pred_all[test]) for _, test in folds], amb_pred


# ---------------------------------------------------------------------------
# Candidats entraînés de bout en bout sur log-mel 8 kHz
# ---------------------------------------------------------------------------

AUDIO_PARAMS = {**pp.AUDIO_DEFAULTS, "sample_rate": BAND_RATE, "clip_seconds": CLIP_SECONDS,
                "hop_seconds": CLIP_SECONDS / 2, "fmax": BAND_RATE / 2}


def build_soundcnn(n_classes: int):
    from train_audio import SoundCNN
    return SoundCNN(n_classes)


def build_mobilenet_mel(n_classes: int):
    """MobileNetV3-small pré-entraîné ImageNet, appliqué au spectrogramme (1 canal répété 3 fois)."""
    import torch
    from torch import nn
    from torchvision import models

    class MelMobileNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            self.net.classifier[-1] = nn.Linear(self.net.classifier[-1].in_features, n_classes)

        def forward(self, x):
            return self.net(x.repeat(1, 3, 1, 1))

    return MelMobileNet()


END_TO_END = {
    "soundcnn": (build_soundcnn, "SoundCNN (le nôtre) : petit CNN entraîné de zéro sur log-mel 8 kHz", 1e-3),
    "mobilenet_mel": (build_mobilenet_mel, "MobileNetV3-small pré-entraîné ImageNet, ré-entraîné sur log-mel 8 kHz", 5e-4),
}


def train_end_to_end(name: str, ds: Dataset, folds, epochs: int, seed: int,
                     amb: dict[int, np.ndarray]) -> tuple[list, list[int], float, int]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    import common
    from datasets import AudioFolderDataset
    from sklearn.model_selection import StratifiedGroupKFold

    builder, _, lr = END_TO_END[name]
    samples = list(zip(ds.files, ds.labels.tolist()))
    preds, amb_pred = [], []
    for k, (train, test) in enumerate(folds, 1):
        common.set_seed(seed + k)
        # validation interne (groupée elle aussi) pour l'arrêt anticipé : le pli de test n'est jamais vu
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        tr_i, va_i = next(inner.split(np.zeros(len(train)), ds.labels[train], ds.groups[train]))
        tr, va = train[tr_i], train[va_i]

        def loader(idx, train_mode):
            d = AudioFolderDataset([samples[i] for i in idx], ds.classes, AUDIO_PARAMS, train=train_mode)
            d.cache = ds.cache_8k  # partagé entre plis
            return DataLoader(d, batch_size=32, shuffle=train_mode, num_workers=0)

        counts = common.class_counts([samples[i] for i in tr], len(ds.classes))
        model = builder(len(ds.classes))
        criterion = nn.CrossEntropyLoss(weight=common.class_weights(counts), label_smoothing=0.05)
        print(f"  {name} pli {k}/{len(folds)} : {len(tr)} entraînement, {len(va)} validation, {len(test)} test")
        model, _ = common.fit(model, loader(tr, True), loader(va, False), criterion, torch.device("cpu"),
                              epochs, lr, patience=max(5, epochs // 3))
        _, y_true, y_pred = common.run_epoch(model, loader(test, False), criterion, torch.device("cpu"))
        preds.append((y_true, y_pred))
        segs = [amb[int(i)] for i in test if int(i) in amb]
        if segs:
            model.eval()
            batch = np.stack([pp.log_mel(pp.split_windows(seg, AUDIO_PARAMS)[0], AUDIO_PARAMS) for seg in segs])
            with torch.no_grad():
                amb_pred += model(torch.from_numpy(batch)).argmax(1).tolist()

    model.eval()

    def infer(wave):
        with torch.no_grad():
            model(torch.from_numpy(pp.log_mel(wave, AUDIO_PARAMS))[None])

    lat = latency(infer, BAND_RATE)
    return preds, amb_pred, lat, sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------

def summarize(name: str, description: str, preds, classes, lat_ms: float, n_params: int,
              amb_pred: list[int] | None = None) -> dict:
    per_fold = [metrics(t, p, classes) for t, p in preds]
    extra = {}
    if amb_pred:
        gun = classes.index("coup_de_feu")
        extra["bias_ambience"] = {"n": len(amb_pred),
                                  "gunshot_rate": float(np.mean(np.asarray(amb_pred) == gun)),
                                  "background_rate": float(np.mean(np.asarray(amb_pred) == classes.index(BACKGROUND)))}
    y_true = np.concatenate([t for t, _ in preds])
    y_pred = np.concatenate([p for _, p in preds])
    pooled = metrics(y_true, y_pred, classes)

    def mean_std(key):
        vals = [m[key] for m in per_fold]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {
        "name": name,
        "description": description,
        "f1_macro": mean_std("f1_macro"),
        "balanced_accuracy": mean_std("balanced_accuracy"),
        "false_alarm_rate": mean_std("false_alarm_rate"),
        "missed_event_rate": mean_std("missed_event_rate"),
        "pooled": pooled,
        "latency_ms_5s": round(lat_ms, 1),
        "params_millions": round(n_params / 1e6, 2),
        **extra,
    }


def bias(r: dict) -> str:
    b = r.get("bias_ambience")
    return "" if not b else f"{100 * b['gunshot_rate']:.1f} % ({b['n']} morceaux)"


def write_markdown(results: list[dict], ds: Dataset, args, path: Path) -> None:
    counts = {c: int((ds.labels == i).sum()) for i, c in enumerate(ds.classes)}
    groups = {c: len({g for g, y in zip(ds.groups, ds.labels) if y == i}) for i, c in enumerate(ds.classes)}
    lines = [
        "# Banc d'essai des modèles de sons",
        "",
        f"Généré le {datetime.now():%Y-%m-%d %H:%M} par `benchmark/bench_sound.py` "
        f"({args.folds} plis groupés, graine {args.seed}, {args.epochs} epochs max pour les modèles entraînés).",
        "",
        "Données : " + ", ".join(f"{c} {counts[c]} extraits / {groups[c]} groupes" for c in ds.classes) + ".",
        "",
        "| modèle | F1 macro | exactitude équilibrée | fausses alertes | événements manqués | rappel tir "
        "| **biais** : ambiance seule prise pour un tir | latence 5 s (CPU) | paramètres |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: -r["f1_macro"]["mean"]):
        gun = r["pooled"]["per_class"].get("coup_de_feu", {}).get("recall")
        lines.append(
            f"| **{r['name']}** | {r['f1_macro']['mean']:.3f} ± {r['f1_macro']['std']:.3f} "
            f"| {r['balanced_accuracy']['mean']:.3f} ± {r['balanced_accuracy']['std']:.3f} "
            f"| {100 * r['false_alarm_rate']['mean']:.1f} % | {100 * r['missed_event_rate']['mean']:.1f} % "
            f"| {'' if gun is None else f'{100 * gun:.1f} %'} "
            f"| {bias(r)} | {r['latency_ms_5s']:.0f} ms | {r['params_millions']} M |")
    lines += ["", "Moyenne ± écart-type sur les plis. Fausses alertes = fond sonore classé comme événement ; "
              "événements manqués = tir / moteur / tronçonneuse classé comme fond sonore.", "",
              "**Biais** : dans chaque enregistrement de tir de test, on découpe un morceau d'ambiance seule, "
              "loin de la détonation. Il ne contient aucun tir : un modèle qui répond quand même « coup de feu » "
              "a appris à reconnaître la forêt du Belize (tous nos tirs y ont été enregistrés) et non la détonation. "
              "Plus c'est bas, mieux c'est.", ""]
    for r in sorted(results, key=lambda r: -r["f1_macro"]["mean"]):
        lines += [f"## {r['name']}", "", r["description"], "", "| classe | précision | rappel | F1 |", "|---|---|---|---|"]
        for c, m in r["pooled"]["per_class"].items():
            lines.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
        lines += ["", "Matrice de confusion (tous plis, lignes = vérité) :", "", "```",
                  " " * 14 + " ".join(f"{c[:8]:>8}" for c in ds.classes)]
        for c, row in zip(ds.classes, r["pooled"]["confusion"]):
            lines.append(f"{c[:13]:<14}" + " ".join(f"{v:>8d}" for v in row))
        lines += ["```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    all_names = ["soundcnn", "mobilenet_mel", "ast_probe", "clap_probe", "clap_zeroshot", "panns_probe"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=TRAINING / "data" / "raw" / "sound")
    p.add_argument("--only", nargs="+", choices=all_names)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--panns-checkpoint", type=Path, default=TRAINING / "data" / "pretrained" / "Cnn14_mAP=0.431.pth")
    p.add_argument("--cache", type=Path, default=TRAINING / "data" / "cache" / "embeddings")
    args = p.parse_args()

    import common
    common.setup_logging()

    ds = load_dataset(args.data)
    ds.cache_8k = {}
    folds = make_folds(ds, args.folds, args.seed)
    print(f"{len(ds.files)} extraits, classes {ds.classes}, {args.folds} plis groupés")
    for k, (tr, te) in enumerate(folds, 1):
        print(f"  pli {k} : test = " + ", ".join(f"{c} {int((ds.labels[te] == i).sum())}" for i, c in enumerate(ds.classes)))

    names = args.only or all_names
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / f"sound-{datetime.now():%Y%m%d-%H%M}.json"
    results: list[dict] = []

    def save():
        out_json.write_text(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "classes": ds.classes,
                                        "n_files": len(ds.files), "folds": args.folds, "seed": args.seed,
                                        "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        write_markdown(results, ds, args, HERE / "RESULTATS_SONS.md")

    amb = ambience_segments(ds)
    amb_ids = sorted(amb)
    print(f"contrôle de biais : {len(amb)} morceaux d'ambiance seule extraits des enregistrements de tir")
    embedders: dict[str, Embedder] = {}
    amb_embeddings: dict[str, np.ndarray] = {}
    for name in names:
        print(f"\n=== {name}")
        t0 = time.time()
        if name in END_TO_END:
            preds, amb_pred, lat, n = train_end_to_end(name, ds, folds, args.epochs, args.seed, amb)
            res = summarize(name, END_TO_END[name][1], preds, ds.classes, lat, n, amb_pred)
        else:
            key = "clap_probe" if name.startswith("clap") else name
            if key not in embedders:
                embedders[key] = {"ast_probe": ASTEmbedder, "clap_probe": CLAPEmbedder,
                                  "panns_probe": lambda: PANNsEmbedder(args.panns_checkpoint)}[key]()
            emb = embedders[key]
            X, lat = compute_embeddings(emb, ds, args.cache)
            if key not in amb_embeddings:
                segs = [pp.resample(amb[i], BAND_RATE, emb.rate) for i in amb_ids]
                amb_embeddings[key] = (np.concatenate([emb.embed(segs[j:j + 8]) for j in range(0, len(segs), 8)])
                                       if segs else np.zeros((0, X.shape[1]), np.float32))
            amb_X = amb_embeddings[key]
            if name == "clap_zeroshot":
                preds, amb_pred = clap_zeroshot(emb, X, ds, folds, amb_X)
                desc = "CLAP zéro-shot : comparaison avec des descriptions textuelles, aucun entraînement"
            else:
                preds, amb_pred = linear_probe(X, ds, folds, amb_X, {i: r for r, i in enumerate(amb_ids)})
                desc = emb.description
            res = summarize(name, desc, preds, ds.classes, lat, emb.n_params(), amb_pred)
        res["wall_time_s"] = round(time.time() - t0, 1)
        results.append(res)
        print(f"  -> F1 macro {res['f1_macro']['mean']:.3f} ± {res['f1_macro']['std']:.3f}, "
              f"fausses alertes {100 * res['false_alarm_rate']['mean']:.1f} %, biais {bias(res) or '-'}, "
              f"latence {res['latency_ms_5s']:.0f} ms")
        save()

    print(f"\nrésultats : {out_json}\ntableau   : {HERE / 'RESULTATS_SONS.md'}")


if __name__ == "__main__":
    main()
