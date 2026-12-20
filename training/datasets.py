"""Jeux de données PyTorch pour les images (fumée, faune) et les sons.

Les augmentations (recadrage, couleurs, bruit de fond...) sont appliquées
AVANT le prétraitement de `mediaserver.preprocess`, qui reste identique à
celui du serveur.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from mediaserver import preprocess as pp
from mediaserver.models import BACKGROUND


class ImageFolderDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], params: dict[str, Any], train: bool):
        self.samples = samples
        self.params = {**pp.IMAGE_DEFAULTS, **params}
        size = int(self.params["size"])
        # caméras fixes de nuit / jour, photos de téléphone : recadrage, symétrie, lumière
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            transforms.RandomGrayscale(p=0.1),  # images infrarouges nocturnes des pièges photo
        ]) if train else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = pp.decode_image(path.read_bytes())
        if self.augment is not None:
            img = self.augment(img)
        return torch.from_numpy(pp.image_to_array(img, self.params)), label


class AudioFolderDataset(Dataset):
    """Chaque fichier WAV donne un clip de `clip_seconds` (tiré au hasard dans le fichier en entraînement)."""

    def __init__(self, samples: list[tuple[Path, int]], classes: list[str], params: dict[str, Any],
                 train: bool, mix_background: float = 0.5, cache: bool = True):
        self.samples = samples
        self.params = {**pp.AUDIO_DEFAULTS, **params}
        self.train = train
        self.mix_background = mix_background if train else 0.0
        self.clip = int(round(float(self.params["clip_seconds"]) * int(self.params["sample_rate"])))
        self.cache: dict[Path, np.ndarray] | None = {} if cache else None
        bg = classes.index(BACKGROUND) if BACKGROUND in classes else None
        self.background_files = [p for p, y in samples if y == bg]

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: Path) -> np.ndarray:
        if self.cache is not None and path in self.cache:
            return self.cache[path]
        wav = pp.load_audio(path.read_bytes(), self.params)
        if self.cache is not None:
            self.cache[path] = wav
        return wav

    def _crop(self, wav: np.ndarray) -> np.ndarray:
        if len(wav) <= self.clip:
            if self.train:  # décalage aléatoire du son dans la fenêtre
                start = random.randint(0, self.clip - len(wav))
                return np.pad(wav, (start, self.clip - len(wav) - start))
            return pp.fit_length(wav, self.clip)
        start = random.randint(0, len(wav) - self.clip) if self.train else (len(wav) - self.clip) // 2
        return wav[start:start + self.clip]

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        wav = self._crop(self._load(path))

        if self.train and self.background_files and random.random() < self.mix_background:
            # mélange avec du bruit de forêt (vent, pluie...) à un niveau aléatoire
            noise = self._crop(self._load(random.choice(self.background_files)))
            snr_db = random.uniform(0.0, 20.0)
            sig_p, noise_p = float(np.mean(wav ** 2)) + 1e-9, float(np.mean(noise ** 2)) + 1e-9
            wav = wav + noise * np.sqrt(sig_p / (noise_p * 10 ** (snr_db / 10)))

        mel = pp.log_mel(wav.astype(np.float32), self.params)

        if self.train:  # SpecAugment : masques en fréquence et en temps
            mel = mel.copy()
            n_mels, n_frames = mel.shape[1], mel.shape[2]
            for _ in range(2):
                f = random.randint(0, n_mels // 8)
                f0 = random.randint(0, n_mels - f)
                mel[:, f0:f0 + f, :] = 0.0
                t = random.randint(0, n_frames // 10)
                t0 = random.randint(0, n_frames - t)
                mel[:, :, t0:t0 + t] = 0.0

        return torch.from_numpy(mel), label
