"""Génère un minuscule faux jeu de données, uniquement pour vérifier que la chaîne fonctionne.

    python make_fake_dataset.py /tmp/fake
    python train_image.py --task fauna --data /tmp/fake/fauna --epochs 2 --no-pretrained --out /tmp/fake/models
    python train_audio.py --data /tmp/fake/sound --epochs 2 --out /tmp/fake/models

Les « animaux » sont des carrés de couleur et les « sons » des sinusoïdes :
les modèles obtenus n'ont aucune valeur, ne pas les copier dans serveur/models.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_CLASSES = {
    "fauna": {"background": None, "chevreuil": (160, 90, 40), "sanglier": (40, 40, 40)},
    "smoke": {"background": None, "smoke": (200, 200, 200)},
}
SOUND_CLASSES = {"background": None, "coup_de_feu": 1200.0, "tronconneuse": 300.0}
PER_SPLIT = {"train": 12, "val": 4, "test": 4}


def fake_image(rng: np.random.Generator, color) -> Image.Image:
    arr = (rng.random((96, 128, 3)) * 80 + 60).astype(np.uint8)  # « végétation »
    if color is not None:
        y, x = rng.integers(0, 48), rng.integers(0, 64)
        arr[y:y + 48, x:x + 64] = color
    return Image.fromarray(arr)


def fake_wav(path: Path, rng: np.random.Generator, freq, sr: int = 16000, seconds: float = 2.0) -> None:
    t = np.arange(int(sr * seconds)) / sr
    sig = 0.05 * rng.standard_normal(len(t))
    if freq is not None:
        sig += 0.5 * np.sin(2 * np.pi * freq * t)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "fake_data")
    rng = np.random.default_rng(0)
    for task, classes in IMAGE_CLASSES.items():
        for split, n in PER_SPLIT.items():
            for name, color in classes.items():
                d = root / task / split / name
                d.mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    fake_image(rng, color).save(d / f"{i}.jpg")
    for split, n in PER_SPLIT.items():
        for name, freq in SOUND_CLASSES.items():
            d = root / "sound" / split / name
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                fake_wav(d / f"{i}.wav", rng, freq)
    print(f"faux jeu de données écrit dans {root}")


if __name__ == "__main__":
    main()
