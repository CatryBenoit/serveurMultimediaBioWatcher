"""Prétraitement des images et des sons, en numpy uniquement.

Ce module est utilisé à la fois par le serveur (inférence) et par la partie
training (entraînement). Le modèle voit donc exactement les mêmes entrées
pendant l'entraînement et en production : c'est la principale source d'erreur
quand les deux côtés sont codés séparément.

Les paramètres (taille d'image, fréquence d'échantillonnage, nombre de bandes
mel...) sont enregistrés par le training dans `meta.json` à côté du modèle ;
les valeurs ci-dessous ne sont que les valeurs par défaut.
"""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

IMAGE_DEFAULTS: dict[str, Any] = {
    "size": 224,
    # moyennes / écarts-types ImageNet (les modèles partent d'un réseau pré-entraîné ImageNet)
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    # filtre de redimensionnement ("bicubic" pour DeepFaune, comme son Resize torchvision)
    "resample": "bilinear",
}

_RESAMPLE = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}

# formats acceptés (détectés par Pillow, pas par l'extension envoyée par le client)
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


class MediaError(ValueError):
    """Le média reçu est illisible ou dans un format non pris en charge."""


def decode_image(data: bytes) -> Image.Image:
    """Décode des octets en image RGB, en respectant l'orientation EXIF des photos de téléphone."""
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in IMAGE_FORMATS:
            raise MediaError(f"format d'image non pris en charge: {image.format}")
        image.load()
    except MediaError:
        raise
    except Image.UnidentifiedImageError as error:
        raise MediaError("image illisible: format non reconnu") from error
    except Exception as error:  # Pillow lève des exceptions de types variés
        raise MediaError(f"image illisible: {error}") from error
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def image_to_array(image: Image.Image, params: dict[str, Any] | None = None) -> np.ndarray:
    """Image RGB -> tableau float32 (3, H, W) normalisé, prêt pour le modèle."""
    settings = {**IMAGE_DEFAULTS, **(params or {})}
    size = int(settings["size"])
    if settings["resample"] not in _RESAMPLE:
        raise ValueError(f"filtre de redimensionnement inconnu : {settings['resample']}")
    image = image.convert("RGB").resize((size, size), _RESAMPLE[settings["resample"]])
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(settings["mean"], dtype=np.float32)) / np.asarray(settings["std"], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


# --------------------------------------------------------------------------
# Sons
# --------------------------------------------------------------------------

AUDIO_DEFAULTS: dict[str, Any] = {
    "sample_rate": 16000,
    "clip_seconds": 5.0,
    # recouvrement des fenêtres quand l'extrait est plus long qu'un clip
    "hop_seconds": 2.5,
    "n_fft": 1024,
    "hop_length": 320,  # 20 ms à 16 kHz
    "n_mels": 64,
    "fmin": 50.0,
    "fmax": 8000.0,
}

# un extrait trop long est refusé (au-delà, envoyer plusieurs extraits)
MAX_AUDIO_SECONDS = 120.0


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Décode un fichier WAV PCM (8/16/24/32 bits) en signal mono float32 dans [-1, 1]."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as error:
        raise MediaError(f"fichier WAV illisible: {error}") from error

    if rate <= 0 or channels <= 0:
        raise MediaError("en-tête WAV invalide")

    if width == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        ints = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise MediaError(f"profondeur WAV non prise en charge: {width * 8} bits")

    usable = len(samples) - len(samples) % channels
    samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    if len(samples) == 0:
        raise MediaError("fichier WAV vide")
    if len(samples) / rate > MAX_AUDIO_SECONDS:
        raise MediaError(f"extrait trop long (> {MAX_AUDIO_SECONDS:.0f} s)")
    return samples.astype(np.float32), rate


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    """Rééchantillonnage par FFT.

    En descendant (44,1 kHz -> 8 kHz), les fréquences au-delà de la nouvelle
    limite sont supprimées au lieu d'être repliées dans la bande utile comme
    avec une simple interpolation : un son enregistré à 44,1 kHz et le même
    enregistré à 8 kHz donnent alors le même spectrogramme.
    """
    if rate == target or len(samples) == 0:
        return samples
    output_length = max(1, int(round(len(samples) * target / rate)))
    spectrum = np.fft.rfft(samples.astype(np.float64))
    bin_count = output_length // 2 + 1
    if bin_count <= len(spectrum):
        spectrum = spectrum[:bin_count]
    else:
        spectrum = np.concatenate([spectrum, np.zeros(bin_count - len(spectrum), dtype=spectrum.dtype)])
    return (np.fft.irfft(spectrum, output_length) * (output_length / len(samples))).astype(np.float32)


def load_audio(data: bytes, params: dict[str, Any] | None = None) -> np.ndarray:
    """Octets WAV -> signal mono à la fréquence attendue par le modèle."""
    settings = {**AUDIO_DEFAULTS, **(params or {})}
    samples, rate = decode_wav(data)
    return resample(samples, rate, int(settings["sample_rate"]))


def fit_length(samples: np.ndarray, length: int) -> np.ndarray:
    """Coupe ou complète par des zéros pour obtenir exactement `length` échantillons."""
    if len(samples) >= length:
        return samples[:length]
    return np.pad(samples, (0, length - len(samples)))


def window_starts(n_samples: int, params: dict[str, Any] | None = None) -> list[int]:
    """Indices de début des fenêtres de `clip_seconds` couvrant tout l'extrait."""
    settings = {**AUDIO_DEFAULTS, **(params or {})}
    sample_rate = int(settings["sample_rate"])
    clip_length = int(round(float(settings["clip_seconds"]) * sample_rate))
    hop_length = max(1, int(round(float(settings["hop_seconds"]) * sample_rate)))
    if n_samples <= clip_length:
        return [0]
    starts = list(range(0, n_samples - clip_length + 1, hop_length))
    if starts[-1] + clip_length < n_samples:
        starts.append(n_samples - clip_length)  # dernière fenêtre calée sur la fin de l'extrait
    return starts


def split_windows(samples: np.ndarray, params: dict[str, Any] | None = None) -> list[np.ndarray]:
    """Découpe un extrait en fenêtres de `clip_seconds` (un extrait court est complété par du silence)."""
    settings = {**AUDIO_DEFAULTS, **(params or {})}
    clip_length = int(round(float(settings["clip_seconds"]) * int(settings["sample_rate"])))
    return [fit_length(samples[start:start + clip_length], clip_length)
            for start in window_starts(len(samples), settings)]


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


_FILTERBANK_CACHE: dict[tuple, np.ndarray] = {}


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Banc de filtres triangulaires (échelle mel HTK), forme (n_mels, n_fft // 2 + 1)."""
    key = (sample_rate, n_fft, n_mels, fmin, fmax)
    if key in _FILTERBANK_CACHE:
        return _FILTERBANK_CACHE[key]
    fmax = min(fmax, sample_rate / 2)
    frequencies = np.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)
    hz_points = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    filters = np.zeros((n_mels, len(frequencies)), dtype=np.float64)
    for band in range(n_mels):
        left, center, right = hz_points[band], hz_points[band + 1], hz_points[band + 2]
        rising = (frequencies - left) / max(center - left, 1e-9)
        falling = (right - frequencies) / max(right - center, 1e-9)
        filters[band] = np.maximum(0.0, np.minimum(rising, falling))
    filters = filters.astype(np.float32)
    _FILTERBANK_CACHE[key] = filters
    return filters


def log_mel(samples: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Signal mono -> spectrogramme log-mel normalisé, forme (1, n_mels, n_frames)."""
    settings = {**AUDIO_DEFAULTS, **(params or {})}
    n_fft = int(settings["n_fft"])
    hop_length = int(settings["hop_length"])
    sample_rate = int(settings["sample_rate"])

    padded = np.pad(samples.astype(np.float32), (n_fft // 2, n_fft // 2), mode="reflect")
    if len(padded) < n_fft:
        padded = np.pad(padded, (0, n_fft - len(padded)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length]
    window = np.hanning(n_fft).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2  # (frames, n_fft//2+1)

    filters = mel_filterbank(sample_rate, n_fft, int(settings["n_mels"]),
                             float(settings["fmin"]), float(settings["fmax"]))
    mel = np.log(power @ filters.T + 1e-6).T  # (n_mels, frames)

    # normalisation par extrait : le modèle devient peu sensible au volume du micro
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel[np.newaxis].astype(np.float32)
