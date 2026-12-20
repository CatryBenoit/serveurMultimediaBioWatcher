import numpy as np
import pytest

from mediaserver import preprocess as pp

from .conftest import make_jpeg, make_wav


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_decode_wav_formats(width, channels):
    samples, rate = pp.decode_wav(make_wav(seconds=0.5, rate=8000, channels=channels, width=width))
    assert rate == 8000
    assert samples.dtype == np.float32
    assert len(samples) == 4000
    # sinusoïde d'amplitude 0.5, quel que soit le format d'origine
    assert 0.45 < np.abs(samples).max() <= 0.51


def test_decode_wav_rejects_garbage():
    with pytest.raises(pp.MediaError):
        pp.decode_wav(b"RIFF....not a wav")


def test_decode_wav_rejects_too_long():
    with pytest.raises(pp.MediaError, match="trop long"):
        pp.decode_wav(make_wav(seconds=pp.MAX_AUDIO_SECONDS + 1, rate=1000))


def test_resample_removes_frequencies_above_new_limit():
    # 6 kHz n'existe pas à 8 kHz (limite 4 kHz) : il doit disparaître, pas se replier à 2 kHz
    rate = 44100
    t = np.arange(rate) / rate
    high = pp.resample((0.5 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32), rate, 8000)
    assert np.abs(high).max() < 0.01
    low = pp.resample((0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), rate, 8000)
    assert 0.45 < np.abs(low[100:-100]).max() < 0.55


def test_resample_keeps_duration():
    sig = np.zeros(22050, dtype=np.float32)
    assert len(pp.resample(sig, 22050, 16000)) == 16000
    assert pp.resample(sig, 16000, 16000) is sig


def test_windows_cover_whole_clip():
    params = {"sample_rate": 100, "clip_seconds": 1.0, "hop_seconds": 0.5}
    assert pp.window_starts(50, params) == [0]
    assert pp.window_starts(100, params) == [0]
    # 2.3 s : fenêtres à 0, 0.5, 1.0 s puis une dernière calée sur la fin (1.3 s)
    assert pp.window_starts(230, params) == [0, 50, 100, 130]
    windows = pp.split_windows(np.ones(230, dtype=np.float32), params)
    assert all(len(w) == 100 for w in windows)
    short = pp.split_windows(np.ones(30, dtype=np.float32), params)
    assert len(short) == 1 and len(short[0]) == 100 and short[0][50] == 0.0


def test_log_mel_shape_and_normalisation():
    samples, rate = pp.decode_wav(make_wav(seconds=5.0))
    mel = pp.log_mel(samples)
    frames = 5 * 16000 // pp.AUDIO_DEFAULTS["hop_length"] + 1
    assert mel.shape == (1, pp.AUDIO_DEFAULTS["n_mels"], frames)
    assert mel.dtype == np.float32
    assert abs(float(mel.mean())) < 1e-3 and abs(float(mel.std()) - 1.0) < 1e-2
    # une sinusoïde à 440 Hz doit dominer les bandes basses
    energy = mel[0].mean(axis=1)
    assert energy.argmax() < pp.AUDIO_DEFAULTS["n_mels"] // 3


def test_log_mel_almost_independent_of_volume():
    # vrai enregistrement = son + bruit de fond (une sinusoïde pure touche le plancher du log)
    samples, _ = pp.decode_wav(make_wav(seconds=1.0))
    samples = samples + 0.05 * np.random.default_rng(0).standard_normal(len(samples)).astype(np.float32)
    np.testing.assert_allclose(pp.log_mel(samples), pp.log_mel(samples * 0.1), atol=1e-2)


def test_image_to_array():
    img = pp.decode_image(make_jpeg())
    arr = pp.image_to_array(img)
    assert arr.shape == (3, 224, 224) and arr.dtype == np.float32
    arr = pp.image_to_array(img, {"size": 96})
    assert arr.shape == (3, 96, 96)


def test_decode_image_rejects_garbage():
    with pytest.raises(pp.MediaError, match="format non reconnu"):
        pp.decode_image(b"not an image at all")
