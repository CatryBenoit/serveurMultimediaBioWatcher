"""Détecteur seul (fumée, Pyronear) : boîte la plus sûre, filtre des boîtes trop larges, chargement."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from mediaserver.analysis import STATUS_NOTHING, decode, run_task
from mediaserver.config import Thresholds
from mediaserver.models import DetectPipeline, load_models

from .conftest import write_tiny_smoke_detector

# boîte (cx, cy, w, h) dans le carré 64 × 64 vu par le détecteur
BOX = (32.0, 32.0, 20.0, 10.0)
THRESHOLDS = Thresholds(report=0.30, confident=0.80)


def png(color, size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def load(tmp_path, box=BOX, **detector) -> DetectPipeline:
    write_tiny_smoke_detector(tmp_path / "smoke", box, detector)
    model = load_models(tmp_path)["smoke"]
    assert isinstance(model, DetectPipeline)
    return model


def test_smoke_found_with_box(tmp_path):
    model = load(tmp_path)
    res = run_task("smoke", model, decode("image", png((255, 0, 0))), THRESHOLDS)
    assert res.label == "smoke"
    assert 0.5 < res.confidence < 1.0
    # carré 64 × 64 sans bandes à gauche, 8 px en haut : (22, 27, 42, 37) -> (22, 19, 42, 29) dans 64 × 48
    assert res.box == pytest.approx([22 / 64, 19 / 48, 42 / 64, 29 / 48], abs=1e-3)


def test_dark_image_is_nothing(tmp_path):
    # image carrée : pas de bandes grises, luminosité nulle -> confiance sigmoid(-2) ≈ 0,12
    model = load(tmp_path)
    media = decode("image", png((0, 0, 0), size=(64, 64)))
    scores, _ = model.predict_image(media.image)
    assert scores[1] == pytest.approx(0.119, abs=0.01)
    res = run_task("smoke", model, media, THRESHOLDS)
    assert res.status == STATUS_NOTHING and res.box is None


def test_too_wide_box_is_ignored(tmp_path):
    # 40 px sur 64 = 62 % de la largeur > 40 % : nuage ou brouillard, comme dans pyro-engine
    model = load(tmp_path, box=(32.0, 32.0, 40.0, 10.0))
    scores, info = model.predict_image(decode("image", png((255, 0, 0))).image)
    assert scores.tolist() == [1.0, 0.0] and info == {}
    wide_ok = load(tmp_path, box=(32.0, 32.0, 40.0, 10.0), max_box_width=1.0)
    assert wide_ok.predict_image(decode("image", png((255, 0, 0))).image)[0][1] > 0.5


def test_scores_are_probabilities(tmp_path):
    scores, _ = load(tmp_path).predict_image(decode("image", png((0, 0, 255))).image)
    assert scores.sum() == pytest.approx(1.0)
    with pytest.raises(TypeError):
        load(tmp_path).predict(np.zeros((1, 3, 8, 8), np.float32))


def test_labels_must_be_background_and_one_object(tmp_path):
    write_tiny_smoke_detector(tmp_path / "smoke", BOX)
    meta_path = tmp_path / "smoke" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["labels"] = ["background", "smoke", "fire"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="détecteur seul"):
        load_models(tmp_path)


def test_missing_detector_disables_task(tmp_path, caplog):
    # dépôt fraîchement cloné : meta.json est dans git, pas detector.onnx
    write_tiny_smoke_detector(tmp_path / "smoke", BOX)
    (tmp_path / "smoke" / "detector.onnx").unlink()
    assert "smoke" not in load_models(tmp_path)
    assert "import_pyronear" in caplog.text
