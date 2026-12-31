"""Pipeline détecteur + classifieur (DeepFaune) : géométrie, décodage YOLO, décision, bout en bout."""

import io
import json

import numpy as np
import pytest
from PIL import Image
from websockets.asyncio.client import connect

from mediaserver import detection as det
from mediaserver import preprocess as pp
from mediaserver.analysis import STATUS_DETECTED, STATUS_NOTHING, STATUS_TO_VERIFY, decode, run_task
from mediaserver.central import CentralClient
from mediaserver.config import Config, Thresholds
from mediaserver.models import BACKGROUND, DetectClassifyPipeline, load_models
from mediaserver.server import MediaServer

from .conftest import write_tiny_pipeline

LABELS = [BACKGROUND, "chevreuil", "sanglier", "chat"]
# moyenne par canal (après normalisation ImageNet) -> logits [chevreuil, sanglier, chat]
# rouge -> chevreuil, bleu -> chat
CLASSIFIER_WEIGHTS = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
# boîte (cx, cy, w, h) dans l'image 64 × 64 vue par le détecteur
BOX = (32.0, 32.0, 20.0, 10.0)
THRESHOLDS = Thresholds(report=0.40, confident=0.70)


def plain(color, size=(64, 48)) -> Image.Image:
    return Image.new("RGB", size, color)


@pytest.fixture
def pipeline(tmp_path) -> DetectClassifyPipeline:
    write_tiny_pipeline(tmp_path / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS, verify_labels=["chat"])
    model = load_models(tmp_path)["fauna"]
    assert isinstance(model, DetectClassifyPipeline)
    return model


# ------------------------------------------------------------------ géométrie

def test_resize_bilinear_follows_opencv():
    arr = np.array([[0.0, 10.0], [20.0, 30.0]])[:, :, None]
    out = det.resize_bilinear(arr, 4, 4)[:, :, 0]
    # centres de pixels : (0,0) et (3,3) restent sur les coins, (1,1) mélange les quatre
    assert out[0, 0] == pytest.approx(0.0)
    assert out[3, 3] == pytest.approx(30.0)
    assert out[1, 1] == pytest.approx(7.5)
    assert np.array_equal(det.resize_bilinear(arr, 2, 2), arr.astype(np.float32))


def test_letterbox_keeps_ratio_with_minimal_bands():
    lb = det.letterbox(plain((255, 0, 0), (200, 150)), {"size": 64, "stride": 32})
    # 200 × 150 -> 64 × 48, puis 8 px de gris en haut et en bas (multiple de 32)
    assert lb.array.shape == (1, 3, 64, 64)
    assert lb.gain == pytest.approx(0.32) and lb.pad == (0, 8)
    assert lb.array[0, :, 0, 0] == pytest.approx([114 / 255] * 3)     # bande grise
    assert lb.array[0, :, 32, 32] == pytest.approx([1.0, 0.0, 0.0])    # image
    assert lb.array.dtype == np.float32


def test_letterbox_square_when_not_auto():
    lb = det.letterbox(plain((0, 0, 0), (100, 30)), {"size": 64, "stride": 32, "auto": False})
    assert lb.array.shape == (1, 3, 64, 64)


def test_decode_yolo_scales_boxes_back_and_sorts():
    lb = det.letterbox(plain((0, 0, 0), (200, 150)), {"size": 64, "stride": 32})
    raw = np.zeros((1, 7, 3), dtype=np.float32)
    raw[0, :4, 0], raw[0, 4, 0] = (32, 40, 20, 10), 0.90   # animal
    raw[0, :4, 1], raw[0, 5, 1] = (10, 20, 4, 4), 0.95     # personne, plus sûre
    raw[0, :4, 2], raw[0, 4, 2] = (50, 50, 4, 4), 0.10     # trop faible : ignorée
    found = det.decode_yolo(raw, lb, (200, 150))
    assert [d.cls for d in found] == [1, 0]
    animal = found[1]
    assert animal.box == pytest.approx([22 / 0.32, (35 - 8) / 0.32, 42 / 0.32, (45 - 8) / 0.32])
    assert det.best_animal(found, 0.6) is animal
    assert det.best_animal(found, 0.95) is None


def test_decode_yolo_rejects_bad_shape():
    lb = det.letterbox(plain((0, 0, 0)), {"size": 64})
    with pytest.raises(ValueError, match="forme"):
        det.decode_yolo(np.zeros((1, 3)), lb, (64, 48))


def test_crop_square_like_deepfaune():
    img = plain((0, 255, 0), (100, 80))
    assert det.crop_square(img, np.array([10, 20, 50, 30])).size == (40, 40)
    # près du bord : rectangle, l'image n'est pas complétée
    assert det.crop_square(img, np.array([0, 0, 40, 10])).size == (40, 25)
    assert det.normalized_box(np.array([10, 20, 50, 40]), (100, 80)) == [0.1, 0.25, 0.5, 0.5]


def test_image_to_array_resample_option():
    img = plain((255, 0, 0))
    assert pp.image_to_array(img, {"size": 16, "resample": "bicubic"}).shape == (3, 16, 16)
    with pytest.raises(ValueError, match="inconnu"):
        pp.image_to_array(img, {"resample": "lanczos"})


# ------------------------------------------------------------------ pipeline

def test_animal_is_detected_classified_and_located(pipeline):
    scores, info = pipeline.predict_image(plain((255, 0, 0)))
    assert scores.sum() == pytest.approx(1.0, abs=1e-5)
    assert scores[0] == pytest.approx(1 - 0.8345, abs=0.01)     # 1 - confiance du détecteur
    assert int(scores.argmax()) == LABELS.index("chevreuil")
    # boîte (22, 19, 42, 29) dans la photo 64 × 48
    assert info["box"] == pytest.approx([22 / 64, 19 / 48, 42 / 64, 29 / 48], abs=1e-3)

    res = run_task("fauna", pipeline, decode("image", png(plain((255, 0, 0)))), THRESHOLDS)
    assert res.status == STATUS_DETECTED and res.label == "chevreuil"
    assert res.confidence == pytest.approx(0.83, abs=0.01)
    assert res.to_dict()["box"] == pytest.approx(info["box"])


def test_empty_image_gives_nothing(pipeline):
    scores, info = pipeline.predict_image(plain((0, 0, 0)))
    assert scores.tolist() == [1.0, 0.0, 0.0, 0.0] and info == {}
    res = run_task("fauna", pipeline, decode("image", png(plain((0, 0, 0)))), THRESHOLDS)
    assert res.status == STATUS_NOTHING and res.label is None
    assert "box" not in res.to_dict()


def test_verify_label_is_never_confident(pipeline):
    res = run_task("fauna", pipeline, decode("image", png(plain((0, 0, 255)))), THRESHOLDS)
    assert res.label == "chat" and res.confidence >= THRESHOLDS.confident
    assert res.status == STATUS_TO_VERIFY


def test_pipeline_refuses_plain_predict(pipeline):
    with pytest.raises(TypeError):
        pipeline.predict(np.zeros((1, 3, 16, 16), np.float32))


def test_missing_pipeline_file_disables_task(tmp_path, caplog):
    # dépôt fraîchement cloné : meta.json est dans git, pas les gros .onnx
    write_tiny_pipeline(tmp_path / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS)
    (tmp_path / "fauna" / "classifier.onnx").unlink()
    assert "fauna" not in load_models(tmp_path)
    assert "export_deepfaune" in caplog.text
    assert load_models(tmp_path, demo=True)["fauna"].demo is True


def test_pipeline_label_count_mismatch(tmp_path):
    write_tiny_pipeline(tmp_path / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS)
    meta_path = tmp_path / "fauna" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["labels"] = LABELS[:-1]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sorties"):
        load_models(tmp_path)


def test_pipeline_needs_background_first(tmp_path):
    write_tiny_pipeline(tmp_path / "fauna", ["chevreuil", BACKGROUND, "sanglier", "chat"], BOX, CLASSIFIER_WEIGHTS)
    with pytest.raises(ValueError, match="première classe"):
        load_models(tmp_path)


def test_unknown_pipeline_is_refused(tmp_path):
    write_tiny_pipeline(tmp_path / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS)
    meta_path = tmp_path / "fauna" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["pipeline"] = "autre"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="pipeline inconnu"):
        load_models(tmp_path)


# ------------------------------------------------------------------ bout en bout

def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


async def test_box_is_sent_to_phone_and_central(tmp_path, fake_central):
    write_tiny_pipeline(tmp_path / "models" / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS)
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", central_port=port)
    server = MediaServer(cfg, load_models(tmp_path / "models"), CentralClient("127.0.0.1", port))
    await server.start()
    try:
        ws = await connect(f"ws://127.0.0.1:{server.port}", max_size=None)
        await ws.send(json.dumps({"type": "hello", "client": "pytest"}))
        welcome = json.loads(await ws.recv())
        assert welcome["tasks"]["fauna"]["labels"] == LABELS
        data = png(plain((255, 0, 0)))
        await ws.send(json.dumps({"type": "analyze", "media": "image", "size": len(data), "tasks": ["fauna"],
                                  "source": "CAM-02"}))
        await ws.send(data)
        res = json.loads(await ws.recv())
        await ws.close()
    finally:
        await server.stop()

    (r,) = res["results"]
    assert r["label"] == "chevreuil" and r["status"] == "detected" and len(r["box"]) == 4
    payload = json.loads((await fake_central.wait_lines(1))[0].split(" ")[3])
    assert payload["label"] == "chevreuil" and payload["box"] == r["box"]

    # copie annotée à côté de l'original, transmise au téléphone et au serveur central
    assert res["media_annotated"] == res["media_ref"].rsplit(".", 1)[0] + ".annotated.jpg"
    assert payload["media_annotated"] == res["media_annotated"]
    original = Image.open(tmp_path / "storage" / res["media_ref"])
    annotated = Image.open(tmp_path / "storage" / res["media_annotated"])
    assert annotated.format == "JPEG" and annotated.size == original.size
    assert original.convert("RGB").getpixel((0, 0)) == (255, 0, 0)  # l'original n'est pas touché


async def test_annotation_can_be_turned_off(tmp_path, fake_central):
    write_tiny_pipeline(tmp_path / "models" / "fauna", LABELS, BOX, CLASSIFIER_WEIGHTS)
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", central_port=port, annotate=False)
    server = MediaServer(cfg, load_models(tmp_path / "models"), CentralClient("127.0.0.1", port))
    await server.start()
    try:
        ws = await connect(f"ws://127.0.0.1:{server.port}", max_size=None)
        await ws.send(json.dumps({"type": "hello", "client": "pytest"}))
        await ws.recv()
        data = png(plain((255, 0, 0)))
        await ws.send(json.dumps({"type": "analyze", "media": "image", "size": len(data), "tasks": ["fauna"]}))
        await ws.send(data)
        res = json.loads(await ws.recv())
        await ws.close()
    finally:
        await server.stop()
    assert res["results"][0]["status"] == "detected" and res["media_annotated"] is None
    assert not list((tmp_path / "storage").rglob("*.annotated.jpg"))
