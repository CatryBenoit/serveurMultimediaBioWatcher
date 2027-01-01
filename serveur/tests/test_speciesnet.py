"""SpeciesNet (faune de Guyane) : règles de l'ensemble, recadrage, détecteur YOLOv5, choix par la position."""

import io
import json

import numpy as np
import pytest
from PIL import Image
from websockets.asyncio.client import connect

from mediaserver import detection as det
from mediaserver import speciesnet as sn
from mediaserver.analysis import STATUS_DETECTED, STATUS_NOTHING, decode, run_task
from mediaserver.central import CentralClient
from mediaserver.config import Config, Thresholds
from mediaserver.models import (BACKGROUND, DetectClassifyPipeline, RegionalModels, SpeciesNetPipeline,
                                load_models)
from mediaserver.server import MediaServer

from .conftest import SPECIESNET_CLASSES, tiny_speciesnet_tables, write_tiny_pipeline, write_tiny_speciesnet

THRESHOLDS = Thresholds(report=0.40, confident=0.70)
BOX = (32.0, 32.0, 20.0, 10.0)  # (cx, cy, w, h) dans l'image 64 × 64 vue par le détecteur
# moyenne des canaux du recadrage -> logits des 7 classes : rouge -> jaguar, vert -> vide, bleu -> tigre
WEIGHTS = np.zeros((3, len(SPECIESNET_CLASSES)))
WEIGHTS[0, SPECIESNET_CLASSES.index("jaguar")] = 9.0
WEIGHTS[1, SPECIESNET_CLASSES.index("blank")] = 9.0
WEIGHTS[2, SPECIESNET_CLASSES.index("tiger")] = 9.0
GUYANE = (4.93, -52.33)      # Cayenne
METROPOLE = (47.64, 6.86)    # Vosges


@pytest.fixture
def tables() -> sn.Tables:
    return sn.Tables(tiny_speciesnet_tables())


def probs(**named: float) -> np.ndarray:
    """Probabilités des 7 classes : celles nommées, le reste partagé entre les autres."""
    p = np.zeros(len(SPECIESNET_CLASSES), dtype=np.float32)
    rest = [i for i, n in enumerate(SPECIESNET_CLASSES) if n not in named]
    for name, value in named.items():
        p[SPECIESNET_CLASSES.index(name)] = value
    p[rest] = (1.0 - sum(named.values())) / len(rest)
    return p


# ------------------------------------------------------------------ règles de l'ensemble

def test_confident_species_of_the_country(tables):
    out = sn.combine(probs(jaguar=0.9), "animal", 0.9, tables)
    assert (out.name, round(out.score, 3), out.source) == ("jaguar", 0.9, "classifier")


def test_species_absent_from_country_rolls_up_to_family(tables):
    out = sn.combine(probs(tiger=0.85, jaguar=0.1), "animal", 0.9, tables)
    assert out.name == "cat_family" and out.source == "classifier+geofence+rollup_to_family"
    assert out.score >= 0.95


def test_blocked_genus_is_skipped_but_family_allowed(tables):
    out = sn.combine(probs(roe_deer=0.9), "animal", 0.9, tables)
    assert out.name == "deer_family" and out.source == "classifier+geofence+rollup_to_family"


def test_unsure_species_rolls_up_to_genus(tables):
    out = sn.combine(probs(jaguar=0.4, tiger=0.35), "animal", 0.9, tables)
    assert out.name == "panthera_species" and out.source == "classifier+rollup_to_genus"
    assert out.score == pytest.approx(0.75, abs=1e-6)


def test_mid_confidence_needs_detector(tables):
    # 0,7 : assez pour l'espèce seulement si le détecteur est un peu sûr (> 0,2)
    assert sn.combine(probs(jaguar=0.7), "animal", 0.3, tables).name == "jaguar"
    weak = sn.combine(probs(jaguar=0.7), "animal", 0.15, tables)
    assert weak.name == "panthera_species" and weak.source == "classifier+rollup_to_genus"


def test_blank_rules(tables):
    assert sn.combine(probs(blank=0.6), "animal", 0.1, tables).name == "blank"
    assert sn.combine(probs(blank=0.995), "animal", 0.9, tables).name == "blank"
    # vide pas assez sûr face à un détecteur sûr : animal sans nom
    out = sn.combine(probs(blank=0.6), "animal", 0.9, tables)
    assert (out.name, out.source) == ("animal", "detector")


def test_unknown_when_nothing_is_sure(tables):
    out = sn.combine(probs(blank=0.5), "animal", 0.3, tables)
    assert out.name == "unknown" and out.source == "classifier"
    # rien de sûr à l'espèce, mais 5 mammifères sur 7 classes : remontée à la classe
    assert sn.combine(probs(), "animal", 0.3, tables).name == "mammal"


def test_humans_and_vehicles(tables):
    assert sn.combine(probs(), "human", 0.8, tables).name == "human"
    assert sn.combine(probs(human=0.6), "vehicle", 0.3, tables).name == "human"
    assert sn.combine(probs(), "vehicle", 0.8, tables).name == "vehicle"


def test_geofence_rollup_failure_gives_unknown():
    raw = tiny_speciesnet_tables()
    raw["blocked_taxa"] = list(range(len(raw["taxon_names"])))
    out = sn.combine(probs(tiger=0.9), "animal", 0.9, sn.Tables(raw))
    assert out.name == "unknown" and out.source == "classifier+geofence+rollup_failed"


def test_outputs_leave_out_blocked_and_non_fauna(tables):
    outs = tables.outputs()
    assert "jaguar" in outs and "cat_family" in outs and "animal" in outs
    assert not {"tiger", "roe_deer", "capreolus_species", "blank", "human", "vehicle", "unknown"} & set(outs)


# ------------------------------------------------------------------ prétraitement

def test_crop_for_classifier_like_speciesnet():
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    img[:, :40] = (255, 128, 0)
    img[:, 40:] = (0, 0, 255)
    crop = sn.crop_for_classifier(Image.fromarray(img), np.array([0, 0, 40, 40], dtype=np.float32))
    assert crop.shape == (480, 480, 3) and crop.dtype == np.float32
    # couleur inchangée (troncature 8 bits comme torchvision) et rien de la moitié bleue
    assert np.allclose(crop[..., 0], 1.0) and np.allclose(crop[..., 1], 128 / 255) and crop[..., 2].max() == 0


def test_decode_yolov5_scales_boxes_and_multiplies_confidences():
    raw = np.zeros((1, 2, 8), dtype=np.float32)
    raw[0, 0] = [32, 32, 20, 10, 0.8, 0.9, 0.1, 0.0]   # animal 0,72
    raw[0, 1] = [10, 20, 4, 4, 0.9, 0.1, 0.95, 0.0]    # personne 0,855
    found = det.decode_yolov5(raw, image_size=(64, 48), letterboxed_size=(64, 64), min_conf=0.01)
    assert [d.cls for d in found] == [1, 0]
    assert found[1].confidence == pytest.approx(0.72)
    assert found[1].box.tolist() == [22.0, 19.0, 42.0, 29.0]  # bande de 8 px en haut retirée, arrondi
    assert det.best_animal(found, sn.DETECTION_THRESHOLD, inclusive=True).cls == 0
    with pytest.raises(ValueError):
        det.decode_yolov5(np.zeros((1, 8, 2)), (64, 48), (64, 64), 0.01)


# ------------------------------------------------------------------ pipeline complet

@pytest.fixture
def pipeline(tmp_path) -> SpeciesNetPipeline:
    write_tiny_speciesnet(tmp_path / "fauna-guyane", BOX, WEIGHTS)
    model = load_models(tmp_path)["fauna"]
    assert isinstance(model, RegionalModels) and model.default is None
    return model.select(*GUYANE)


def analyse(model, color, size=(64, 48)):
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return run_task("fauna", model, decode("image", buf.getvalue()), THRESHOLDS)


def test_jaguar_is_named_and_located(pipeline):
    r = analyse(pipeline, (255, 0, 0))
    assert (r.status, r.label) == (STATUS_DETECTED, "jaguar") and r.confidence > 0.99
    assert r.box == [round(22 / 64, 4), round(19 / 48, 4), round(42 / 64, 4), round(29 / 48, 4)]


def test_species_absent_from_guiana_becomes_family(pipeline):
    r = analyse(pipeline, (0, 0, 255))
    assert r.label == "cat_family"


def test_blank_and_dark_images_give_nothing(pipeline):
    assert analyse(pipeline, (0, 255, 0)).status == STATUS_NOTHING   # classifieur : vide
    # carrée : pas de bandes grises, le détecteur voit une image noire (confiance sous 0,1)
    assert analyse(pipeline, (0, 0, 0), size=(64, 64)).status == STATUS_NOTHING


def test_meta_must_list_every_output(tmp_path):
    write_tiny_speciesnet(tmp_path / "fauna-guyane", BOX, WEIGHTS)
    meta_path = tmp_path / "fauna-guyane" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["labels"].remove("jaguar")
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sortie"):
        load_models(tmp_path)


def test_missing_tables_disable_the_region(tmp_path, caplog):
    write_tiny_speciesnet(tmp_path / "fauna-guyane", BOX, WEIGHTS)
    (tmp_path / "fauna-guyane" / "speciesnet.json").unlink()
    assert "fauna" not in load_models(tmp_path)
    assert "export_speciesnet" in caplog.text


# ------------------------------------------------------------------ choix du modèle par la position

DEEPFAUNE_LABELS = [BACKGROUND, "chevreuil", "sanglier", "chat"]
DEEPFAUNE_WEIGHTS = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])


def write_both(models_dir):
    write_tiny_pipeline(models_dir / "fauna", DEEPFAUNE_LABELS, BOX, DEEPFAUNE_WEIGHTS)
    write_tiny_speciesnet(models_dir / "fauna-guyane", BOX, WEIGHTS)


def test_position_chooses_the_model(tmp_path):
    write_both(tmp_path)
    fauna = load_models(tmp_path)["fauna"]
    assert isinstance(fauna, RegionalModels)
    assert isinstance(fauna.select(*GUYANE), SpeciesNetPipeline)
    assert isinstance(fauna.select(*METROPOLE), DetectClassifyPipeline)
    assert isinstance(fauna.select(None, None), DetectClassifyPipeline)  # sans position : métropole
    assert fauna.meta.version == "test-pipeline" and fauna.demo is False


def test_folder_without_region_is_ignored(tmp_path, caplog):
    write_tiny_pipeline(tmp_path / "fauna", DEEPFAUNE_LABELS, BOX, DEEPFAUNE_WEIGHTS)
    write_tiny_speciesnet(tmp_path / "fauna-test", BOX, WEIGHTS)
    meta_path = tmp_path / "fauna-test" / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["region"]
    meta_path.write_text(json.dumps(meta))
    assert isinstance(load_models(tmp_path)["fauna"], DetectClassifyPipeline)
    assert "pas de bloc region" in caplog.text


def test_bad_region_is_refused(tmp_path):
    write_tiny_speciesnet(tmp_path / "fauna-guyane", BOX, WEIGHTS, region={"name": "guyane", "lat": [2.1]})
    with pytest.raises(ValueError, match="region"):
        load_models(tmp_path)


async def _ask(server, data, **fields):
    ws = await connect(f"ws://127.0.0.1:{server.port}", max_size=None)
    try:
        await ws.send(json.dumps({"type": "hello", "client": "pytest"}))
        welcome = json.loads(await ws.recv())
        await ws.send(json.dumps({"type": "analyze", "media": "image", "size": len(data), "tasks": ["fauna"],
                                  "source": "CAM-973", **fields}))
        await ws.send(data)
        return welcome, json.loads(await ws.recv())
    finally:
        await ws.close()


async def test_server_routes_guiana_photos_to_speciesnet(tmp_path, fake_central):
    write_both(tmp_path / "models")
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", central_port=port)
    server = MediaServer(cfg, load_models(tmp_path / "models"), CentralClient("127.0.0.1", port))
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (255, 0, 0)).save(buf, "PNG")
    await server.start()
    try:
        welcome, guyane = await _ask(server, buf.getvalue(), lat=GUYANE[0], lon=GUYANE[1])
        _, metropole = await _ask(server, buf.getvalue(), lat=METROPOLE[0], lon=METROPOLE[1])
        _, nowhere = await _ask(server, buf.getvalue())
    finally:
        await server.stop()

    fauna = welcome["tasks"]["fauna"]
    assert fauna["model_version"] == "test-pipeline"
    region = fauna["regions"]["guyane"]
    assert region["model_version"] == "test-speciesnet" and region["country"] == "GUF"
    assert region["lat"] == [2.1, 5.8] and "jaguar" in region["labels"]
    assert (guyane["results"][0]["label"], guyane["results"][0]["model_version"]) == ("jaguar", "test-speciesnet")
    assert metropole["results"][0]["label"] == "chevreuil"
    assert nowhere["results"][0]["label"] == "chevreuil"
    payloads = [json.loads(line.split(" ")[3]) for line in await fake_central.wait_lines(3)]
    assert {p["label"] for p in payloads} == {"jaguar", "chevreuil"}


async def test_guiana_only_model_is_unavailable_elsewhere(tmp_path, fake_central):
    write_tiny_speciesnet(tmp_path / "models" / "fauna-guyane", BOX, WEIGHTS)
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", central_port=port)
    server = MediaServer(cfg, load_models(tmp_path / "models"), CentralClient("127.0.0.1", port))
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (255, 0, 0)).save(buf, "PNG")
    await server.start()
    try:
        welcome, res = await _ask(server, buf.getvalue(), lat=METROPOLE[0], lon=METROPOLE[1])
    finally:
        await server.stop()
    assert welcome["tasks"]["fauna"]["available"] is False
    assert "guyane" in welcome["tasks"]["fauna"]["regions"]
    assert res["results"][0]["status"] == "unavailable"
