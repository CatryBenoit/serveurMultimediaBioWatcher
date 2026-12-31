"""Présence humaine : résultat `human` ajouté quand le détecteur de faune voit une personne."""

import io
import json

import numpy as np
import pytest
from PIL import Image
from websockets.asyncio.client import connect

from mediaserver import detection as det
from mediaserver.analysis import (STATUS_DETECTED, STATUS_NOTHING, STATUS_TO_VERIFY, decode, person_result,
                                  run_task)
from mediaserver.central import CentralClient
from mediaserver.config import DEFAULT_THRESHOLDS, HUMAN_TASK, Config
from mediaserver.models import BACKGROUND, load_models
from mediaserver.server import MediaServer

from .conftest import write_tiny_pipeline, write_tiny_speciesnet

LABELS = [BACKGROUND, "chevreuil", "sanglier"]
BOX = (32.0, 32.0, 20.0, 10.0)
CLASSES = ["animal", "person", "vehicle"]
ANIMAL, PERSON, VEHICLE = 0, 1, 2
LEFT, RIGHT = (4, 8, 20, 40), (40, 8, 60, 40)  # boîtes en pixels d'une photo 64 × 48
GUYANE = {"lat": 4.93, "lon": -52.33}


def seen(cls: int, confidence: float, box=LEFT) -> det.Detection:
    return det.Detection(np.array(box, dtype=np.float32), confidence, cls)


def png(color=(255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, "PNG")
    return buf.getvalue()


def stub(model, *found: det.Detection):
    """Remplace le détecteur : il « voit » les boîtes données, triées par confiance."""
    model.detector = lambda img: sorted(found, key=lambda d: -d.confidence)
    model.detector_params["classes"] = CLASSES
    return model


@pytest.fixture
def deepfaune(tmp_path):
    write_tiny_pipeline(tmp_path / "fauna", LABELS, BOX, np.array([[3.0, 0.0], [0.0, 0.0], [0.0, 3.0]]))
    return load_models(tmp_path)["fauna"]


@pytest.fixture
def speciesnet(tmp_path):
    weights = np.zeros((3, 7))
    weights[0, 3] = 9.0  # rouge -> jaguar
    write_tiny_speciesnet(tmp_path / "fauna-guyane", BOX, weights)
    return load_models(tmp_path)["fauna"].select(**GUYANE)


def analyse(model):
    fauna = run_task("fauna", model, decode("image", png()), DEFAULT_THRESHOLDS["fauna"])
    return fauna, person_result(fauna, DEFAULT_THRESHOLDS[HUMAN_TASK])


# ------------------------------------------------------------------ détecteur

def test_person_class_comes_from_meta():
    assert det.person_class({"classes": CLASSES}) == PERSON
    assert det.person_class({"classes": ["smoke"]}) is None
    assert det.person_class({}) is None


def test_same_box_seen_rather_as_an_animal_is_not_a_person():
    monkey = [seen(ANIMAL, 0.9), seen(PERSON, 0.7)]
    assert det.best_person(monkey, PERSON) is None
    assert det.best_person([seen(PERSON, 0.9), seen(ANIMAL, 0.7)], PERSON).confidence == 0.9
    elsewhere = [seen(ANIMAL, 0.9, RIGHT), seen(PERSON, 0.7)]
    assert det.best_person(elsewhere, PERSON).confidence == 0.7
    assert det.best_person(elsewhere, None) is None


# ------------------------------------------------------------------ pipelines

@pytest.mark.parametrize("name", ["deepfaune", "speciesnet"])
def test_person_alone(name, request):
    fauna, human = analyse(stub(request.getfixturevalue(name), seen(PERSON, 0.95)))
    assert (fauna.status, fauna.box) == (STATUS_NOTHING, None)
    assert (human.task, human.label, human.status, human.confidence) == ("human", "humain", STATUS_DETECTED, 0.95)
    assert human.box == [0.0625, 0.1667, 0.3125, 0.8333]
    assert human.model_version == fauna.model_version
    assert "person" not in fauna.to_dict() and "person" not in human.to_dict()


@pytest.mark.parametrize("name, species", [("deepfaune", "chevreuil"), ("speciesnet", "jaguar")])
def test_person_and_animal_on_the_same_photo(name, species, request):
    model = stub(request.getfixturevalue(name), seen(PERSON, 0.95), seen(ANIMAL, 0.9, RIGHT))
    fauna, human = analyse(model)
    assert fauna.label == species and human.label == "humain"
    assert fauna.box != human.box


@pytest.mark.parametrize("confidence, status", [(0.59, None), (0.60, STATUS_TO_VERIFY), (0.79, STATUS_TO_VERIFY),
                                                (0.80, STATUS_DETECTED)])
def test_thresholds(deepfaune, confidence, status):
    _, human = analyse(stub(deepfaune, seen(PERSON, confidence)))
    assert (human.status if human else None) == status


def test_animal_or_vehicle_is_not_a_person(deepfaune):
    assert analyse(stub(deepfaune, seen(ANIMAL, 0.95)))[1] is None
    assert analyse(stub(deepfaune, seen(VEHICLE, 0.95)))[1] is None


# ------------------------------------------------------------------ bout en bout

async def ask(tmp_path, fake_central, model, tasks=("fauna",), **config):
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", central_port=port, **config)
    server = MediaServer(cfg, {"fauna": model}, CentralClient("127.0.0.1", port))
    await server.start()
    try:
        async with connect(f"ws://127.0.0.1:{server.port}", max_size=None) as ws:
            await ws.send(json.dumps({"type": "hello", "client": "pytest"}))
            await ws.recv()
            data = png()
            await ws.send(json.dumps({"type": "analyze", "media": "image", "size": len(data),
                                      "tasks": list(tasks), "source": "CAM-02"}))
            await ws.send(data)
            answer = json.loads(await ws.recv())
        if answer["forwarded"]:
            await fake_central.wait_lines(answer["forwarded"])
        return answer
    finally:
        await server.stop()


async def test_person_is_sent_to_phone_and_central(tmp_path, fake_central, deepfaune):
    res = await ask(tmp_path, fake_central, stub(deepfaune, seen(PERSON, 0.95)))
    assert [(r["task"], r["status"]) for r in res["results"]] == [("fauna", "nothing"), ("human", "detected")]
    assert res["forwarded"] == 1
    command, kind, _, value = fake_central.lines[0].split(" ")
    payload = json.loads(value)
    assert (command, kind, payload["label"], payload["source"]) == ("STOREANALYSIS", "human", "humain", "CAM-02")
    assert payload["box"] == res["results"][1]["box"]
    assert (tmp_path / "storage" / payload["media"]).is_file()
    assert (tmp_path / "storage" / payload["media_annotated"]).is_file()


async def test_detection_can_be_turned_off(tmp_path, fake_central, deepfaune):
    res = await ask(tmp_path, fake_central, stub(deepfaune, seen(PERSON, 0.95)), detect_humans=False)
    assert [r["task"] for r in res["results"]] == ["fauna"]
    assert res["forwarded"] == 0 and res["media_ref"] is None
    assert not (tmp_path / "storage").exists() or not any((tmp_path / "storage").rglob("*.png"))


def test_environment(monkeypatch):
    assert Config.from_env().detect_humans is True
    monkeypatch.setenv("MEDIA_HUMAN", "0")
    monkeypatch.setenv("MEDIA_HUMAN_CONFIDENT", "0.9")
    cfg = Config.from_env()
    assert cfg.detect_humans is False and cfg.thresholds[HUMAN_TASK].confident == 0.9
