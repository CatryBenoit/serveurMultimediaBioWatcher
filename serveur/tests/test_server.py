"""Tests de bout en bout : client WebSocket -> serveur -> faux serveur central."""

import io
import json

import numpy as np
import pytest
from PIL import Image
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from mediaserver.central import CentralClient
from mediaserver.config import Config
from mediaserver.models import DemoClassifier, load_models
from mediaserver.server import MediaServer

from .conftest import make_wav, write_tiny_onnx

# moyenne par canal (après normalisation ImageNet) -> logits [background, chevreuil, sanglier]
# image rouge : chevreuil très probable ; image noire : background
FAUNA_WEIGHTS = np.array([[0.0, 6.0, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def plain_jpeg(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
async def setup(tmp_path, fake_central):
    write_tiny_onnx(tmp_path / "models" / "fauna", "fauna", "image",
                    ["background", "chevreuil", "sanglier"], FAUNA_WEIGHTS)
    models = load_models(tmp_path / "models")       # fauna = vrai ONNX, smoke absent
    models["sound"] = DemoClassifier("sound")       # sound = démo
    port = await fake_central.start()
    cfg = Config(host="127.0.0.1", port=0, storage_dir=tmp_path / "storage", models_dir=tmp_path / "models",
                 central_port=port, token="secret")
    server = MediaServer(cfg, models, CentralClient("127.0.0.1", port))
    await server.start()
    yield server, fake_central, tmp_path
    await server.stop()


async def open_client(server, token="secret"):
    ws = await connect(f"ws://127.0.0.1:{server.port}", max_size=None)
    await ws.send(json.dumps({"type": "hello", "client": "pytest", "token": token}))
    return ws, json.loads(await ws.recv())


async def analyze(ws, data: bytes, **fields):
    await ws.send(json.dumps({"type": "analyze", "size": len(data), **fields}))
    await ws.send(data)
    return json.loads(await ws.recv())


async def test_welcome_lists_tasks(setup):
    server, _, _ = setup
    ws, welcome = await open_client(server)
    assert welcome["type"] == "welcome"
    assert welcome["tasks"]["fauna"]["available"] and not welcome["tasks"]["fauna"]["demo"]
    assert welcome["tasks"]["smoke"] == {"available": False}
    assert welcome["tasks"]["sound"]["demo"] is True
    await ws.close()


async def test_animal_detected_stored_and_forwarded(setup):
    server, central, tmp = setup
    ws, _ = await open_client(server)
    res = await analyze(ws, plain_jpeg((255, 0, 0)), id="r1", media="image", source="CAM-02",
                        author="Marie Durand", lat=47.6, lon=6.8, taken_at="2026-11-04T19:51:27")
    await ws.close()

    by_task = {r["task"]: r for r in res["results"]}
    assert by_task["smoke"]["status"] == "unavailable"
    assert by_task["fauna"]["status"] == "detected" and by_task["fauna"]["label"] == "chevreuil"
    assert res["forwarded"] == 1 and res["media_ref"].endswith(".jpg")
    assert (tmp / "storage" / res["media_ref"]).is_file()

    line = (await central.wait_lines(1))[0]
    _, kind, date, value = line.split(" ")
    payload = json.loads(value)
    assert (kind, date) == ("fauna", "2026-11-04T19:51:27")
    assert payload["label"] == "chevreuil" and payload["status"] == "detected"
    assert payload["author"] == "Marie_Durand" and payload["source"] == "CAM-02"
    assert payload["media"] == res["media_ref"] and payload["request"] == "r1"
    assert "demo" not in payload
    # classifieur simple : pas de boîte, donc pas de copie annotée
    assert res["media_annotated"] is None and "media_annotated" not in payload


async def test_empty_image_is_neither_kept_nor_forwarded(setup):
    server, central, tmp = setup
    ws, _ = await open_client(server)
    res = await analyze(ws, plain_jpeg((0, 0, 0)), media="image", tasks=["fauna"])
    await ws.close()
    assert res["results"][0]["status"] == "nothing"
    assert res["media_ref"] is None and res["forwarded"] == 0
    assert not (tmp / "storage").exists() or not any((tmp / "storage").rglob("*.*"))
    assert central.lines == []


async def test_audio_with_demo_model(setup):
    server, _, _ = setup
    ws, _ = await open_client(server)
    res = await analyze(ws, make_wav(seconds=7.0, rate=22050, channels=2), media="audio")
    await ws.close()
    (r,) = res["results"]
    assert r["task"] == "sound" and r["demo"] is True
    assert r["top"][0]["label"] in DemoClassifier("sound").meta.labels


async def test_bad_token_is_refused(setup):
    server, _, _ = setup
    ws, answer = await open_client(server, token="wrong")
    assert answer["code"] == "unauthorized"
    with pytest.raises(ConnectionClosed):
        await ws.recv()


async def test_hello_is_required(setup):
    server, _, _ = setup
    ws = await connect(f"ws://127.0.0.1:{server.port}")
    await ws.send(json.dumps({"type": "ping"}))
    assert json.loads(await ws.recv())["code"] == "hello_required"
    with pytest.raises(ConnectionClosed):
        await ws.recv()


async def test_protocol_errors_keep_connection_open(setup):
    server, _, _ = setup
    ws, _ = await open_client(server)

    await ws.send(b"\x00\x01")
    assert json.loads(await ws.recv())["code"] == "unexpected_binary"

    await ws.send(json.dumps({"type": "analyze", "id": "x", "media": "image", "size": 10}))
    await ws.send(b"\x00" * 5)
    err = json.loads(await ws.recv())
    assert err["code"] == "size_mismatch" and err["id"] == "x"

    await ws.send(json.dumps({"type": "analyze", "media": "image", "size": 3}))
    await ws.send(json.dumps({"type": "ping"}))
    assert json.loads(await ws.recv())["code"] == "media_expected"

    err = await analyze(ws, b"pas une image", media="image")
    assert err["code"] == "bad_media"

    await ws.send(json.dumps({"type": "nimporte"}))
    assert json.loads(await ws.recv())["code"] == "unknown_type"

    await ws.send(json.dumps({"type": "ping"}))
    assert json.loads(await ws.recv()) == {"type": "pong"}

    await ws.send(json.dumps({"type": "status"}))
    status = json.loads(await ws.recv())
    assert status["clients"] == 1 and status["central"]["enabled"] is True
    await ws.close()


def test_label_count_mismatch_is_detected(tmp_path):
    write_tiny_onnx(tmp_path / "fauna", "fauna", "image", ["background", "chevreuil"], FAUNA_WEIGHTS)
    with pytest.raises(ValueError, match="sorties"):
        load_models(tmp_path)


def test_wrong_task_folder_is_detected(tmp_path):
    write_tiny_onnx(tmp_path / "smoke", "fauna", "image", ["background", "chevreuil", "sanglier"], FAUNA_WEIGHTS)
    with pytest.raises(ValueError, match="incohérents"):
        load_models(tmp_path)


def test_missing_models_disable_tasks(tmp_path):
    assert load_models(tmp_path) == {}
    assert set(load_models(tmp_path, demo=True)) == {"smoke", "fauna", "sound"}
