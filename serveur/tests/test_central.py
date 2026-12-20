import asyncio
import json
from datetime import datetime

import pytest

from mediaserver import central as central_mod
from mediaserver.central import CentralClient, build_store_analysis, encode_value

from .conftest import FakeCentral

WHEN = datetime(2026, 11, 4, 19, 51, 27, 123456)


def test_line_matches_java_protocol():
    line = build_store_analysis("fauna", WHEN, {"label": "chevreuil", "confidence": 0.92,
                                                "author": "Marie Durand", "source": "CAM 02"})
    parts = line.split(" ")
    # ThreadServer.requestStoreAnalysis exige exactement 4 champs séparés par des espaces
    assert len(parts) == 4
    assert parts[:3] == ["STOREANALYSIS", "fauna", "2026-11-04T19:51:27"]
    value = json.loads(parts[3])
    assert value == {"label": "chevreuil", "confidence": 0.92, "author": "Marie_Durand", "source": "CAM_02"}


def test_value_is_ascii_without_spaces():
    text = encode_value({"label": "chat forestier", "author": "Hélène\tLe Gall", "nested": ["a b"]})
    assert " " not in text and "\t" not in text
    text.encode("ascii")
    assert json.loads(text)["author"] == "Hélène_Le_Gall"


def test_invalid_type_rejected():
    with pytest.raises(ValueError):
        build_store_analysis("bad type", WHEN, {})


async def test_results_are_sent(fake_central):
    port = await fake_central.start()
    client = CentralClient("127.0.0.1", port)
    await client.start()
    client.submit("smoke", WHEN, {"label": "smoke", "confidence": 0.88})
    client.submit("fauna", WHEN, {"label": "lynx", "confidence": 0.55})
    lines = await fake_central.wait_lines(2)
    await client.stop()
    assert lines[0].startswith("STOREANALYSIS smoke 2026-11-04T19:51:27 ")
    assert lines[1].startswith("STOREANALYSIS fauna ")
    assert client.sent == 2 and fake_central.connections == 1  # une seule connexion réutilisée


async def test_results_queued_while_central_down(monkeypatch):
    monkeypatch.setattr(central_mod, "RECONNECT_MIN", 0.05)
    monkeypatch.setattr(central_mod, "RECONNECT_MAX", 0.1)
    fake = FakeCentral()
    port = await fake.start()
    await fake.stop()  # le port est connu mais personne n'écoute

    client = CentralClient("127.0.0.1", port)
    await client.start()
    client.submit("sound", WHEN, {"label": "coup_de_feu"})
    await asyncio.sleep(0.2)
    assert client.status()["connected"] is False and client.queue.qsize() + client._in_flight >= 1

    await fake.start(port)  # le serveur central redémarre
    lines = await fake.wait_lines(1)
    assert lines[0].startswith("STOREANALYSIS sound ")
    await client.stop()
    await fake.stop()


async def test_error_answer_is_not_retried():
    fake = FakeCentral(answer="ERR invalid number of parameters")
    port = await fake.start()
    client = CentralClient("127.0.0.1", port)
    await client.start()
    client.submit("fauna", WHEN, {"label": "renard"})
    await fake.wait_lines(1)
    await client.stop()
    await fake.stop()
    assert client.rejected == 1 and client.sent == 0 and len(fake.lines) == 1


async def test_queue_keeps_most_recent():
    client = CentralClient("127.0.0.1", 1, queue_size=2)  # jamais démarré
    for i in range(3):
        client.submit("fauna", WHEN, {"n": i})
    assert client.dropped == 1
    remaining = [client.queue.get_nowait().line for _ in range(2)]
    assert '"n":1' in remaining[0] and '"n":2' in remaining[1]


def test_disabled_client_drops_everything():
    client = CentralClient("127.0.0.1", 1, enabled=False)
    assert client.submit("fauna", WHEN, {}) is False
    assert client.queue.empty()
