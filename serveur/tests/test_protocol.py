from datetime import datetime, timezone

import pytest

from mediaserver.protocol import AnalyzeRequest, ProtocolError, parse_json

MAX = 1000


def req(**fields):
    return AnalyzeRequest.from_message({"type": "analyze", **fields}, MAX)


def test_defaults_by_media():
    assert req(media="image", size=10).tasks == ["smoke", "fauna"]
    assert req(media="audio", size=10).tasks == ["sound"]


def test_generated_id_and_explicit_id():
    assert len(req(media="image", size=10).id) == 32
    assert req(id=42, media="image", size=10).id == "42"


def test_full_request():
    r = req(id="a", media="image", size=10, tasks=["fauna", "fauna"], source="CAM-02",
            author="Marie Durand", lat=47.6, lon=6.8, heading=270)
    assert r.tasks == ["fauna"] and r.source == "CAM-02" and r.heading == 270.0


@pytest.mark.parametrize("fields, code", [
    ({"media": "video", "size": 10}, "bad_field"),
    ({"media": "image"}, "bad_field"),
    ({"media": "image", "size": 0}, "bad_field"),
    ({"media": "image", "size": True}, "bad_field"),
    ({"media": "image", "size": MAX + 1}, "too_large"),
    ({"media": "image", "size": 10, "tasks": ["sound"]}, "bad_task"),
    ({"media": "image", "size": 10, "tasks": []}, "bad_field"),
    ({"media": "image", "size": 10, "lat": 47.0}, "bad_field"),
    ({"media": "image", "size": 10, "lat": 91, "lon": 0}, "bad_field"),
    ({"media": "image", "size": 10, "source": "x" * 65}, "bad_field"),
    ({"media": "image", "size": 10, "taken_at": "hier"}, "bad_field"),
])
def test_invalid_requests(fields, code):
    with pytest.raises(ProtocolError) as exc:
        req(**fields)
    assert exc.value.code == code


def test_taken_at_with_timezone_becomes_local_naive():
    r = req(media="image", size=10, taken_at="2026-07-01T12:00:00Z")
    expected = datetime(2026, 7, 1, 12, tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    assert r.taken_at == expected and r.taken_at.tzinfo is None


@pytest.mark.parametrize("text", ["{", "[1, 2]", '{"no_type": 1}'])
def test_parse_json_errors(text):
    with pytest.raises(ProtocolError):
        parse_json(text)
