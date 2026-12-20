"""Protocole WebSocket entre les clients (application mobile, caméras) et le serveur.

Les messages de contrôle sont des trames texte JSON ; le média lui-même est
envoyé brut dans une trame binaire, juste après la demande d'analyse (pas de
base64 : une photo de 3 Mo reste 3 Mo).

    client -> {"type": "hello", "client": "android", "token": "..."}
    serveur <- {"type": "welcome", "tasks": {...}, "max_bytes": ...}

    client -> {"type": "analyze", "id": "42", "media": "image", "size": 183422,
               "source": "CAM-02", "lat": 47.64, "lon": 6.86, "author": "Marie Durand"}
    client -> <trame binaire de 183422 octets>
    serveur <- {"type": "result", "id": "42", "results": [...], "media_ref": "...", "forwarded": 1}

    client -> {"type": "ping"}        serveur <- {"type": "pong"}

En cas de problème : {"type": "error", "id": ..., "code": "...", "message": "..."}.
Voir PROTOCOLE.md pour le détail des champs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .config import DEFAULT_TASKS, TASK_MEDIA

PROTOCOL_VERSION = 1
MAX_TEXT_FIELD = 64


class ProtocolError(Exception):
    def __init__(self, code: str, message: str, request_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.request_id = request_id

    def to_message(self) -> dict[str, Any]:
        msg = {"type": "error", "code": self.code, "message": self.message}
        if self.request_id is not None:
            msg["id"] = self.request_id
        return msg


def parse_json(text: str) -> dict[str, Any]:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError("bad_json", f"JSON invalide: {exc.msg}") from exc
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        raise ProtocolError("bad_message", "un message doit être un objet JSON avec un champ 'type'")
    return msg


def _text(msg: dict, name: str, rid: str | None, required: bool = False) -> str | None:
    value = msg.get(name)
    if value is None:
        if required:
            raise ProtocolError("missing_field", f"champ '{name}' obligatoire", rid)
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_FIELD:
        raise ProtocolError("bad_field", f"'{name}' doit être un texte de 1 à {MAX_TEXT_FIELD} caractères", rid)
    return value.strip()


def _number(msg: dict, name: str, rid: str | None, low: float, high: float) -> float | None:
    value = msg.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (low <= value <= high):
        raise ProtocolError("bad_field", f"'{name}' doit être un nombre entre {low} et {high}", rid)
    return float(value)


def _datetime(msg: dict, name: str, rid: str | None) -> datetime | None:
    value = msg.get(name)
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProtocolError("bad_field", f"'{name}' doit être une date ISO 8601", rid) from exc
    if dt.tzinfo is not None:
        # le serveur central stocke des dates locales (LocalDateTime)
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


@dataclass
class AnalyzeRequest:
    id: str
    media: str
    size: int
    tasks: list[str]
    source: str | None = None
    author: str | None = None
    lat: float | None = None
    lon: float | None = None
    heading: float | None = None
    taken_at: datetime | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_message(cls, msg: dict[str, Any], max_bytes: int) -> "AnalyzeRequest":
        rid = msg.get("id")
        if rid is None:
            rid = uuid.uuid4().hex
        elif not isinstance(rid, (str, int)) or len(str(rid)) > MAX_TEXT_FIELD:
            raise ProtocolError("bad_field", "'id' doit être un texte court ou un entier")
        rid = str(rid)

        media = msg.get("media")
        if media not in DEFAULT_TASKS:
            raise ProtocolError("bad_field", f"'media' doit valoir {' ou '.join(DEFAULT_TASKS)}", rid)

        size = msg.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ProtocolError("bad_field", "'size' (taille du média en octets) est obligatoire", rid)
        if size > max_bytes:
            raise ProtocolError("too_large", f"média trop gros ({size} > {max_bytes} octets)", rid)

        tasks = msg.get("tasks")
        if tasks is None:
            tasks = list(DEFAULT_TASKS[media])
        else:
            if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) for t in tasks):
                raise ProtocolError("bad_field", "'tasks' doit être une liste non vide de tâches", rid)
            for t in tasks:
                if TASK_MEDIA.get(t) != media:
                    raise ProtocolError("bad_task", f"la tâche '{t}' ne s'applique pas à un média '{media}'", rid)
            tasks = list(dict.fromkeys(tasks))  # sans doublon, ordre conservé

        if (msg.get("lat") is None) != (msg.get("lon") is None):
            raise ProtocolError("bad_field", "'lat' et 'lon' vont ensemble", rid)

        return cls(
            id=rid,
            media=media,
            size=size,
            tasks=tasks,
            source=_text(msg, "source", rid),
            author=_text(msg, "author", rid),
            lat=_number(msg, "lat", rid, -90, 90),
            lon=_number(msg, "lon", rid, -180, 180),
            heading=_number(msg, "heading", rid, 0, 360),
            taken_at=_datetime(msg, "taken_at", rid),
        )
