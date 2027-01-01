"""Protocole WebSocket entre les clients (application mobile, caméras) et le serveur.

Les messages de contrôle sont des trames texte JSON ; le média lui-même est
envoyé brut dans une trame binaire, juste après la demande d'analyse.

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
from dataclasses import dataclass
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
        answer = {"type": "error", "code": self.code, "message": self.message}
        if self.request_id is not None:
            answer["id"] = self.request_id
        return answer


def parse_json(text: str) -> dict[str, Any]:
    try:
        message = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProtocolError("bad_json", f"JSON invalide: {error.msg}") from error
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise ProtocolError("bad_message", "un message doit être un objet JSON avec un champ 'type'")
    return message


def _text(message: dict, name: str, request_id: str | None, required: bool = False) -> str | None:
    value = message.get(name)
    if value is None:
        if required:
            raise ProtocolError("missing_field", f"champ '{name}' obligatoire", request_id)
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_FIELD:
        raise ProtocolError("bad_field", f"'{name}' doit être un texte de 1 à {MAX_TEXT_FIELD} caractères",
                            request_id)
    return value.strip()


def _number(message: dict, name: str, request_id: str | None, low: float, high: float) -> float | None:
    value = message.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (low <= value <= high):
        raise ProtocolError("bad_field", f"'{name}' doit être un nombre entre {low} et {high}", request_id)
    return float(value)


def _datetime(message: dict, name: str, request_id: str | None) -> datetime | None:
    value = message.get(name)
    if value is None:
        return None
    try:
        date = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as error:
        raise ProtocolError("bad_field", f"'{name}' doit être une date ISO 8601", request_id) from error
    if date.tzinfo is not None:
        # le serveur central stocke des dates locales (LocalDateTime)
        date = date.astimezone().replace(tzinfo=None)
    return date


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

    @classmethod
    def from_message(cls, message: dict[str, Any], max_bytes: int) -> "AnalyzeRequest":
        request_id = message.get("id")
        if request_id is None:
            request_id = uuid.uuid4().hex
        elif not isinstance(request_id, (str, int)) or len(str(request_id)) > MAX_TEXT_FIELD:
            raise ProtocolError("bad_field", "'id' doit être un texte court ou un entier")
        request_id = str(request_id)

        media = message.get("media")
        if media not in DEFAULT_TASKS:
            raise ProtocolError("bad_field", f"'media' doit valoir {' ou '.join(DEFAULT_TASKS)}", request_id)

        size = message.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ProtocolError("bad_field", "'size' (taille du média en octets) est obligatoire", request_id)
        if size > max_bytes:
            raise ProtocolError("too_large", f"média trop gros ({size} > {max_bytes} octets)", request_id)

        tasks = message.get("tasks")
        if tasks is None:
            tasks = list(DEFAULT_TASKS[media])
        else:
            if not isinstance(tasks, list) or not tasks or not all(isinstance(task, str) for task in tasks):
                raise ProtocolError("bad_field", "'tasks' doit être une liste non vide de tâches", request_id)
            for task in tasks:
                if TASK_MEDIA.get(task) != media:
                    raise ProtocolError("bad_task", f"la tâche '{task}' ne s'applique pas à un média '{media}'",
                                        request_id)
            tasks = list(dict.fromkeys(tasks))  # sans doublon, ordre conservé

        if (message.get("lat") is None) != (message.get("lon") is None):
            raise ProtocolError("bad_field", "'lat' et 'lon' vont ensemble", request_id)

        return cls(
            id=request_id,
            media=media,
            size=size,
            tasks=tasks,
            source=_text(message, "source", request_id),
            author=_text(message, "author", request_id),
            lat=_number(message, "lat", request_id, -90, 90),
            lon=_number(message, "lon", request_id, -180, 180),
            heading=_number(message, "heading", request_id, 0, 360),
            taken_at=_datetime(message, "taken_at", request_id),
        )
