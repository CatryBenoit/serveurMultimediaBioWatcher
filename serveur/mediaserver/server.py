"""Serveur WebSocket : reçoit les médias, lance les analyses, renvoie les résultats.

Chaque client est servi par sa propre coroutine ; les calculs (décodage,
modèles) tournent dans des threads pour ne jamais bloquer les autres clients.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from . import __version__
from .analysis import STATUS_NOTHING, decode, run_task
from .central import CentralClient
from .config import TASKS, Config
from .models import Classifier
from .preprocess import MediaError
from .protocol import PROTOCOL_VERSION, AnalyzeRequest, ProtocolError, parse_json
from .storage import MediaStorage

log = logging.getLogger(__name__)

# délai maximal entre la demande d'analyse et la trame binaire du média
MEDIA_TIMEOUT = 30.0
# délai pour envoyer le "hello" après l'ouverture de la connexion
HELLO_TIMEOUT = 15.0


class MediaServer:
    def __init__(self, config: Config, models: dict[str, Classifier], central: CentralClient):
        self.config = config
        self.models = models
        self.central = central
        self.storage = MediaStorage(config.storage_dir)
        self._server = None
        self.clients = 0

    # ------------------------------------------------------------ cycle de vie

    async def start(self) -> None:
        await self.central.start()
        self._server = await serve(
            self._handle,
            self.config.host,
            self.config.port,
            max_size=self.config.max_media_bytes + 64 * 1024,
        )
        log.info("serveur multimédia à l'écoute sur ws://%s:%d", self.config.host, self.port)

    @property
    def port(self) -> int:
        """Port réellement utilisé (utile quand on demande le port 0 dans les tests)."""
        if self._server is None:
            return self.config.port
        return self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self.central.stop()

    # ---------------------------------------------------------------- messages

    def welcome(self) -> dict[str, Any]:
        return {
            "type": "welcome",
            "server": "biowatcher-media",
            "version": __version__,
            "protocol": PROTOCOL_VERSION,
            "tasks": {
                t: (
                    {"available": True, "demo": m.demo, "model_version": m.meta.version, "labels": m.meta.labels}
                    if (m := self.models.get(t)) is not None
                    else {"available": False}
                )
                for t in TASKS
            },
            "max_bytes": self.config.max_media_bytes,
        }

    def status(self) -> dict[str, Any]:
        return {"type": "status", "clients": self.clients, "central": self.central.status()}

    async def _send(self, ws: ServerConnection, msg: dict[str, Any]) -> None:
        await ws.send(json.dumps(msg, ensure_ascii=False))

    async def _handle(self, ws: ServerConnection) -> None:
        peer = ws.remote_address
        self.clients += 1
        log.info("client connecté : %s", peer)
        try:
            if not await self._handshake(ws):
                return
            while True:
                frame = await ws.recv()
                try:
                    if isinstance(frame, bytes):
                        raise ProtocolError("unexpected_binary", "trame binaire reçue sans demande 'analyze' avant")
                    msg = parse_json(frame)
                    kind = msg["type"]
                    if kind == "analyze":
                        await self._send(ws, await self._analyze(ws, msg))
                    elif kind == "ping":
                        await self._send(ws, {"type": "pong"})
                    elif kind == "status":
                        await self._send(ws, self.status())
                    elif kind == "hello":
                        await self._send(ws, self.welcome())
                    else:
                        raise ProtocolError("unknown_type", f"type de message inconnu: {kind}")
                except ProtocolError as err:
                    log.info("%s : %s (%s)", peer, err.code, err.message)
                    await self._send(ws, err.to_message())
        except ConnectionClosed:
            pass
        finally:
            self.clients -= 1
            log.info("client déconnecté : %s", peer)

    async def _handshake(self, ws: ServerConnection) -> bool:
        try:
            frame = await asyncio.wait_for(ws.recv(), HELLO_TIMEOUT)
            if isinstance(frame, bytes):
                raise ProtocolError("hello_required", "le premier message doit être 'hello'")
            msg = parse_json(frame)
            if msg["type"] != "hello":
                raise ProtocolError("hello_required", "le premier message doit être 'hello'")
            if self.config.token and msg.get("token") != self.config.token:
                raise ProtocolError("unauthorized", "jeton invalide")
        except asyncio.TimeoutError:
            await ws.close(code=1008, reason="hello attendu")
            return False
        except ProtocolError as err:
            await self._send(ws, err.to_message())
            await ws.close(code=1008, reason=err.code)
            return False
        log.info("%s identifié comme %s", ws.remote_address, str(msg.get("client", "?"))[:64])
        await self._send(ws, self.welcome())
        return True

    # ----------------------------------------------------------------- analyse

    async def _analyze(self, ws: ServerConnection, msg: dict[str, Any]) -> dict[str, Any]:
        req = AnalyzeRequest.from_message(msg, self.config.max_media_bytes)

        try:
            data = await asyncio.wait_for(ws.recv(), MEDIA_TIMEOUT)
        except asyncio.TimeoutError:
            raise ProtocolError("media_timeout", "trame binaire du média non reçue à temps", req.id)
        if not isinstance(data, bytes):
            raise ProtocolError("media_expected", "une trame binaire était attendue après 'analyze'", req.id)
        if len(data) != req.size:
            raise ProtocolError("size_mismatch", f"{len(data)} octets reçus, {req.size} annoncés", req.id)

        try:
            media = await asyncio.to_thread(decode, req.media, data)
        except MediaError as exc:
            raise ProtocolError("bad_media", str(exc), req.id) from exc

        results = []
        for task in req.tasks:
            model = self.models.get(task)
            if model is None:
                results.append({"task": task, "status": "unavailable"})
                continue
            res = await asyncio.to_thread(run_task, task, model, media, self.config.thresholds[task])
            results.append(res.to_dict())

        found = [r for r in results if r["status"] not in (STATUS_NOTHING, "unavailable")]
        when = req.taken_at or datetime.now()

        media_ref = None
        if found:
            media_ref = await asyncio.to_thread(self.storage.save, data, self._format_of(req.media, data), when)

        forwarded = 0
        for r in found:
            payload = {
                "label": r["label"],
                "confidence": r["confidence"],
                "status": r["status"],
                "source": req.source,
                "author": req.author,
                "lat": req.lat,
                "lon": req.lon,
                "heading": req.heading,
                "offset": r.get("offset_seconds"),
                "media": media_ref,
                "request": req.id,
                "model": r["model_version"],
                "demo": r["demo"] or None,
            }
            payload = {k: v for k, v in payload.items() if v is not None}
            if self.central.submit(r["task"], when, payload):
                forwarded += 1

        log.info("analyse %s (%s, %d octets) -> %s", req.id, req.media, req.size,
                 ", ".join(f"{r['task']}={r.get('label') or r['status']}" for r in results))
        return {
            "type": "result",
            "id": req.id,
            "results": results,
            "media_ref": media_ref,
            "forwarded": forwarded,
        }

    @staticmethod
    def _format_of(kind: str, data: bytes) -> str:
        if kind == "audio":
            return "WAV"
        if data[:3] == b"\xff\xd8\xff":
            return "JPEG"
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "PNG"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "WEBP"
        if data[:2] == b"BM":
            return "BMP"
        return "BIN"
