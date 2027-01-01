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
from .analysis import STATUS_NOTHING, DecodedMedia, decode, person_result, run_task
from .annotate import Found, annotated_jpeg
from .central import CentralClient
from .config import HUMAN_TASK, TASKS, Config
from .models import Classifier, RegionalModels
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
            "tasks": {task: self._task_info(self.models.get(task)) for task in TASKS},
            "max_bytes": self.config.max_media_bytes,
        }

    @staticmethod
    def _task_info(model: Classifier | None) -> dict[str, Any]:
        def info(task_model: Classifier) -> dict[str, Any]:
            meta = task_model.meta
            return {"demo": task_model.demo, "model_version": meta.version, "labels": meta.labels}

        if model is None:
            return {"available": False}
        if not isinstance(model, RegionalModels):
            return {"available": True, **info(model)}
        # modèle par défaut (sans position ou hors des régions) + un modèle par région
        default = {"available": True, **info(model.default)} if model.default is not None else {"available": False}
        default["regions"] = {region.name: {**region.to_dict(), **info(task_model)}
                              for region, task_model in model.regional}
        return default

    def status(self) -> dict[str, Any]:
        return {"type": "status", "clients": self.clients, "central": self.central.status()}

    async def _send(self, websocket: ServerConnection, message: dict[str, Any]) -> None:
        await websocket.send(json.dumps(message, ensure_ascii=False))

    async def _handle(self, websocket: ServerConnection) -> None:
        client_address = websocket.remote_address
        self.clients += 1
        log.info("client connecté : %s", client_address)
        try:
            if not await self._handshake(websocket):
                return
            while True:
                frame = await websocket.recv()
                try:
                    answer = await self._answer(websocket, frame)
                except ProtocolError as error:
                    log.info("%s : %s (%s)", client_address, error.code, error.message)
                    answer = error.to_message()
                await self._send(websocket, answer)
        except ConnectionClosed:
            pass
        finally:
            self.clients -= 1
            log.info("client déconnecté : %s", client_address)

    async def _answer(self, websocket: ServerConnection, frame: str | bytes) -> dict[str, Any]:
        """Réponse à un message du client ; ProtocolError si le message est invalide."""
        if isinstance(frame, bytes):
            raise ProtocolError("unexpected_binary", "trame binaire reçue sans demande 'analyze' avant")
        message = parse_json(frame)
        kind = message["type"]
        if kind == "analyze":
            return await self._analyze(websocket, message)
        if kind == "ping":
            return {"type": "pong"}
        if kind == "status":
            return self.status()
        if kind == "hello":
            return self.welcome()
        raise ProtocolError("unknown_type", f"type de message inconnu: {kind}")

    async def _handshake(self, websocket: ServerConnection) -> bool:
        try:
            frame = await asyncio.wait_for(websocket.recv(), HELLO_TIMEOUT)
            if isinstance(frame, bytes):
                raise ProtocolError("hello_required", "le premier message doit être 'hello'")
            message = parse_json(frame)
            if message["type"] != "hello":
                raise ProtocolError("hello_required", "le premier message doit être 'hello'")
            if self.config.token and message.get("token") != self.config.token:
                raise ProtocolError("unauthorized", "jeton invalide")
        except asyncio.TimeoutError:
            await websocket.close(code=1008, reason="hello attendu")
            return False
        except ProtocolError as error:
            await self._send(websocket, error.to_message())
            await websocket.close(code=1008, reason=error.code)
            return False
        log.info("%s identifié comme %s", websocket.remote_address, str(message.get("client", "?"))[:64])
        await self._send(websocket, self.welcome())
        return True

    # ----------------------------------------------------------------- analyse

    async def _analyze(self, websocket: ServerConnection, message: dict[str, Any]) -> dict[str, Any]:
        request = AnalyzeRequest.from_message(message, self.config.max_media_bytes)
        data, media = await self._receive_media(websocket, request)
        results = await self._run_tasks(request, media)

        found = [result for result in results if result["status"] not in (STATUS_NOTHING, "unavailable")]
        when = request.taken_at or datetime.now()
        media_ref, annotated_ref = await self._store(request, data, media, found, when)
        forwarded = self._forward(request, found, when, media_ref, annotated_ref)

        log.info("analyse %s (%s, %d octets) -> %s", request.id, request.media, request.size,
                 ", ".join(f"{result['task']}={result.get('label') or result['status']}" for result in results))
        return {
            "type": "result",
            "id": request.id,
            "results": results,
            "media_ref": media_ref,
            "media_annotated": annotated_ref,
            "forwarded": forwarded,
        }

    async def _receive_media(self, websocket: ServerConnection,
                             request: AnalyzeRequest) -> tuple[bytes, DecodedMedia]:
        """Attend la trame binaire annoncée par `analyze`, la vérifie et la décode."""
        try:
            data = await asyncio.wait_for(websocket.recv(), MEDIA_TIMEOUT)
        except asyncio.TimeoutError:
            raise ProtocolError("media_timeout", "trame binaire du média non reçue à temps", request.id)
        if not isinstance(data, bytes):
            raise ProtocolError("media_expected", "une trame binaire était attendue après 'analyze'", request.id)
        if len(data) != request.size:
            raise ProtocolError("size_mismatch", f"{len(data)} octets reçus, {request.size} annoncés", request.id)
        try:
            return data, await asyncio.to_thread(decode, request.media, data)
        except MediaError as error:
            raise ProtocolError("bad_media", str(error), request.id) from error

    async def _run_tasks(self, request: AnalyzeRequest, media: DecodedMedia) -> list[dict[str, Any]]:
        """Passe le média dans le modèle de chaque tâche demandée."""
        results = []
        for task in request.tasks:
            model = self.models.get(task)
            if isinstance(model, RegionalModels):  # faune : DeepFaune en métropole, SpeciesNet en Guyane
                model = model.select(request.lat, request.lon)
            if model is None:
                results.append({"task": task, "status": "unavailable"})
                continue
            result = await asyncio.to_thread(run_task, task, model, media, self.config.thresholds[task])
            results.append(result.to_dict())
            if self.config.detect_humans:
                person = person_result(result, self.config.thresholds[HUMAN_TASK])
                if person is not None:
                    results.append(person.to_dict())
        return results

    async def _store(self, request: AnalyzeRequest, data: bytes, media: DecodedMedia, found: list[dict[str, Any]],
                     when: datetime) -> tuple[str | None, str | None]:
        """Garde le média si quelque chose a été trouvé : (chemin de l'original, chemin de la copie annotée)."""
        if not found:
            return None, None
        media_ref = await asyncio.to_thread(self.storage.save, data, self._format_of(request.media, data), when)
        annotated_ref = None
        boxes = [Found(result["box"], result["label"], result["confidence"], result["status"])
                 for result in found if result.get("box")]
        if boxes and media.kind == "image" and self.config.annotate:
            annotated_ref = await asyncio.to_thread(self._save_annotated, media_ref, media.image, boxes)
        return media_ref, annotated_ref

    def _forward(self, request: AnalyzeRequest, found: list[dict[str, Any]], when: datetime,
                 media_ref: str | None, annotated_ref: str | None) -> int:
        """Met chaque détection en file pour le serveur central ; renvoie le nombre de résultats acceptés."""
        forwarded = 0
        for result in found:
            payload = {
                "label": result["label"],
                "confidence": result["confidence"],
                "status": result["status"],
                "source": request.source,
                "author": request.author,
                "lat": request.lat,
                "lon": request.lon,
                "heading": request.heading,
                "offset": result.get("offset_seconds"),
                "box": result.get("box"),
                "media": media_ref,
                "media_annotated": annotated_ref,
                "request": request.id,
                "model": result["model_version"],
                "demo": result["demo"] or None,
            }
            payload = {key: value for key, value in payload.items() if value is not None}
            if self.central.submit(result["task"], when, payload):
                forwarded += 1
        return forwarded

    def _save_annotated(self, media_ref: str, image, boxes: list[Found]) -> str | None:
        """Copie annotée ; un échec du dessin ne doit pas faire perdre l'analyse."""
        try:
            return self.storage.save_annotated(media_ref, annotated_jpeg(image, boxes))
        except Exception:  # noqa: BLE001 - on journalise et on continue
            log.exception("copie annotée impossible pour %s", media_ref)
            return None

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
