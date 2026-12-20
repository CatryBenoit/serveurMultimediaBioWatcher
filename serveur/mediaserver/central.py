"""Client TCP vers le serveur de centralisation Java (TCP-Server-BioWatcher).

Protocole (une ligne par requête, une ligne de réponse "OK ..." ou "ERR ...") :

    STOREANALYSIS <type> <date yyyy-MM-ddTHH:mm:ss> <valeur>

Contraintes imposées par le serveur Java :
- les champs sont séparés par des espaces : aucun champ ne doit en contenir ;
- une ligne vide ferme la connexion côté serveur : on n'en envoie jamais ;
- une date mal formée fait planter le thread Java (LocalDateTime.parse) : on
  la génère toujours nous-mêmes ;
- le serveur d'analyse n'envoie pas de clé de module, il n'est donc jamais
  déconnecté pour inactivité : on garde une connexion ouverte en permanence.

Les résultats passent par une file d'attente : si le serveur central est
arrêté, ils sont conservés (dans la limite de `queue_size`) et renvoyés à la
reconnexion. Les mobiles ne sont jamais bloqués par le serveur central.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

log = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")
_TYPE_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

RESPONSE_TIMEOUT = 10.0
RECONNECT_MIN, RECONNECT_MAX = 1.0, 30.0


def format_date(dt: datetime) -> str:
    """Format attendu par LocalDateTime.parse côté Java : 2026-11-04T19:51:27."""
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _no_spaces(value: Any) -> Any:
    if isinstance(value, str):
        return _WHITESPACE.sub("_", value.strip())
    if isinstance(value, dict):
        return {k: _no_spaces(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_no_spaces(v) for v in value]
    return value


def encode_value(payload: dict[str, Any]) -> str:
    """Valeur = JSON compact, ASCII, sans aucun espace (les espaces des textes deviennent '_')."""
    text = json.dumps(_no_spaces(payload), separators=(",", ":"), ensure_ascii=True)
    assert not _WHITESPACE.search(text)
    return text


def build_store_analysis(analysis_type: str, date: datetime, payload: dict[str, Any]) -> str:
    if not _TYPE_RE.match(analysis_type):
        raise ValueError(f"type d'analyse invalide: {analysis_type!r}")
    return f"STOREANALYSIS {analysis_type} {format_date(date)} {encode_value(payload)}"


@dataclass
class Pending:
    line: str
    attempts: int = 0


class CentralClient:
    def __init__(self, host: str, port: int, queue_size: int = 1000, enabled: bool = True):
        self.host = host
        self.port = port
        self.enabled = enabled
        self.queue: asyncio.Queue[Pending] = asyncio.Queue(maxsize=queue_size)
        self.connected = False
        self.sent = 0
        self.rejected = 0
        self.dropped = 0
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._task: asyncio.Task | None = None
        self._in_flight = False

    # ------------------------------------------------------------------ API

    def submit(self, analysis_type: str, date: datetime, payload: dict[str, Any]) -> bool:
        """Met un résultat en file d'envoi. Renvoie False s'il a dû être abandonné."""
        if not self.enabled:
            return False
        line = build_store_analysis(analysis_type, date, payload)
        if self.queue.full():
            # on garde les plus récents : le plus ancien est perdu
            self.queue.get_nowait()
            self.dropped += 1
            log.error("file vers le serveur central pleine, un résultat ancien est perdu")
        self.queue.put_nowait(Pending(line))
        return True

    async def start(self) -> None:
        if self.enabled and self._task is None:
            self._task = asyncio.create_task(self._run(), name="central-client")

    async def stop(self, flush_timeout: float = 5.0) -> None:
        if self._task is None:
            return
        # laisse une chance de vider la file avant l'arrêt
        try:
            await asyncio.wait_for(self._wait_empty(), flush_timeout)
        except asyncio.TimeoutError:
            log.warning("%d résultat(s) non envoyés au serveur central à l'arrêt", self.queue.qsize())
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        await self._close()

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "connected": self.connected,
            "queued": self.queue.qsize(),
            "sent": self.sent,
            "rejected": self.rejected,
            "dropped": self.dropped,
        }

    # ------------------------------------------------------------ interne

    async def _wait_empty(self) -> None:
        while not self.queue.empty() or self._in_flight:
            await asyncio.sleep(0.05)

    async def _connect(self) -> None:
        delay = RECONNECT_MIN
        while True:
            try:
                self._reader, self._writer = await asyncio.wait_for(
                    asyncio.open_connection(self.host, self.port), RESPONSE_TIMEOUT
                )
                self.connected = True
                log.info("connecté au serveur central %s:%d", self.host, self.port)
                return
            except (OSError, asyncio.TimeoutError) as exc:
                self.connected = False
                log.warning("serveur central %s:%d injoignable (%s), nouvel essai dans %.0f s",
                            self.host, self.port, exc, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, RECONNECT_MAX)

    async def _close(self) -> None:
        self.connected = False
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except OSError:
                pass
        self._reader = self._writer = None

    async def _send(self, line: str) -> str:
        assert self._writer is not None and self._reader is not None
        self._writer.write((line + "\n").encode("ascii"))
        await self._writer.drain()
        raw = await asyncio.wait_for(self._reader.readline(), RESPONSE_TIMEOUT)
        if not raw:
            raise ConnectionError("connexion fermée par le serveur central")
        return raw.decode("utf-8", errors="replace").strip()

    async def _run(self) -> None:
        while True:
            item = await self.queue.get()
            self._in_flight = True
            try:
                while True:
                    if not self.connected:
                        await self._connect()
                    try:
                        answer = await self._send(item.line)
                        break
                    except (OSError, ConnectionError, asyncio.TimeoutError) as exc:
                        # la ligne n'a peut-être pas été reçue : on se reconnecte et on la renvoie
                        item.attempts += 1
                        log.warning("échec d'envoi au serveur central (%s), reconnexion", exc)
                        await self._close()
                if answer.startswith("OK"):
                    self.sent += 1
                    log.debug("central <- %s : %s", item.line[:80], answer)
                else:
                    # refus du serveur (paramètres invalides...) : renvoyer ne servirait à rien
                    self.rejected += 1
                    log.error("le serveur central refuse [%s] : %s", item.line, answer)
            finally:
                self._in_flight = False
                self.queue.task_done()
