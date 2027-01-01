"""Lancement : python -m mediaserver [--demo] [--port 8765] ...

Les options en ligne de commande remplacent les variables d'environnement
(voir config.py et le README).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from .central import CentralClient
from .config import Config
from .models import load_models
from .server import MediaServer


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mediaserver", description="Serveur d'analyse multimédia BioWatcher")
    parser.add_argument("--host", help="adresse d'écoute WebSocket (défaut 0.0.0.0)")
    parser.add_argument("--port", type=int, help="port WebSocket (défaut 8765)")
    parser.add_argument("--central", metavar="HOTE:PORT", help="serveur de centralisation (défaut 127.0.0.1:5000)")
    parser.add_argument("--no-central", action="store_true", help="ne rien envoyer au serveur de centralisation")
    parser.add_argument("--models", type=Path, help="dossier des modèles (défaut ./models)")
    parser.add_argument("--storage", type=Path, help="dossier de stockage des médias (défaut ./storage)")
    parser.add_argument("--demo", action="store_true", help="faux modèles pour les tâches sans model.onnx")
    parser.add_argument("-v", "--verbose", action="store_true", help="journal détaillé")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    config = Config.from_env()
    if args.host:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    if args.central:
        host, _, port = args.central.rpartition(":")
        config.central_host, config.central_port = host or "127.0.0.1", int(port)
    if args.no_central:
        config.central_enabled = False
    if args.models:
        config.models_dir = args.models
    if args.storage:
        config.storage_dir = args.storage
    if args.demo:
        config.demo = True
    return config


async def run(config: Config) -> None:
    models = load_models(config.models_dir, demo=config.demo)
    if not models:
        logging.warning("aucun modèle chargé : toutes les analyses répondront 'unavailable' "
                        "(entraîner les modèles ou lancer avec --demo)")
    central = CentralClient(config.central_host, config.central_port,
                            config.central_queue_size, config.central_enabled)
    server = MediaServer(config, models, central)
    await server.start()

    stop = asyncio.Event()
    event_loop = asyncio.get_running_loop()
    for signal_number in (signal.SIGINT, signal.SIGTERM):
        try:
            event_loop.add_signal_handler(signal_number, stop.set)
        except NotImplementedError:  # Windows : Ctrl+C lève KeyboardInterrupt
            pass
    try:
        await stop.wait()
    finally:
        logging.info("arrêt du serveur...")
        await server.stop()


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    logging.getLogger("websockets").setLevel(logging.WARNING)
    try:
        asyncio.run(run(build_config(args)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
