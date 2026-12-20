"""Client de test : simule l'application mobile ou une caméra.

    python tools/client.py photo.jpg --source CAM-02 --lat 47.64 --lon 6.86
    python tools/client.py extrait.wav --source MIC-03
    python tools/client.py photo.jpg --tasks fauna --author "Marie Durand"

Le type de média est déduit de l'extension (.wav = son, le reste = image).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from websockets.sync.client import connect


def main() -> int:
    p = argparse.ArgumentParser(description="Envoie des médias au serveur multimédia BioWatcher")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--token", default="")
    p.add_argument("--tasks", help="liste séparée par des virgules (smoke,fauna,sound)")
    p.add_argument("--source")
    p.add_argument("--author")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--heading", type=float, help="direction de visée de la caméra, en degrés")
    args = p.parse_args()

    with connect(args.url, max_size=None) as ws:
        ws.send(json.dumps({"type": "hello", "client": "tools/client.py", "token": args.token}))
        welcome = json.loads(ws.recv())
        if welcome.get("type") != "welcome":
            print(json.dumps(welcome, indent=2, ensure_ascii=False))
            return 1
        tasks = {t: ("démo" if v.get("demo") else "ok") if v["available"] else "indisponible"
                 for t, v in welcome["tasks"].items()}
        print(f"connecté à {welcome['server']} {welcome['version']} - tâches : {tasks}")

        for i, path in enumerate(args.files, 1):
            data = path.read_bytes()
            request = {
                "type": "analyze",
                "id": f"{i}-{path.name}",
                "media": "audio" if path.suffix.lower() == ".wav" else "image",
                "size": len(data),
            }
            if args.tasks:
                request["tasks"] = args.tasks.split(",")
            for key in ("source", "author", "lat", "lon", "heading"):
                if getattr(args, key) is not None:
                    request[key] = getattr(args, key)
            ws.send(json.dumps(request))
            ws.send(data)
            print(json.dumps(json.loads(ws.recv()), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
