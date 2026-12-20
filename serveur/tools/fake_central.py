"""Faux serveur de centralisation, pour développer sans lancer Java + Mongo + l'API.

    python tools/fake_central.py 5000

Affiche chaque ligne reçue et répond comme ThreadServer.requestStoreAnalysis :
"OK", ou "ERR invalid number of parameters" si la ligne n'a pas 4 champs.
Une date invalide ferme la connexion, comme le fait le vrai serveur (exception
non rattrapée dans le thread Java).
"""

from __future__ import annotations

import socketserver
import sys
from datetime import datetime


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        print(f"[central] connexion de {self.client_address}", flush=True)
        for raw in self.rfile:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                break
            print(f"[central] reçu: {line}", flush=True)
            parts = line.split(" ")
            if parts[0] != "STOREANALYSIS":
                answer = "ERR unknown command"
            elif len(parts) != 4:
                answer = "ERR invalid number of parameters"
            else:
                try:
                    datetime.strptime(parts[2], "%Y-%m-%dT%H:%M:%S")
                except ValueError:
                    print("[central] date invalide : le vrai serveur planterait ici", flush=True)
                    break
                answer = "OK"
            self.wfile.write((answer + "\n").encode())
        print(f"[central] fin de connexion {self.client_address}", flush=True)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    with Server(("0.0.0.0", port), Handler) as srv:
        print(f"[central] faux serveur de centralisation sur le port {port}", flush=True)
        srv.serve_forever()
