"""Le « monde » d'un scénario : vrai serveur multimédia, faux serveur central, clients WebSocket.

Seuls les modèles d'IA et le serveur central sont remplacés par des faux : on
choisit la réponse du modèle (« chevreuil à 92 % ») pour tester ce que fait le
serveur, pas la qualité de la reconnaissance (voir training/evaluate.py).
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from websockets.asyncio.client import connect

from mediaserver.central import CentralClient
from mediaserver.config import TASK_MEDIA, TASKS, Config
from mediaserver.models import BACKGROUND, DEMO_LABELS, ModelMeta
from mediaserver.server import MediaServer

from ..conftest import FakeCentral, make_wav

JETON = "jeton-de-test"
DATE_PRISE_DE_VUE = "2026-11-04T19:51:27"
POSITION = {"lat": 47.6431, "lon": 6.8627}
ROUGE, VERT = (255, 0, 0), (0, 255, 0)


# noms des scénarios qui ne suivent pas la règle générale -> classe du modèle
CLASSES = {"tronçonneuse": "tronconneuse", "moteur de véhicule": "moteur"}


def etiquette(nom: str) -> str:
    """« coup de feu » dans les scénarios, « coup_de_feu » dans les modèles."""
    return CLASSES.get(nom, nom.replace(" ", "_"))


def verifier(obtenu, attendu) -> None:
    """behave n'affiche pas les valeurs d'un `assert` : on les met dans le message."""
    assert obtenu == attendu, f"obtenu : {obtenu!r}, attendu : {attendu!r}"


def photo(couleur=ROUGE) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), couleur).save(buf, "JPEG")
    return buf.getvalue()


def son() -> bytes:
    return make_wav(seconds=2.0)


class FauxModele:
    """Modèle dont le scénario choisit la réponse. Par défaut : rien à signaler."""

    demo = False

    def __init__(self, tache: str):
        self.meta = ModelMeta(task=tache, kind=TASK_MEDIA[tache], labels=list(DEMO_LABELS[tache]), version="test")
        self.reponse = (BACKGROUND, 1.0)
        # canal de couleur dominant (0 = rouge, 1 = vert) -> réponse propre à cette photo
        self.par_couleur: dict[int, tuple[str, float]] = {}
        self.barriere: threading.Barrier | None = None
        self.appels = 0

    def reconnait(self, nom: str, pourcent: float) -> None:
        self.reponse = (etiquette(nom), pourcent / 100)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        self.appels += 1
        if self.barriere is not None:
            self.barriere.wait(timeout=5)  # échoue si les analyses ne se chevauchent pas
        lignes = []
        for element in batch:
            nom, confiance = self.reponse
            if self.par_couleur:
                nom, confiance = self.par_couleur[int(element.mean(axis=(1, 2)).argmax())]
            scores = np.zeros(len(self.meta.labels))
            scores[self.meta.labels.index(BACKGROUND)] = 1 - confiance
            scores[self.meta.labels.index(nom)] = confiance
            lignes.append(scores)
        return np.asarray(lignes)


class Monde:
    def __init__(self, dossier: Path):
        self.boucle = asyncio.new_event_loop()
        self.stockage = dossier / "storage"
        self.modeles = {t: FauxModele(t) for t in TASKS}
        self.central = FakeCentral()
        self.port_central = self.attendre(self.central.start())
        self.serveur = MediaServer(
            Config(host="127.0.0.1", port=0, storage_dir=self.stockage, central_port=self.port_central),
            self.modeles,
            CentralClient("127.0.0.1", self.port_central),
        )
        self.attendre(self.serveur.start())
        self.clients: dict[str, object] = {}
        self.media: tuple[str, bytes, dict] | None = None
        self.annonce: int | None = None
        self._reponse: dict | None = None

    def attendre(self, coroutine, delai: float = 15.0):
        async def _limite():
            return await asyncio.wait_for(coroutine, delai)
        return self.boucle.run_until_complete(_limite())

    def fermer(self) -> None:
        for ws in self.clients.values():
            self.attendre(ws.close())
        self.attendre(self.serveur.stop())
        self.attendre(self.central.stop())
        self.boucle.close()

    # ------------------------------------------------------------- clients

    async def _ouvrir(self, jeton: str | None):
        ws = await connect(f"ws://127.0.0.1:{self.serveur.port}", max_size=None)
        await ws.send(json.dumps({"type": "hello", "client": "acceptation", "token": jeton}))
        return ws, json.loads(await ws.recv())

    def ouvrir(self, jeton: str | None = None):
        return self.attendre(self._ouvrir(jeton))

    def client(self, nom: str):
        """Connexion du garde ou de l'appareil `nom`, gardée ouverte pendant tout le scénario."""
        if nom not in self.clients:
            ws, accueil = self.ouvrir()
            assert accueil["type"] == "welcome", accueil
            self.clients[nom] = ws
        return self.clients[nom]

    @staticmethod
    async def analyser(ws, genre: str, donnees: bytes, annonce: int | None = None, **champs) -> dict:
        taille = len(donnees) if annonce is None else annonce
        await ws.send(json.dumps({"type": "analyze", "media": genre, "size": taille, **champs}))
        if donnees:
            await ws.send(donnees)
        return json.loads(await ws.recv())

    # -------------------------------------------------------------- envois

    def preparer(self, expediteur: str, genre: str, donnees: bytes, annonce: int | None = None, **champs) -> None:
        """Prépare l'envoi. Il part au premier « Alors » : les scénarios décrivent souvent
        la réponse du modèle après l'envoi de la photo."""
        self.media = (genre, donnees, {"taken_at": DATE_PRISE_DE_VUE, **champs})
        self.annonce = annonce
        self.expediteur = expediteur
        self._reponse = None

    @property
    def reponse(self) -> dict:
        """Ce que le téléphone ou la caméra reçoit du serveur."""
        if self._reponse is None:
            assert self.media is not None, "aucun média envoyé dans ce scénario"
            genre, donnees, champs = self.media
            self._reponse = self.attendre(
                self.analyser(self.client(self.expediteur), genre, donnees, self.annonce, **champs))
        return self._reponse

    def resultat(self, tache: str) -> dict:
        assert self.reponse["type"] == "result", self.reponse
        return next(r for r in self.reponse["results"] if r["task"] == tache)

    # -------------------------------------------------------- vérifications

    def enregistrements(self, nombre: int) -> list[dict]:
        """Détections reçues par le serveur central, qui les enregistre en base. Exactement `nombre`."""
        self.reponse  # l'envoi doit avoir eu lieu
        if nombre:
            self.attendre(self.central.wait_lines(nombre, timeout=10))
        self.attendre(asyncio.sleep(0.2))  # laisse le temps à un éventuel envoi en trop d'arriver
        assert len(self.central.lines) == nombre, self.central.lines
        recus = []
        for ligne in self.central.lines:
            commande, tache, date, valeur = ligne.split(" ")
            assert commande == "STOREANALYSIS"
            recus.append({"tache": tache, "date": date, **json.loads(valeur)})
        return recus

    def fichiers_conserves(self) -> list[Path]:
        return [f for f in self.stockage.rglob("*") if f.is_file()]

    def verifier_media_conserve(self, enregistrement: dict) -> None:
        assert self.media is not None
        assert (self.stockage / enregistrement["media"]).read_bytes() == self.media[1]
