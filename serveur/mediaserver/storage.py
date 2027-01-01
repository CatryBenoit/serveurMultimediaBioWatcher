"""Conservation des médias pour lesquels quelque chose a été détecté.

Une image sans animal ni fumée n'est pas gardée (scénario « image déclenchée
par le vent »). Les autres sont rangées par date ; le chemin relatif est
transmis au serveur central dans le résultat d'analyse, pour que le tableau
de bord puisse afficher l'image ou faire écouter l'extrait (dossier partagé
avec l'API via un volume Docker).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "BMP": "bmp", "WAV": "wav"}


class MediaStorage:
    def __init__(self, root: Path):
        self.root = root

    def save(self, data: bytes, media_format: str, when: datetime | None = None) -> str:
        when = when or datetime.now()
        extension = EXTENSIONS.get(media_format.upper(), "bin")
        relative_path = Path(f"{when:%Y}") / f"{when:%m}" / f"{when:%d}" / f"{uuid.uuid4().hex}.{extension}"
        return self._write(relative_path, data)

    def save_annotated(self, original: str, jpeg: bytes) -> str:
        """Copie annotée rangée à côté de l'original : 2026/12/27/<id>.jpg -> 2026/12/27/<id>.annotated.jpg."""
        relative_path = Path(original).with_suffix(".annotated.jpg")
        return self._write(relative_path, jpeg)

    def _write(self, relative_path: Path, data: bytes) -> str:
        """Écrit puis renomme : pas de fichier à moitié écrit visible par l'API."""
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".part")
        temporary_path.write_bytes(data)
        temporary_path.replace(path)
        return relative_path.as_posix()
