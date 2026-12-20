"""Configuration du serveur, lue depuis les variables d'environnement.

Toutes les valeurs ont une valeur par défaut utilisable en développement :
il suffit de lancer `python -m mediaserver` sur la même machine que le
serveur de centralisation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Tâches d'analyse connues. Chaque tâche correspond à un modèle
# (models/<tâche>/model.onnx) et à un "type" envoyé au serveur de centralisation.
TASKS = ("smoke", "fauna", "sound")

# Tâches lancées quand le client ne précise rien, selon le type de média.
DEFAULT_TASKS = {
    "image": ("smoke", "fauna"),
    "audio": ("sound",),
}

# Le type de média attendu par chaque tâche.
TASK_MEDIA = {
    "smoke": "image",
    "fauna": "image",
    "sound": "audio",
}


@dataclass(frozen=True)
class Thresholds:
    """Seuils de confiance d'une tâche.

    - en dessous de `report` : rien n'est signalé (la détection est ignorée) ;
    - entre `report` et `confident` : statut "to_verify" (historique / à valider) ;
    - au-dessus de `confident` : statut "detected" (l'API peut déclencher une alerte).
    """

    report: float
    confident: float


DEFAULT_THRESHOLDS = {
    # fumée à 40 % -> enregistrée dans l'historique, pas d'alerte ; 88 % -> alerte
    "smoke": Thresholds(report=0.30, confident=0.80),
    # lynx à 55 % -> "à vérifier" ; chevreuil à 92 % -> observation
    "fauna": Thresholds(report=0.40, confident=0.70),
    # coup de feu 90 %, tronçonneuse 85 %, moteur 80 % -> détections
    "sound": Thresholds(report=0.40, confident=0.75),
}


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # écoute WebSocket (mobiles, caméras)
    host: str = "0.0.0.0"
    port: int = 8765
    # jeton partagé demandé dans le message "hello" (vide = pas d'authentification)
    token: str = ""
    # taille maximale d'un média reçu
    max_media_bytes: int = 10 * 1024 * 1024

    # serveur de centralisation Java (TCP, protocole ligne par ligne)
    central_host: str = "127.0.0.1"
    central_port: int = 5000
    central_enabled: bool = True
    # nombre de résultats gardés en mémoire si le serveur central est injoignable
    central_queue_size: int = 1000

    # modèles exportés par la partie training
    models_dir: Path = Path("models")
    # mode démo : faux modèles déterministes pour les tâches sans model.onnx
    demo: bool = False

    # stockage des médias pour lesquels quelque chose a été détecté
    storage_dir: Path = Path("storage")

    thresholds: dict[str, Thresholds] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))

    @classmethod
    def from_env(cls) -> "Config":
        thresholds = {}
        for task, default in DEFAULT_THRESHOLDS.items():
            up = task.upper()
            thresholds[task] = Thresholds(
                report=_env_float(f"MEDIA_{up}_REPORT", default.report),
                confident=_env_float(f"MEDIA_{up}_CONFIDENT", default.confident),
            )
        return cls(
            host=_env("MEDIA_HOST", cls.host),
            port=_env_int("MEDIA_PORT", cls.port),
            token=_env("MEDIA_TOKEN", cls.token),
            max_media_bytes=_env_int("MEDIA_MAX_BYTES", cls.max_media_bytes),
            central_host=_env("CENTRAL_HOST", cls.central_host),
            central_port=_env_int("CENTRAL_PORT", cls.central_port),
            central_enabled=_env_bool("CENTRAL_ENABLED", cls.central_enabled),
            central_queue_size=_env_int("CENTRAL_QUEUE_SIZE", cls.central_queue_size),
            models_dir=Path(_env("MEDIA_MODELS_DIR", str(cls.models_dir))),
            demo=_env_bool("MEDIA_DEMO", cls.demo),
            storage_dir=Path(_env("MEDIA_STORAGE_DIR", str(cls.storage_dir))),
            thresholds=thresholds,
        )
