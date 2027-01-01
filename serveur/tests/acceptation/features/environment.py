"""Mise en place de behave : un « monde » neuf pour chaque scénario (serveur, faux modèles, clients)."""

import sys
import tempfile
from pathlib import Path

# dossier serveur/ : les étapes importent `tests.acceptation.monde`, d'où que behave soit lancé
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.acceptation.monde import Monde  # noqa: E402


def before_scenario(context, scenario):
    context.dossier = tempfile.TemporaryDirectory()
    context.monde = Monde(Path(context.dossier.name))


def after_scenario(context, scenario):
    if "monde" in context:
        context.monde.fermer()
    context.dossier.cleanup()
