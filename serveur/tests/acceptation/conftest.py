"""Étapes communes à plusieurs features. Les autres sont dans le fichier de leur feature."""

import pytest
from pytest_bdd import given, parsers, then, when

from .monde import Monde, son


@pytest.fixture
def monde(tmp_path):
    m = Monde(tmp_path)
    yield m
    m.fermer()


@given("le serveur d'analyse multimédia est disponible")
def serveur_disponible(monde):
    ws, accueil = monde.ouvrir()
    monde.attendre(ws.close())
    assert accueil["type"] == "welcome"


@when(parsers.parse('le modèle reconnaît un "{espece}" avec une confiance de {confiance:d} %'))
def modele_reconnait_espece(monde, espece, confiance):
    monde.modeles["fauna"].reconnait(espece, confiance)


@when(parsers.parse("le modèle détecte de la fumée avec une confiance de {confiance:d} %"))
def modele_detecte_fumee(monde, confiance):
    monde.modeles["smoke"].reconnait("smoke", confiance)


@given(parsers.parse('un module audio "{micro}" installé dans la zone "{zone}"'), target_fixture="micro")
def micro(monde, micro):
    monde.client(micro)
    return micro


@when(parsers.parse('le module "{nom}" envoie un extrait sonore'))
@when(parsers.parse('le module "{nom}" envoie un extrait contenant seulement du vent et de la pluie'))
def extrait_envoye(monde, micro, nom):
    assert nom == micro
    monde.preparer(micro, "audio", son(), source=micro)


@when(parsers.parse('le modèle reconnaît un son de type "{type_de_son}" avec une confiance de {confiance:d} %'),
      target_fixture="type_de_son")
def modele_reconnait_son(monde, type_de_son, confiance):
    monde.modeles["sound"].reconnait(type_de_son, confiance)
    return type_de_son


@then("aucune détection n'est enregistrée")
def aucune_detection(monde):
    assert monde.enregistrements(0) == []
