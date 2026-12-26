"""Feature : détection de sons anormaux en forêt, part du serveur multimédia."""

from functools import partial

from pytest_bdd import scenario, then, when

from .monde import etiquette

scenario = partial(scenario, "features/detection_sons_anormaux.feature")


@scenario("Son incertain à vérifier")
def test_son_incertain():
    pass


@scenario("Bruit normal de la forêt")
def test_bruit_normal():
    pass


@when("le modèle ne reconnaît aucun son anormal")
def modele_rien(monde):
    monde.modeles["sound"].reconnait("background", 100)


@then('la détection est enregistrée avec le statut "à vérifier"')
def son_a_verifier(monde, micro, type_de_son):
    (recu,) = monde.enregistrements(1)
    assert (recu["tache"], recu["label"], recu["status"]) == ("sound", etiquette(type_de_son), "to_verify")
    assert recu["source"] == micro


@then("l'extrait sonore est conservé pour être écouté par un garde")
def extrait_conserve(monde):
    (recu,) = monde.enregistrements(1)
    assert recu["media"].endswith(".wav")
    monde.verifier_media_conserve(recu)


@then("l'extrait sonore n'est pas conservé")
def extrait_non_conserve(monde):
    assert monde.resultat("sound")["status"] == "nothing"
    assert monde.fichiers_conserves() == []
