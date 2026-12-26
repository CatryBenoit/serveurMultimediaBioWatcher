"""Feature : détection de départs de fumée à l'image, part du serveur multimédia."""

from pytest_bdd import given, parsers, scenarios, then

from .monde import photo

scenarios("features/detection_fumee.feature")


@given(parsers.parse('une caméra "{camera}" installée sur le point haut "{lieu}"'))
def camera(monde, camera):
    monde.preparer(camera, "image", photo(), source=camera, heading=270)


@then('la détection est enregistrée avec le statut "à vérifier"')
def fumee_a_verifier(monde):
    (recu,) = monde.enregistrements(1)
    assert (recu["tache"], recu["status"], recu["confidence"]) == ("smoke", "to_verify", 0.4)


@then("l'image est conservée")
def image_conservee(monde):
    (recu,) = monde.enregistrements(1)
    monde.verifier_media_conserve(recu)
