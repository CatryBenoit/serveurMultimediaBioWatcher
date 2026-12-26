"""Feature : identification automatique des espèces animales, part du serveur multimédia."""

from functools import partial

from pytest_bdd import given, parsers, scenario, then, when

from .monde import DATE_PRISE_DE_VUE, POSITION, photo

scenario = partial(scenario, "features/dentification_faune.feature")


@scenario("Identification d'une espèce avec une confiance élevée")
def test_confiance_elevee():
    pass


@scenario("Photo prise par un garde en patrouille")
def test_photo_garde():
    pass


@scenario("Identification incertaine à vérifier")
def test_identification_incertaine():
    pass


@scenario("Aucun animal sur l'image")
def test_aucun_animal():
    pass


# ---------------------------------------------------------------- Étant donné

@given(parsers.parse('une caméra "{camera}" installée près d\'un point d\'eau dans la zone "{zone}"'),
       target_fixture="camera")
def camera(monde, camera):
    monde.preparer(camera, "image", photo(), source=camera, **POSITION)
    return camera


@given(parsers.parse('le garde "{garde}" est en patrouille avec l\'application mobile'), target_fixture="garde")
def garde(monde, garde):
    monde.client(garde)
    return garde


# --------------------------------------------------------------------- Quand

@when(parsers.parse('le détecteur de mouvement de "{nom}" déclenche une photo'))
def photo_declenchee(camera, nom):
    assert nom == camera


@when("la photo est envoyée au serveur d'analyse")
def photo_envoyee(monde, camera):
    assert monde.expediteur == camera


@when("le garde photographie un animal")
def garde_photographie(monde, garde):
    monde.modeles["fauna"].reconnait("chevreuil", 92)
    monde.preparer(garde, "image", photo(), source="mobile", author=garde, **POSITION)


@when("la caméra envoie une image déclenchée par le vent dans les branches")
def image_vent(monde, camera):
    assert monde.expediteur == camera


@when("le modèle ne détecte aucun animal")
def modele_rien(monde):
    monde.modeles["fauna"].reconnait("background", 100)


# --------------------------------------------------------------------- Alors

@then(parsers.parse('une observation "{espece}" est enregistrée avec l\'image, la date et la position'))
def observation_enregistree(monde, camera, espece):
    (recu,) = monde.enregistrements(1)
    assert (recu["label"], recu["status"], recu["source"]) == (espece, "detected", camera)
    assert recu["date"] == DATE_PRISE_DE_VUE
    assert (recu["lat"], recu["lon"]) == (POSITION["lat"], POSITION["lon"])
    monde.verifier_media_conserve(recu)


@then("la photo est envoyée au serveur d'analyse avec sa position GPS")
def position_gps(monde):
    (recu,) = monde.enregistrements(1)
    assert (recu["lat"], recu["lon"]) == (POSITION["lat"], POSITION["lon"])


@then("l'espèce reconnue s'affiche sur son téléphone")
def espece_recue(monde):
    assert monde.resultat("fauna")["label"] == "chevreuil"


@then("l'observation est enregistrée avec le nom du garde")
def nom_du_garde(monde, garde):
    (recu,) = monde.enregistrements(1)
    assert recu["author"] == garde.replace(" ", "_")  # le protocole TCP interdit les espaces


@then('l\'observation est enregistrée avec le statut "à vérifier"')
def observation_a_verifier(monde):
    (recu,) = monde.enregistrements(1)
    assert (recu["label"], recu["status"]) == ("lynx", "to_verify")


@then("l'image est conservée")
def image_conservee(monde):
    (recu,) = monde.enregistrements(1)
    monde.verifier_media_conserve(recu)


@then("aucune observation n'est créée")
def aucune_observation(monde):
    assert monde.resultat("fauna")["status"] == "nothing"
    assert monde.enregistrements(0) == []


@then("l'image n'est pas conservée")
def image_non_conservee(monde):
    assert monde.fichiers_conserves() == []
