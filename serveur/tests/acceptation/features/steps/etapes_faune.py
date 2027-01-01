"""Feature : identification automatique des espèces animales, part du serveur multimédia."""

from behave import given, then, when

from tests.acceptation.monde import DATE_PRISE_DE_VUE, POSITION, photo, verifier


# ---------------------------------------------------------------- Étant donné

@given('une caméra "{camera}" installée près d\'un point d\'eau dans la zone "{zone}"')
def camera_point_eau(context, camera, zone):
    context.monde.preparer(camera, "image", photo(), source=camera, **POSITION)
    context.camera = camera


@given('le garde "{garde}" est en patrouille avec l\'application mobile')
def garde_en_patrouille(context, garde):
    context.monde.client(garde)
    context.garde = garde


# --------------------------------------------------------------------- Quand

@when('le détecteur de mouvement de "{nom}" déclenche une photo')
def photo_declenchee(context, nom):
    verifier(nom, context.camera)


@when("la photo est envoyée au serveur d'analyse")
def photo_envoyee(context):
    verifier(context.monde.expediteur, context.camera)


@when("le garde photographie un animal")
def garde_photographie(context):
    context.monde.modeles["fauna"].reconnait("chevreuil", 92)
    context.monde.preparer(context.garde, "image", photo(), source="mobile", author=context.garde, **POSITION)


@when("la caméra envoie une image déclenchée par le vent dans les branches")
def image_vent(context):
    verifier(context.monde.expediteur, context.camera)


@when("le modèle ne détecte aucun animal")
def modele_aucun_animal(context):
    context.monde.modeles["fauna"].reconnait("background", 100)


# --------------------------------------------------------------------- Alors

@then('une observation "{espece}" est enregistrée avec l\'image, la date et la position')
def observation_enregistree(context, espece):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["label"], recu["status"], recu["source"]), (espece, "detected", context.camera))
    verifier(recu["date"], DATE_PRISE_DE_VUE)
    verifier((recu["lat"], recu["lon"]), (POSITION["lat"], POSITION["lon"]))
    context.monde.verifier_media_conserve(recu)


@then("la photo est envoyée au serveur d'analyse avec sa position GPS")
def position_gps(context):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["lat"], recu["lon"]), (POSITION["lat"], POSITION["lon"]))


@then("l'espèce reconnue s'affiche sur son téléphone")
def espece_reconnue_affichee(context):
    verifier(context.monde.resultat("fauna")["label"], "chevreuil")


@then("l'observation est enregistrée avec le nom du garde")
def nom_du_garde(context):
    (recu,) = context.monde.enregistrements(1)
    verifier(recu["author"], context.garde.replace(" ", "_"))  # le protocole TCP interdit les espaces


@then('l\'observation est enregistrée avec le statut "à vérifier"')
def observation_a_verifier(context):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["label"], recu["status"]), ("lynx", "to_verify"))


@then("aucune observation n'est créée")
def aucune_observation(context):
    verifier(context.monde.resultat("fauna")["status"], "nothing")
    verifier(context.monde.enregistrements(0), [])


@then("l'image n'est pas conservée")
def image_non_conservee(context):
    verifier(context.monde.fichiers_conserves(), [])
