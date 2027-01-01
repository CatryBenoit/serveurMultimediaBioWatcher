"""Étapes utilisées par plusieurs features."""

from behave import given, then, when

from tests.acceptation.monde import etiquette, son, verifier


@given("le serveur d'analyse multimédia est disponible")
def serveur_disponible(context):
    ws, accueil = context.monde.ouvrir()
    context.monde.attendre(ws.close())
    verifier(accueil["type"], "welcome")


@given('un module audio "{micro}" installé dans la zone "{zone}"')
def module_audio(context, micro, zone):
    context.monde.client(micro)
    context.micro = micro


@when('le modèle reconnaît un "{espece}" avec une confiance de {confiance:d} %')
def modele_reconnait_espece(context, espece, confiance):
    context.monde.modeles["fauna"].reconnait(espece, confiance)


@when("le modèle détecte de la fumée avec une confiance de {confiance:d} %")
def modele_detecte_fumee(context, confiance):
    context.monde.modeles["smoke"].reconnait("smoke", confiance)
    context.detection = ("smoke", "smoke", confiance / 100)


@when('le modèle reconnaît un son de type "{type_de_son}" avec une confiance de {confiance:d} %')
def modele_reconnait_son(context, type_de_son, confiance):
    context.monde.modeles["sound"].reconnait(type_de_son, confiance)
    context.detection = ("sound", etiquette(type_de_son), confiance / 100)


@when('le module "{nom}" envoie un extrait sonore')
@when('le module "{nom}" envoie un extrait contenant seulement du vent et de la pluie')
def extrait_envoye(context, nom):
    verifier(nom, context.micro)
    context.monde.preparer(nom, "audio", son(), source=nom)


@then('la détection est enregistrée avec le statut "à vérifier"')
def detection_a_verifier(context):
    """Fumée ou son : `context.detection` contient ce que le modèle a reconnu dans ce scénario."""
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["tache"], recu["label"], recu["confidence"]), context.detection)
    verifier((recu["status"], recu["source"]), ("to_verify", context.monde.expediteur))


@then("l'image est conservée")
def image_conservee(context):
    (recu,) = context.monde.enregistrements(1)
    context.monde.verifier_media_conserve(recu)


@then("aucune détection n'est enregistrée")
def aucune_detection(context):
    verifier(context.monde.enregistrements(0), [])
