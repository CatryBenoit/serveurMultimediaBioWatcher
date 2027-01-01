"""Feature : analyse des photos et des sons par le serveur multimédia (tous les scénarios)."""

import asyncio
import threading

from behave import given, then, when
from websockets.exceptions import ConnectionClosed

from tests.acceptation.monde import DATE_PRISE_DE_VUE, JETON, ROUGE, VERT, etiquette, photo, verifier

QUINZE_MO = 15 * 1024 * 1024
# texte affiché au garde -> code d'erreur envoyé par le serveur (PROTOCOLE.md)
CODES_ERREUR = {
    "fichier illisible": "bad_media",
    "fichier trop lourd": "too_large",
    "fichier incomplet": "size_mismatch",
}


# ---------------------------------------------------------------- Étant donné

@given('le garde "{garde}" est connecté au serveur d\'analyse avec l\'application mobile')
@given('le garde "{garde}" est aussi connecté au serveur d\'analyse')
def garde_connecte(context, garde):
    context.monde.client(garde)


@given("le serveur de centralisation est arrêté")
def central_arrete(context):
    context.monde.attendre(context.monde.central.stop())


@given("le serveur d'analyse exige un jeton d'accès")
def jeton_exige(context):
    context.monde.serveur.config.token = JETON


@given("le modèle de détection de fumée n'est pas installé")
def modele_fumee_absent(context):
    del context.monde.modeles["smoke"]


@given("le modèle de reconnaissance des animaux est installé")
def modele_faune_present(context):
    assert "fauna" in context.monde.modeles


@given('une caméra "{camera}" orientée à {direction:d} degrés')
def camera_orientee(context, camera, direction):
    context.monde.client(camera)
    context.direction = direction


# --------------------------------------------------------------------- Quand

@when('la caméra "{camera}" envoie une photo')
def camera_envoie_photo(context, camera):
    context.monde.preparer(camera, "image", photo(), source=camera, heading=context.direction)


@when("le garde envoie une photo")
def envoie_photo(context):
    context.monde.preparer("Marie Durand", "image", photo(), author="Marie Durand")


@when('le garde envoie une photo sur laquelle le modèle reconnaît un "{espece}" avec une confiance de {confiance:d} %')
def envoie_photo_reconnue(context, espece, confiance):
    context.monde.modeles["fauna"].reconnait(espece, confiance)
    envoie_photo(context)


@when("le garde envoie une photo illisible")
def envoie_photo_illisible(context):
    context.monde.preparer("Marie Durand", "image", b"ceci n'est pas une image")


@when("le garde envoie une photo de 15 Mo")
def envoie_photo_trop_lourde(context):
    # le serveur refuse dès l'annonce de la taille : l'appli n'envoie pas les 15 Mo
    context.monde.preparer("Marie Durand", "image", b"", annonce=QUINZE_MO)


@when("le garde envoie une photo reçue coupée")
def envoie_photo_coupee(context):
    entiere = photo()
    context.monde.preparer("Marie Durand", "image", entiere[: len(entiere) // 2], annonce=len(entiere))


@when("le serveur de centralisation redémarre")
def central_redemarre(context):
    context.monde.attendre(context.monde.central.start(context.monde.port_central))


@when("une application se connecte avec un jeton invalide")
def connexion_jeton_invalide(context):
    context.intrus = context.monde.ouvrir("mauvais-jeton")


@when('"{garde1}" envoie une photo de "{espece1}" et "{garde2}" une photo de "{espece2}" au même moment')
def envois_simultanes(context, garde1, espece1, garde2, espece2):
    faune = context.monde.modeles["fauna"]
    faune.par_couleur = {0: (espece1, 0.92), 1: (espece2, 0.92)}
    # les deux analyses doivent être en cours en même temps, sinon le modèle échoue
    faune.barriere = threading.Barrier(2)
    ws1, ws2 = context.monde.client(garde1), context.monde.client(garde2)

    async def ensemble():
        return await asyncio.gather(
            context.monde.analyser(ws1, "image", photo(ROUGE), author=garde1),
            context.monde.analyser(ws2, "image", photo(VERT), author=garde2),
        )

    r1, r2 = context.monde.attendre(ensemble())
    context.reponses = {garde1: (espece1, r1), garde2: (espece2, r2)}


# --------------------------------------------------------------------- Alors

@then('l\'espèce "{espece}" s\'affiche sur son téléphone')
def espece_recue(context, espece):
    faune = context.monde.resultat("fauna")
    verifier((faune["status"], faune["label"]), ("detected", espece))


@then("la détection est mise en attente sur le serveur d'analyse")
def detection_en_attente(context):
    verifier(context.monde.reponse["forwarded"], 1)
    verifier(context.monde.serveur.central.status()["sent"], 0)
    verifier(context.monde.enregistrements(0), [])


@then('la détection "{espece}" lui est transmise avec la date de prise de vue d\'origine')
def detection_transmise(context, espece):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["label"], recu["date"]), (espece, DATE_PRISE_DE_VUE))


@then('un message d\'erreur indique "{erreur}"')
def message_erreur(context, erreur):
    verifier(context.monde.reponse["type"], "error")
    verifier(context.monde.reponse["code"], CODES_ERREUR[erreur])
    assert context.monde.reponse["message"]


@then("le fichier n'est pas conservé")
def fichier_non_conserve(context):
    verifier(context.monde.fichiers_conserves(), [])


@then("le garde peut envoyer une autre photo sans se reconnecter")
def autre_photo(context):
    suivante = context.monde.attendre(context.monde.analyser(context.monde.clients["Marie Durand"], "image", photo()))
    verifier(suivante["type"], "result")


@then('la connexion est refusée avec le message "{message}"')
def connexion_refusee(context, message):
    ws, reponse = context.intrus
    verifier((reponse["type"], reponse["code"], reponse["message"]), ("error", "unauthorized", message))
    context.monde.attendre(ws.wait_closed())
    verifier(ws.close_code, 1008)


@then("aucun média de cette application n'est analysé")
def media_intrus_ignore(context):
    try:
        context.monde.attendre(context.monde.analyser(context.intrus[0], "image", photo()))
    except ConnectionClosed:
        pass
    else:
        raise AssertionError("le serveur a répondu à une application refusée")
    verifier([m.appels for m in context.monde.modeles.values()], [0, 0, 0])


@then('la détection de fumée est indiquée comme "indisponible"')
def fumee_indisponible(context):
    verifier(context.monde.resultat("smoke")["status"], "unavailable")


@then('seule la détection "{espece}" est transmise au serveur de centralisation')
def seule_detection(context, espece):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["tache"], recu["label"]), ("fauna", espece))


@then('une détection "fumée" et une détection "{espece}" sont enregistrées')
def deux_detections(context, espece):
    recus = context.monde.enregistrements(2)
    verifier({(r["tache"], r["label"]) for r in recus}, {("smoke", "smoke"), ("fauna", espece)})


@then("les deux détections sont liées à la même image")
def meme_image(context):
    un, deux = context.monde.enregistrements(2)
    verifier(un["media"], deux["media"])
    context.monde.verifier_media_conserve(un)
    verifier(len(context.monde.fichiers_conserves()), 1)


@then('"{garde}" reçoit le résultat "{espece}"')
def chacun_son_resultat(context, garde, espece):
    faune = next(r for r in context.reponses[garde][1]["results"] if r["task"] == "fauna")
    verifier(faune["label"], espece)


@then("chaque détection est enregistrée avec le nom du garde qui a pris la photo")
def detection_par_garde(context):
    context.monde.attendre(context.monde.central.wait_lines(2))
    for garde, (espece, _) in context.reponses.items():
        attendu = f'"label":"{espece}"'
        (ligne,) = [li for li in context.monde.central.lines if attendu in li]
        # le protocole TCP remplace les espaces par des _
        assert f'"author":"{garde.replace(" ", "_")}"' in ligne


@then('le son "{type_de_son}" est transmis au serveur de centralisation avec le statut "détecté"')
def son_transmis(context, type_de_son):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["tache"], recu["label"], recu["status"]), ("sound", etiquette(type_de_son), "detected"))


@then('la fumée est transmise au serveur de centralisation avec le statut "détecté"')
def fumee_transmise(context):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["tache"], recu["label"], recu["status"]), ("smoke", "smoke", "detected"))


@then('la détection contient l\'extrait sonore, l\'heure et le nom du module "{nom}"')
def contenu_son(context, nom):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["source"], recu["date"]), (nom, DATE_PRISE_DE_VUE))
    context.monde.verifier_media_conserve(recu)


@then('la détection contient l\'image, l\'heure, le nom de la caméra "{nom}" et la direction de visée de {angle:d} degrés')
def contenu_fumee(context, nom, angle):
    (recu,) = context.monde.enregistrements(1)
    verifier((recu["source"], recu["date"], recu["heading"]), (nom, DATE_PRISE_DE_VUE, angle))
    context.monde.verifier_media_conserve(recu)
