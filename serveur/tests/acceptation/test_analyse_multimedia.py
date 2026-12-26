"""Feature : analyse des photos et des sons par le serveur multimédia (tous les scénarios)."""

import asyncio
import threading

import pytest
from pytest_bdd import given, parsers, scenarios, then, when
from websockets.exceptions import ConnectionClosed

from .monde import DATE_PRISE_DE_VUE, JETON, ROUGE, VERT, etiquette, photo

scenarios("features/analyse_multimedia.feature")

QUINZE_MO = 15 * 1024 * 1024
# texte affiché au garde -> code d'erreur envoyé par le serveur (PROTOCOLE.md)
CODES_ERREUR = {
    "fichier illisible": "bad_media",
    "fichier trop lourd": "too_large",
    "fichier incomplet": "size_mismatch",
}


# ---------------------------------------------------------------- Étant donné

@given(parsers.parse('le garde "{garde}" est connecté au serveur d\'analyse avec l\'application mobile'))
@given(parsers.parse('le garde "{garde}" est aussi connecté au serveur d\'analyse'))
def garde_connecte(monde, garde):
    monde.client(garde)


@given("le serveur de centralisation est arrêté")
def central_arrete(monde):
    monde.attendre(monde.central.stop())


@given("le serveur d'analyse exige un jeton d'accès")
def jeton_exige(monde):
    monde.serveur.config.token = JETON


@given("le modèle de détection de fumée n'est pas installé")
def modele_fumee_absent(monde):
    del monde.modeles["smoke"]


@given("le modèle de reconnaissance des animaux est installé")
def modele_faune_present(monde):
    assert "fauna" in monde.modeles


@given(parsers.parse('une caméra "{camera}" orientée à {direction:d} degrés'), target_fixture="direction")
def camera_orientee(monde, camera, direction):
    monde.client(camera)
    return direction


# --------------------------------------------------------------------- Quand

@when(parsers.parse('la caméra "{camera}" envoie une photo'))
def camera_envoie_photo(monde, camera, direction):
    monde.preparer(camera, "image", photo(), source=camera, heading=direction)


@when("le garde envoie une photo")
def envoie_photo(monde):
    monde.preparer("Marie Durand", "image", photo(), author="Marie Durand")


@when(parsers.parse('le garde envoie une photo sur laquelle le modèle reconnaît un "{espece}" '
                    'avec une confiance de {confiance:d} %'))
def envoie_photo_reconnue(monde, espece, confiance):
    monde.modeles["fauna"].reconnait(espece, confiance)
    envoie_photo(monde)


@when("le garde envoie une photo illisible")
def envoie_photo_illisible(monde):
    monde.preparer("Marie Durand", "image", b"ceci n'est pas une image")


@when("le garde envoie une photo de 15 Mo")
def envoie_photo_trop_lourde(monde):
    # le serveur refuse dès l'annonce de la taille : l'appli n'envoie pas les 15 Mo
    monde.preparer("Marie Durand", "image", b"", annonce=QUINZE_MO)


@when("le garde envoie une photo reçue coupée")
def envoie_photo_coupee(monde):
    entiere = photo()
    monde.preparer("Marie Durand", "image", entiere[: len(entiere) // 2], annonce=len(entiere))


@when("le serveur de centralisation redémarre")
def central_redemarre(monde):
    monde.attendre(monde.central.start(monde.port_central))


@when("une application se connecte avec un jeton invalide", target_fixture="intrus")
def connexion_jeton_invalide(monde):
    return monde.ouvrir("mauvais-jeton")


@when(parsers.parse('"{garde1}" envoie une photo de "{espece1}" et "{garde2}" une photo de "{espece2}" '
                    'au même moment'), target_fixture="reponses")
def envois_simultanes(monde, garde1, espece1, garde2, espece2):
    faune = monde.modeles["fauna"]
    faune.par_couleur = {0: (espece1, 0.92), 1: (espece2, 0.92)}
    # les deux analyses doivent être en cours en même temps, sinon le modèle échoue
    faune.barriere = threading.Barrier(2)
    ws1, ws2 = monde.client(garde1), monde.client(garde2)

    async def ensemble():
        return await asyncio.gather(
            monde.analyser(ws1, "image", photo(ROUGE), author=garde1),
            monde.analyser(ws2, "image", photo(VERT), author=garde2),
        )

    r1, r2 = monde.attendre(ensemble())
    return {garde1: (espece1, r1), garde2: (espece2, r2)}


# --------------------------------------------------------------------- Alors

@then(parsers.parse('l\'espèce "{espece}" s\'affiche sur son téléphone'))
def espece_recue(monde, espece):
    faune = monde.resultat("fauna")
    assert (faune["status"], faune["label"]) == ("detected", espece)


@then("la détection est mise en attente sur le serveur d'analyse")
def detection_en_attente(monde):
    assert monde.reponse["forwarded"] == 1
    assert monde.serveur.central.status()["sent"] == 0
    assert monde.enregistrements(0) == []


@then(parsers.parse('la détection "{espece}" lui est transmise avec la date de prise de vue d\'origine'))
def detection_transmise(monde, espece):
    (recu,) = monde.enregistrements(1)
    assert (recu["label"], recu["date"]) == (espece, DATE_PRISE_DE_VUE)


@then(parsers.parse('un message d\'erreur indique "{erreur}"'))
def message_erreur(monde, erreur):
    assert monde.reponse["type"] == "error"
    assert monde.reponse["code"] == CODES_ERREUR[erreur]
    assert monde.reponse["message"]


@then("le fichier n'est pas conservé")
def fichier_non_conserve(monde):
    assert monde.fichiers_conserves() == []


@then("le garde peut envoyer une autre photo sans se reconnecter")
def autre_photo(monde):
    suivante = monde.attendre(monde.analyser(monde.clients["Marie Durand"], "image", photo()))
    assert suivante["type"] == "result"


@then(parsers.parse('la connexion est refusée avec le message "{message}"'))
def connexion_refusee(monde, intrus, message):
    ws, reponse = intrus
    assert (reponse["type"], reponse["code"], reponse["message"]) == ("error", "unauthorized", message)
    monde.attendre(ws.wait_closed())
    assert ws.close_code == 1008


@then("aucun média de cette application n'est analysé")
def media_intrus_ignore(monde, intrus):
    with pytest.raises(ConnectionClosed):
        monde.attendre(monde.analyser(intrus[0], "image", photo()))
    assert all(m.appels == 0 for m in monde.modeles.values())


@then('la détection de fumée est indiquée comme "indisponible"')
def fumee_indisponible(monde):
    assert monde.resultat("smoke")["status"] == "unavailable"


@then(parsers.parse('seule la détection "{espece}" est transmise au serveur de centralisation'))
def seule_detection(monde, espece):
    (recu,) = monde.enregistrements(1)
    assert (recu["tache"], recu["label"]) == ("fauna", espece)


@then(parsers.parse('une détection "fumée" et une détection "{espece}" sont enregistrées'))
def deux_detections(monde, espece):
    recus = monde.enregistrements(2)
    assert {(r["tache"], r["label"]) for r in recus} == {("smoke", "smoke"), ("fauna", espece)}


@then("les deux détections sont liées à la même image")
def meme_image(monde):
    un, deux = monde.enregistrements(2)
    assert un["media"] == deux["media"]
    monde.verifier_media_conserve(un)
    assert len(monde.fichiers_conserves()) == 1


@then(parsers.parse('"{garde}" reçoit le résultat "{espece}"'))
def chacun_son_resultat(reponses, garde, espece):
    faune = next(r for r in reponses[garde][1]["results"] if r["task"] == "fauna")
    assert faune["label"] == espece


@then("chaque détection est enregistrée avec le nom du garde qui a pris la photo")
def detection_par_garde(monde, reponses):
    monde.attendre(monde.central.wait_lines(2))
    for garde, (espece, _) in reponses.items():
        attendu = f'"label":"{espece}"'
        (ligne,) = [li for li in monde.central.lines if attendu in li]
        # le protocole TCP remplace les espaces par des _
        assert f'"author":"{garde.replace(" ", "_")}"' in ligne


@then(parsers.parse('le son "{type_de_son}" est transmis au serveur de centralisation avec le statut "détecté"'))
def son_transmis(monde, type_de_son):
    (recu,) = monde.enregistrements(1)
    assert (recu["tache"], recu["label"], recu["status"]) == ("sound", etiquette(type_de_son), "detected")


@then('la fumée est transmise au serveur de centralisation avec le statut "détecté"')
def fumee_transmise(monde):
    (recu,) = monde.enregistrements(1)
    assert (recu["tache"], recu["label"], recu["status"]) == ("smoke", "smoke", "detected")


@then(parsers.parse('la détection contient l\'extrait sonore, l\'heure et le nom du module "{nom}"'))
def contenu_son(monde, nom):
    (recu,) = monde.enregistrements(1)
    assert (recu["source"], recu["date"]) == (nom, DATE_PRISE_DE_VUE)
    monde.verifier_media_conserve(recu)


@then(parsers.parse('la détection contient l\'image, l\'heure, le nom de la caméra "{nom}" '
                    'et la direction de visée de {angle:d} degrés'))
def contenu_fumee(monde, nom, angle):
    (recu,) = monde.enregistrements(1)
    assert (recu["source"], recu["date"], recu["heading"]) == (nom, DATE_PRISE_DE_VUE, angle)
    monde.verifier_media_conserve(recu)
