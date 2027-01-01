"""Feature : détection de sons anormaux en forêt, part du serveur multimédia."""

from behave import then, when

from tests.acceptation.monde import verifier


@when("le modèle ne reconnaît aucun son anormal")
def modele_aucun_son(context):
    context.monde.modeles["sound"].reconnait("background", 100)


@then("l'extrait sonore est conservé pour être écouté par un garde")
def extrait_conserve(context):
    (recu,) = context.monde.enregistrements(1)
    assert recu["media"].endswith(".wav"), recu["media"]
    context.monde.verifier_media_conserve(recu)


@then("l'extrait sonore n'est pas conservé")
def extrait_non_conserve(context):
    verifier(context.monde.resultat("sound")["status"], "nothing")
    verifier(context.monde.fichiers_conserves(), [])
