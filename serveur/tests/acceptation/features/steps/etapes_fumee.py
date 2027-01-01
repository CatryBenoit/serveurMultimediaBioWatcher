"""Feature : détection de départs de fumée à l'image, part du serveur multimédia."""

from behave import given

from tests.acceptation.monde import photo


@given('une caméra "{camera}" installée sur le point haut "{lieu}"')
def camera_point_haut(context, camera, lieu):
    context.monde.preparer(camera, "image", photo(), source=camera, heading=270)
