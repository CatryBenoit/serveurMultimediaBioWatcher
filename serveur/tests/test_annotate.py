"""Copie annotée : cadre, étiquette, loupe pour les petites détections, photo d'origine intacte."""

import numpy as np
from PIL import Image

import io

from mediaserver.annotate import COLORS, Found, annotate_all, annotated_jpeg, display_name
from mediaserver.storage import MediaStorage


def test_box_is_drawn_and_original_untouched():
    img = Image.new("RGB", (400, 300), (40, 40, 40))
    out = annotate_all(img, [Found([0.25, 0.4, 0.75, 0.9], "tapir_terrestre", 0.93, "detected")])
    assert out.size == img.size and img.getpixel((100, 270)) == (40, 40, 40)
    assert out.getpixel((100, 270)) == COLORS["detected"]  # bord gauche du cadre
    assert out.getpixel((200, 200)) == (40, 40, 40)        # intérieur du cadre inchangé


def test_small_detection_gets_a_zoom_inset():
    img = Image.new("RGB", (800, 600), (40, 40, 40))
    big = np.asarray(annotate_all(img, [Found([0.4, 0.4, 0.6, 0.6], "smoke", 0.6, "detected")]))
    small = np.asarray(annotate_all(img, [Found([0.10, 0.70, 0.11, 0.71], "smoke", 0.3, "to_verify")]))
    # la loupe va dans le coin opposé (en haut à droite) et porte la couleur « à vérifier »
    corner = small[:250, -280:]
    assert (corner == COLORS["to_verify"]).all(axis=-1).any()
    assert not (big[:250, -280:] != 40).any()


def test_display_names():
    assert display_name("smoke") == "fumée"
    assert display_name("pecari_a_collier") == "pecari a collier"


def test_several_boxes_on_one_photo():
    img = Image.new("RGB", (400, 300), (40, 40, 40))
    out = annotate_all(img, [Found([0.05, 0.5, 0.35, 0.9], "smoke", 0.8, "detected"),
                             Found([0.6, 0.5, 0.9, 0.9], "sanglier", 0.5, "to_verify")])
    assert out.getpixel((20, 250)) == COLORS["detected"]
    assert out.getpixel((240, 250)) == COLORS["to_verify"]


def test_more_small_detections_than_corners_does_not_fail():
    img = Image.new("RGB", (800, 600), (40, 40, 40))
    found = [Found([0.3 + 0.05 * i, 0.5, 0.31 + 0.05 * i, 0.51], "smoke", 0.4, "to_verify") for i in range(6)]
    assert annotate_all(img, found).size == (800, 600)


def test_annotated_copy_is_stored_next_to_original(tmp_path):
    storage = MediaStorage(tmp_path)
    ref = storage.save(b"original", "JPEG")
    jpeg = annotated_jpeg(Image.new("RGB", (64, 48)), [Found([0.1, 0.1, 0.5, 0.5], "jaguar", 0.9, "detected")])
    rel = storage.save_annotated(ref, jpeg)
    assert rel == ref[:-len(".jpg")] + ".annotated.jpg"
    assert Image.open(io.BytesIO((tmp_path / rel).read_bytes())).format == "JPEG"
    assert (tmp_path / ref).read_bytes() == b"original"
