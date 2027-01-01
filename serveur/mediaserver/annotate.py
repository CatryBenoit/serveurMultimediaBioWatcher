"""Copie annotée d'une photo : cadre autour de ce qui a été trouvé + étiquette.

Pour les écrans qui affichent une simple image (alerte à un garde, tableau de
bord, rapport). L'appli mobile, elle, peut dessiner le cadre elle-même à
partir de `box`. La photo d'origine n'est jamais modifiée.

Une fumée lointaine ne fait que quelques pixels : on l'entoure d'un cercle
bien visible et on ajoute une loupe (zoom de la zone) dans un coin de l'image.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

# couleur selon le statut : rouge = sûr, orange = à vérifier par un garde
COLORS = {"detected": (229, 57, 53), "to_verify": (251, 140, 0)}
DISPLAY = {"smoke": "fumée", "background": "rien"}
# polices avec accents, essayées dans l'ordre (Linux / Docker, Windows, macOS)
FONTS = ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "arialbd.ttf", "arial.ttf", "LiberationSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
SMALL = 0.06       # boîte plus petite que 6 % du côté de l'image : cercle + loupe
INSET = 0.32       # largeur de la loupe, en fraction de la largeur de l'image


def display_name(label: str) -> str:
    """'tapir_terrestre' -> 'tapir terrestre', 'smoke' -> 'fumée'."""
    return DISPLAY.get(label, label.replace("_", " "))


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.ImageFont:
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)  # sans accents sur certaines installations


def _label(draw: ImageDraw.ImageDraw, text: str, anchor: tuple[float, float], color, size: int,
           bounds: tuple[int, int]) -> None:
    """Étiquette pleine au-dessus du point `anchor` (coin haut gauche du cadre), jamais hors de l'image."""
    font = _font(size)
    text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), text, font=font)
    text_width, text_height = text_right - text_left, text_bottom - text_top
    padding = max(3, text_height // 4)
    image_width, image_height = bounds
    anchor_x, anchor_y = anchor
    top = anchor_y - text_height - 2 * padding if anchor_y - text_height - 2 * padding >= 0 else anchor_y
    top = min(top, image_height - text_height - 2 * padding)
    left = min(max(0, anchor_x), max(0, image_width - text_width - 2 * padding))
    draw.rectangle([left, top, left + text_width + 2 * padding, top + text_height + 2 * padding], fill=color)
    draw.text((left + padding - text_left, top + padding - text_top), text, fill=(255, 255, 255), font=font)


@dataclass(frozen=True)
class Found:
    """Une chose à entourer : boîte [x1, y1, x2, y2] en fractions, label, confiance, statut."""

    box: list[float]
    label: str
    confidence: float
    status: str


def _corners(width: int, height: int, size: int, margin: int) -> dict[str, tuple[int, int]]:
    return {"tl": (margin, margin), "tr": (width - size - margin, margin),
            "bl": (margin, height - size - margin), "br": (width - size - margin, height - size - margin)}


def _inset(output: Image.Image, source: Image.Image, box_px: tuple[float, float, float, float], color,
           line_width: int, used_corners: set[str]) -> None:
    """Loupe : zoom de la zone autour de la boîte, collé dans le coin libre le plus éloigné."""
    image_width, image_height = output.size
    box_left, box_top, box_right, box_bottom = box_px
    center_x, center_y = (box_left + box_right) / 2, (box_top + box_bottom) / 2
    # zone carrée autour de la boîte
    side = min(max(4 * max(box_right - box_left, box_bottom - box_top), 0.08 * image_width), image_width, image_height)
    left = min(max(0, center_x - side / 2), image_width - side)
    top = min(max(0, center_y - side / 2), image_height - side)
    zone = source.crop((round(left), round(top), round(left + side), round(top + side)))  # photo sans dessin
    size = round(INSET * image_width)
    zoom = zone.resize((size, size), Image.LANCZOS)
    zoom_draw = ImageDraw.Draw(zoom)
    scale = size / side
    zoom_draw.rectangle([(box_left - left) * scale, (box_top - top) * scale,
                         (box_right - left) * scale, (box_bottom - top) * scale], outline=color, width=line_width)
    zoom_draw.rectangle([0, 0, size - 1, size - 1], outline=color, width=line_width)
    all_corners = _corners(image_width, image_height, size, round(0.02 * image_width))
    corners = {name: position for name, position in all_corners.items() if name not in used_corners}
    if not corners:  # plus de quatre petites détections : pas de loupe pour les suivantes
        return

    def distance_to_box(name: str) -> float:
        left, top = corners[name]
        return (left + size / 2 - center_x) ** 2 + (top + size / 2 - center_y) ** 2

    name = max(corners, key=distance_to_box)
    inset_x, inset_y = corners[name]
    used_corners.add(name)
    draw = ImageDraw.Draw(output)
    # trait entre la zone et la loupe
    draw.line([(center_x, center_y), (inset_x + size / 2, inset_y + size / 2)],
              fill=color, width=max(1, line_width // 2))
    output.paste(zoom, (inset_x, inset_y))
    font_size = max(11, round(min(image_width, image_height) / 40))
    _label(draw, f"zoom ×{scale:.0f}", (inset_x, inset_y + size), color, font_size, (image_width, image_height))


def annotate_all(image: Image.Image, found: list[Found]) -> Image.Image:
    """Nouvelle image RGB avec un cadre et une étiquette « label 97 % » par chose trouvée."""
    source = image.convert("RGB")
    output = source.copy()
    image_width, image_height = output.size
    line_width = max(2, round(min(image_width, image_height) / 200))
    font_size = max(12, round(min(image_width, image_height) / 28))
    used_corners: set[str] = set()
    items = []
    for detection in found:
        box_left, box_right = detection.box[0] * image_width, detection.box[2] * image_width
        box_top, box_bottom = detection.box[1] * image_height, detection.box[3] * image_height
        color = COLORS.get(detection.status, COLORS["to_verify"])
        small = (box_right - box_left) < SMALL * image_width and (box_bottom - box_top) < SMALL * image_height
        if small:  # les loupes d'abord : cadres et étiquettes restent par-dessus
            _inset(output, source, (box_left, box_top, box_right, box_bottom), color, line_width, used_corners)
        items.append((detection, (box_left, box_top, box_right, box_bottom), color, small))

    draw = ImageDraw.Draw(output)
    for detection, (box_left, box_top, box_right, box_bottom), color, small in items:
        text = f"{display_name(detection.label)} {round(detection.confidence * 100)} %"
        if detection.status == "to_verify":
            text += " · à vérifier"
        draw.rectangle([box_left, box_top, box_right, box_bottom], outline=color, width=line_width)
        if small:  # cercle bien visible autour d'une détection minuscule
            center_x, center_y = (box_left + box_right) / 2, (box_top + box_bottom) / 2
            radius = max(box_right - box_left, box_bottom - box_top) / 2 + 0.03 * min(image_width, image_height)
            draw.ellipse([center_x - radius, center_y - radius, center_x + radius, center_y + radius],
                         outline=color, width=line_width + 1)
            _label(draw, text, (center_x - radius, center_y - radius), color, font_size, (image_width, image_height))
        else:
            _label(draw, text, (box_left, box_top), color, font_size, (image_width, image_height))
    return output


def annotated_jpeg(image: Image.Image, found: list[Found], quality: int = 88) -> bytes:
    """Copie annotée encodée en JPEG, prête à ranger dans le stockage."""
    buffer = io.BytesIO()
    annotate_all(image, found).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()
