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
    tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
    tw, th = tx1 - tx0, ty1 - ty0
    pad = max(3, th // 4)
    w, h = bounds
    x, y = anchor
    top = y - th - 2 * pad if y - th - 2 * pad >= 0 else y
    top = min(top, h - th - 2 * pad)
    left = min(max(0, x), max(0, w - tw - 2 * pad))
    draw.rectangle([left, top, left + tw + 2 * pad, top + th + 2 * pad], fill=color)
    draw.text((left + pad - tx0, top + pad - ty0), text, fill=(255, 255, 255), font=font)


@dataclass(frozen=True)
class Found:
    """Une chose à entourer : boîte [x1, y1, x2, y2] en fractions, label, confiance, statut."""

    box: list[float]
    label: str
    confidence: float
    status: str


def _corners(w: int, h: int, size: int, margin: int) -> dict[str, tuple[int, int]]:
    return {"tl": (margin, margin), "tr": (w - size - margin, margin),
            "bl": (margin, h - size - margin), "br": (w - size - margin, h - size - margin)}


def _inset(out: Image.Image, source: Image.Image, box_px: tuple[float, float, float, float], color, width: int,
           used: set[str]) -> None:
    """Loupe : zoom de la zone autour de la boîte, collé dans le coin libre le plus éloigné."""
    w, h = out.size
    x1, y1, x2, y2 = box_px
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(max(4 * max(x2 - x1, y2 - y1), 0.08 * w), w, h)   # zone carrée autour de la boîte
    left, top = min(max(0, cx - side / 2), w - side), min(max(0, cy - side / 2), h - side)
    zone = source.crop((round(left), round(top), round(left + side), round(top + side)))  # photo sans dessin
    size = round(INSET * w)
    zoom = zone.resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(zoom)
    k = size / side
    d.rectangle([(x1 - left) * k, (y1 - top) * k, (x2 - left) * k, (y2 - top) * k], outline=color, width=width)
    d.rectangle([0, 0, size - 1, size - 1], outline=color, width=width)
    corners = {name: xy for name, xy in _corners(w, h, size, round(0.02 * w)).items() if name not in used}
    if not corners:  # plus de quatre petites détections : pas de loupe pour les suivantes
        return
    name, (px, py) = max(corners.items(),
                         key=lambda kv: (kv[1][0] + size / 2 - cx) ** 2 + (kv[1][1] + size / 2 - cy) ** 2)
    used.add(name)
    draw = ImageDraw.Draw(out)
    draw.line([(cx, cy), (px + size / 2, py + size / 2)], fill=color, width=max(1, width // 2))  # zone -> loupe
    out.paste(zoom, (px, py))
    _label(draw, f"zoom ×{k:.0f}", (px, py + size), color, max(11, round(min(w, h) / 40)), (w, h))


def annotate_all(img: Image.Image, found: list[Found]) -> Image.Image:
    """Nouvelle image RGB avec un cadre et une étiquette « label 97 % » par chose trouvée."""
    source = img.convert("RGB")
    out = source.copy()
    w, h = out.size
    width = max(2, round(min(w, h) / 200))
    size = max(12, round(min(w, h) / 28))
    used: set[str] = set()
    items = []
    for f in found:
        x1, y1, x2, y2 = f.box[0] * w, f.box[1] * h, f.box[2] * w, f.box[3] * h
        color = COLORS.get(f.status, COLORS["to_verify"])
        small = (x2 - x1) < SMALL * w and (y2 - y1) < SMALL * h
        if small:  # les loupes d'abord : cadres et étiquettes restent par-dessus
            _inset(out, source, (x1, y1, x2, y2), color, width, used)
        items.append((f, (x1, y1, x2, y2), color, small))

    draw = ImageDraw.Draw(out)
    for f, (x1, y1, x2, y2), color, small in items:
        text = f"{display_name(f.label)} {round(f.confidence * 100)} %"
        if f.status == "to_verify":
            text += " · à vérifier"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        if small:  # cercle bien visible autour d'une détection minuscule
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            r = max(x2 - x1, y2 - y1) / 2 + 0.03 * min(w, h)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width + 1)
            _label(draw, text, (cx - r, cy - r), color, size, (w, h))
        else:
            _label(draw, text, (x1, y1), color, size, (w, h))
    return out


def annotate(img: Image.Image, box: list[float], label: str, confidence: float, status: str) -> Image.Image:
    """Une seule chose à entourer (voir annotate_all)."""
    return annotate_all(img, [Found(box, label, confidence, status)])


def annotated_jpeg(img: Image.Image, found: list[Found], quality: int = 88) -> bytes:
    """Copie annotée encodée en JPEG, prête à ranger dans le stockage."""
    buf = io.BytesIO()
    annotate_all(img, found).save(buf, "JPEG", quality=quality)
    return buf.getvalue()
