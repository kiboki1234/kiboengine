"""Recorta el objeto y lo centra sobre blanco, como espera TripoSG."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def has_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return False
    alpha = np.asarray(image.convert("RGBA"))[..., 3]
    return (alpha < 13).mean() >= 0.01 and (alpha > 242).mean() >= 0.01


def outside(plain):
    """Zona de fondo conectada con los bordes de arriba y de los lados.

    El borde de abajo no cuenta: en un busto, la camisa blanca llega hasta él y no es fondo.
    """
    h, w = plain.shape
    canvas = Image.new("L", (w + 2, h + 1), 255)
    canvas.paste(Image.fromarray((plain * 255).astype(np.uint8)), (1, 1))
    ImageDraw.floodfill(canvas, (0, 0), 128)
    return np.asarray(canvas)[1:, 1:-1] == 128


def backdrop(rgb, edge):
    """Color del fondo en cada fila. Sigue un degradado suave y no se deja engañar si el objeto toca un lado."""
    usual, sides = np.median(edge, 0), np.stack((np.median(rgb[:, :3], 1), np.median(rgb[:, -3:], 1)), 1).astype(float)
    start = int(np.abs(sides - usual).max(2).min(1).argmin())
    out = np.empty((len(rgb), 3))
    for rows in (range(start, len(rgb)), range(start, -1, -1)):
        now = usual if rows[0] != start else sides[start][np.abs(sides[start] - usual).max(1).argmin()]
        for i in rows:
            good = [s for s in sides[i] if np.abs(s - now).max() < 14]
            if good:
                now = 0.7 * now + 0.3 * np.mean(good, 0)
            out[i] = now
    return out


def cut_plain_background(image, tolerance=30):
    """Transparencia a partir de un fondo liso o en degradado suave conectado al borde."""
    small = image.convert("RGB")
    small.thumbnail((512, 512), Image.LANCZOS)
    rgb = np.asarray(small.filter(ImageFilter.GaussianBlur(1))).astype(np.int16)
    edge = np.concatenate((rgb[0], rgb[:, 0], rgb[:, -1]))
    if np.median(np.abs(edge - np.median(edge, 0)).max(1)) > tolerance:
        raise ValueError(
            "El fondo no es liso. Usa una imagen con fondo blanco o transparente (PNG)"
        )
    if np.median(edge.max(1)) < 90:
        raise ValueError("El fondo es demasiado oscuro para separarlo. Usa fondo claro o un PNG transparente")
    # Color de fondo por fila: tolera degradados verticales como los de estudio.
    row = backdrop(rgb, edge)
    plain = np.abs(rgb - row[:, None]).max(2) < tolerance
    # Sombra en el suelo: mismo tono que el fondo, más oscura y sin bordes marcados.
    light = np.maximum(row.max(1), 1)[:, None, None]
    ratio = rgb.max(2, keepdims=True) / light
    tint = np.abs(rgb - row[:, None] * ratio).max(2)
    level = rgb.max(2).astype(np.float32)
    slope = np.maximum(np.abs(np.gradient(level, axis=0)), np.abs(np.gradient(level, axis=1)))
    ratio = ratio[..., 0]
    # Sobre blanco las sombras son claras. Lo oscuro y gris suele ser parte del objeto.
    white = light[..., 0] > 235
    allowed = np.where(ratio > 0.72, 45, np.where(white, 10, 32))
    neutral = (row.max(1) > 140) & (np.ptp(row, axis=1) < 60)
    shadow = neutral[:, None] & (ratio > 0.3) & (ratio < 1.02) & (tint < allowed) & (slope < 9)
    first = outside(plain)
    rows = np.flatnonzero((~first).mean(1) > 0.02)
    # Un objeto cortado por abajo no se apoya en ningún suelo: lo gris y claro es suyo, no una sombra.
    if len(rows) and (~first[-2:]).mean() < 0.1:
        # Solo en la base: más arriba, un tono parecido casi siempre es del objeto.
        shadow[: int(rows[-1] - 0.36 * (rows[-1] - rows[0]))] = False
        plain |= shadow
    mask = ~outside(plain)
    if not 0.02 < mask.mean() < 0.95:
        raise ValueError("No se distingue el objeto del fondo. Usa un PNG con fondo transparente")
    mask = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    return mask.resize(image.size, Image.BILINEAR)


def advice(path):
    """Lo que la foto va a hacer salir mal, para decirlo antes de que parezca un fallo de la forma."""
    image = Image.open(path)
    alpha = image.convert("RGBA").getchannel("A") if has_alpha(image) else cut_plain_background(image)
    solid = np.asarray(alpha) > 127
    rows, cols = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    found, thin = [], max(2, min(solid.shape) // 200)
    sides = [("por arriba", solid[:thin].mean()), ("por un lado", max(solid[:, :thin].mean(), solid[:, -thin:].mean()))]
    cut = [name for name, share in sides if share > 0.08]
    if cut:
        found.append(f"la foto corta el objeto {' y '.join(cut)}, y ahí la forma sale plana o incompleta")
    if max(np.ptp(rows), np.ptp(cols)) < 600:
        found.append("la foto es pequeña: una de 1.000 píxeles o más da colores más nítidos")
    return found


def prepare(path, padding=0.1):
    """Devuelve la imagen RGB cuadrada que ve el modelo y la máscara del objeto."""
    image = Image.open(path)
    if max(image.size) > 2000:
        image.thumbnail((2000, 2000), Image.LANCZOS)
    if has_alpha(image):
        image = image.convert("RGBA")
        alpha = image.getchannel("A")
        box = alpha.getbbox()
    else:
        alpha = cut_plain_background(image)
        box = alpha.point(lambda v: 255 * (v > 127)).getbbox()
    white = Image.new("RGB", image.size, "white")
    white.paste(image.convert("RGB"), mask=alpha)
    part = white.crop(box)
    side = max(part.size) + 2 * int(max(part.size) * padding)
    out = Image.new("RGB", (side, side), "white")
    out.paste(part, ((side - part.width) // 2, (side - part.height) // 2))
    mask = Image.new("L", (side, side))
    mask.paste(alpha.crop(box), ((side - part.width) // 2, (side - part.height) // 2))
    return out, mask


def pixels(image, resize=256, crop=224):
    """Normalización del codificador DINOv2 publicado con el modelo."""
    import torch

    w, h = image.size
    short = min(w, h)
    image = image.resize((int(w * resize / short), int(h * resize / short)), Image.BICUBIC)
    x, y = (image.width - crop) // 2, (image.height - crop) // 2
    data = np.asarray(image.crop((x, y, x + crop, y + crop))).astype(np.float32) / 255
    data = (data - np.float32(MEAN)) / np.float32(STD)
    return torch.from_numpy(data.transpose(2, 0, 1).copy())[None]
