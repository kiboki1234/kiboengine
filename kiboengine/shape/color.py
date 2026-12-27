"""Pasa los colores de una o varias imágenes a la malla, sin otro modelo ni memoria de vídeo.

1. Busca, para cada imagen, la cámara cuya silueta coincide con la del objeto.
2. Proyecta los colores sobre los vértices que esa cámara ve. Donde ven varias, manda la que mira de frente.
3. Completa el resto con el lado simétrico y extiende por la superficie los colores que la rodean.
"""

import numpy as np
from PIL import Image, ImageFilter

SIZE = 768
FIT = 0.7  # coincidencia mínima de siluetas para usar una foto adicional
SIDES = {"atras": 180, "izquierda": 90, "derecha": -90}  # grados desde el frente; los lados son los del objeto


def camera(points, pose):
    """Coordenadas en el plano de la imagen y profundidad (mayor es más cerca)."""
    azimuth, elevation, roll, bend = pose[:4]
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    x = ca * points[:, 0] - sa * points[:, 2]
    z = sa * points[:, 0] + ca * points[:, 2]
    y, z = ce * points[:, 1] - se * z, se * points[:, 1] + ce * z
    near = 1 / np.maximum(1 - bend * z, 0.2)
    x, y = x * near, y * near
    cr, sr = np.cos(roll), np.sin(roll)
    return cr * x - sr * y, sr * x + cr * y, z


def box(mask):
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], float)


def place(x, y, target, tweak=(0, 0, 0)):
    """Encaja la proyección en el rectángulo que ocupa el objeto, con un ajuste fino."""
    low, high = np.array([x.min(), -y.max()]), np.array([x.max(), -y.min()])
    scale = np.sqrt(np.prod(target[2:] - target[:2]) / np.prod(high - low)) * (1 + tweak[0])
    shift = (target[:2] + target[2:]) / 2 - scale * (low + high) / 2
    span = target[2] - target[0]
    return x * scale + shift[0] + tweak[1] * span, -y * scale + shift[1] + tweak[2] * span


def grow(mask, times=1):
    for _ in range(times):
        p = np.pad(mask, 1)
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def overlap(points, pose, mask, target):
    n = len(mask)
    x, y, _ = camera(points, pose)
    x, y = place(x, y, target, pose[4:])
    x, y = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < n) & (y < n)
    seen = np.bincount(y[ok] * n + x[ok], minlength=n * n).reshape(n, n) > 0
    seen = ~grow(~grow(seen))  # Cierra huecos entre puntos sin engordar la silueta.
    lost = len(x) - ok.sum()
    return (seen & mask).sum() / ((seen | mask).sum() + lost / 4)


def search(points, mask, around=0, reach=90):
    """Devuelve (postura, coincidencia de siluetas de 0 a 1)."""
    rng = np.random.default_rng(0)
    points = points[rng.permutation(len(points))[:60000]]

    def shrink(n):
        small = Image.fromarray((mask * 255).astype(np.uint8)).resize((n, n), Image.BOX)
        small = np.asarray(small) > 127
        return small, box(small)

    small, target = shrink(112)
    tries = []
    for azimuth in range(around - reach, around + reach + 1, 10):
        for elevation in range(-10, 51, 10):
            pose = np.array([np.radians(azimuth), np.radians(elevation), 0, 0.15, 0, 0, 0])
            tries.append((overlap(points[:15000], pose, small, target), len(tries), pose))
    best = sorted(tries, reverse=True)[:6]
    small, target = shrink(224)
    results = []
    for _, i, pose in best:
        step = np.array([0.12, 0.12, 0.04, 0.12, 0.04, 0.02, 0.02])
        score = overlap(points, pose, small, target)
        while step[0] > 0.003:
            better = False
            for axis in range(len(pose)):
                for sign in (1, -1):
                    other = pose.copy()
                    other[axis] += sign * step[axis]
                    other[3] = np.clip(other[3], 0, 0.45)
                    value = overlap(points, other, small, target)
                    if value > score:
                        pose, score, better = other, value, True
                        break
            if not better:
                step = step / 2
        results.append((score, i, pose))
    score, _, pose = max(results)
    return pose, float(score)


def spread(image, mask):
    """Extiende los colores del objeto hacia fuera para que no entre el blanco del fondo."""
    inner = ~grow(~mask, 5)
    color = np.where(inner[..., None], image, 0).astype(np.float32)
    weight = inner.astype(np.float32)
    levels = []
    while len(weight) > 1:
        levels.append((color, weight))
        n = len(weight) // 2
        color = color[: 2 * n, : 2 * n].reshape(n, 2, n, 2, 3).sum((1, 3))
        weight = weight[: 2 * n, : 2 * n].reshape(n, 2, n, 2).sum((1, 3))
        scale = np.maximum(weight, 1)
        color, weight = color / scale[..., None], np.minimum(weight, 1)
    out = color / np.maximum(weight, 1e-6)[..., None]
    for color, weight in reversed(levels):
        index = np.minimum(np.arange(len(weight)) // 2, len(out) - 1)
        out = np.where(weight[..., None] > 0, color, out[index][:, index])
    return out


def nearest(x, y, z, n):
    """Profundidad de lo más cercano en cada píxel, a media resolución."""
    ix, iy = (np.clip(np.floor(v / 2).astype(int), 0, n // 2 - 1) for v in (x, y))
    m, front = n // 2, np.full((n // 2 + 2, n // 2 + 2), -np.inf)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            np.maximum.at(front, (iy + dy, ix + dx), z)
    return front[1 : m + 1, 1 : m + 1]


def at(grid, x, y):
    n = len(grid)
    return grid[tuple(np.clip(np.floor(v / 2).astype(int), 0, n - 1) for v in (y, x))]


def visible(x, y, z, facing, n):
    """Vértices que mira la cámara y que ningún otro tapa."""
    return (facing > 0.2) & (z > at(nearest(x, y, z, n), x, y) - 0.03 - 0.02 / np.maximum(facing, 0.2))


def rims(front, reach=3, jump=0.09):
    """Píxeles junto a un salto de profundidad: si la forma no encaja del todo, ahí se cuela el color de detrás."""
    back, near = np.where(np.isfinite(front), front, np.inf), front  # el contorno contra el fondo lo resuelve ``spread``
    for _ in range(reach):
        for axis in (0, 1):
            for step in (1, -1):
                near, back = np.maximum(near, np.roll(near, step, axis)), np.minimum(back, np.roll(back, step, axis))
    return near - back > jump


def symmetry(points, normals):
    """Plano vertical que mejor divide el objeto en dos mitades iguales: (dirección, distancia, parecido de 0 a 1).

    Compara posición y orientación en celdas pequeñas: así pesan las partes que son simétricas de verdad, como una
    cara, y no las que solo se parecen, como un sombrero torcido.
    """
    chosen = np.random.default_rng(0).permutation(len(points))[:100000]
    points, normals = points[chosen], normals[chosen]

    def score(turn, shift, detail):
        way = np.array([np.cos(np.radians(turn)), 0, np.sin(np.radians(turn))])
        flipped = points - 2 * (points @ way - shift)[:, None] * way, normals - 2 * (normals @ way)[:, None] * way
        whole, other = np.unique(cells(points, normals, detail)), np.unique(cells(*flipped, detail))
        same = len(np.intersect1d(whole, other, assume_unique=True))
        return same / (len(whole) + len(other) - same)

    tries = sorted(((score(t, d, 28), t, d) for t in range(-20, 21, 4) for d in np.arange(-0.1, 0.101, 0.02)), reverse=True)
    near = {(t + a, round(d + b, 3)) for _, t, d in tries[:5] for a in (-2, 0, 2) for b in (-0.01, 0, 0.01)}
    best = max((score(t, d, 64), t, d) for t, d in near)
    best = max((score(best[1] + a, best[2] + b, 64), best[1] + a, best[2] + b) for a in (-1, 0, 1) for b in (-0.005, 0, 0.005))
    way = np.array([np.cos(np.radians(best[1])), 0, np.sin(np.radians(best[1]))])
    return way, float(best[2]), float(best[0])


def cells(points, normals, resolution):
    """Celda del espacio y orientación dominante, para no mezclar caras opuestas."""
    k = np.clip(((points + 1.01) * (resolution / 2.02)).astype(np.int64), 0, resolution - 1)
    if normals is None:
        return (k[:, 0] * resolution + k[:, 1]) * resolution + k[:, 2]
    axis = np.abs(normals).argmax(1)
    side = 2 * axis + (np.take_along_axis(normals, axis[:, None], 1)[:, 0] > 0)
    return ((k[:, 0] * resolution + k[:, 1]) * resolution + k[:, 2]) * 6 + side


def links(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).astype(np.int64)
    n = int(edges.max()) + 1 if len(edges) else 1
    return np.divmod(np.unique(edges.min(1) * n + edges.max(1)), n)


def relax(colors, edges, free, rounds):
    """Cada punto libre toma la media de sus vecinos. Los demás no cambian."""
    a, b = np.concatenate((edges[0], edges[1])), np.concatenate((edges[1], edges[0]))
    keep = free[a]
    a, b, n = a[keep], b[keep], len(colors)
    count = np.bincount(a, minlength=n)
    move = np.flatnonzero(count)
    for _ in range(rounds):
        mean = np.stack([np.bincount(a, colors[b, c], n)[move] / count[move] for c in range(3)], 1)
        colors[move] = mean
    return colors


def flow(vertices, normals, edges, colors, weights, resolution=192):
    """Extiende los colores conocidos por la superficie, como una mancha que avanza desde sus bordes.

    La malla se agrupa en celdas cada vez mayores. Las grandes llevan el color lejos y las pequeñas lo suavizan.
    """
    if resolution < 6 or len(vertices) < 50:
        known = weights > 0
        base = np.average(colors[known], 0, weights[known]) if known.any() else np.full(3, 128.0)
        return relax(np.where(known[:, None], colors, base), edges, ~known, 200) if len(edges[0]) else np.where(known[:, None], colors, base)
    _, first, group = np.unique(cells(vertices, normals, resolution), return_index=True, return_inverse=True)
    n = len(first)
    total = np.bincount(group, weights, n)
    mean = np.stack([np.bincount(group, weights * colors[:, c], n) for c in range(3)], 1) / np.maximum(total, 1e-9)[:, None]
    a, b = group[edges[0]], group[edges[1]]
    apart = a != b
    pair = np.unique(np.minimum(a, b)[apart].astype(np.int64) * n + np.maximum(a, b)[apart])
    wide = flow(vertices[first], normals[first], np.divmod(pair, n), mean, total, resolution // 2)
    known = weights > 0
    return relax(np.where(known[:, None], colors, wide[group]), edges, ~known, 24)


def photo_colors(picture, x, y):
    px, py = np.clip(x - 0.5, 0, SIZE - 1.001), np.clip(y - 0.5, 0, SIZE - 1.001)
    ix, iy = px.astype(int), py.astype(int)
    fx, fy = (px - ix)[:, None], (py - iy)[:, None]
    colors = (picture[iy, ix] * (1 - fx) + picture[iy, ix + 1] * fx) * (1 - fy)
    return colors + (picture[iy + 1, ix] * (1 - fx) + picture[iy + 1, ix + 1] * fx) * fy


def look(vertices, normals, image, mask, around=0, reach=90, plane=None):
    """Lo que una imagen dice de cada vértice: (color, cuánto lo mira de frente, postura, coincidencia, lado simétrico).

    Con ``plane``, el último valor es el (color, frente) que ve en el punto simétrico de cada vértice.
    """
    image = image.resize((SIZE, SIZE), Image.LANCZOS)
    mask = np.asarray(mask.resize((SIZE, SIZE), Image.BILINEAR)) > 127
    pose, score = search(vertices, mask, around, reach)
    flat = np.concatenate((pose[:3], [0, 0, 0, 0]))
    picture = spread(np.asarray(image, np.float32), mask)
    x, y, z = camera(vertices, pose)
    low = place(x, y, box(mask), pose[4:])
    facing, depth = camera(normals, flat)[2], nearest(*low, z, SIZE)
    seen = (facing > 0.2) & (z > at(depth, *low) - 0.03 - 0.02 / np.maximum(facing, 0.2))
    risky = rims(depth)
    sure = lambda facing, spot: (facing > 0.4) | ~at(risky, *spot)  # noqa: E731
    front = np.where(seen & sure(facing, low), np.maximum(facing, 0.05), 0)
    twin = None
    if plane:
        way, shift = plane
        other = vertices - 2 * (vertices @ way - shift)[:, None] * way
        tilt = camera(normals - 2 * (normals @ way)[:, None] * way, flat)[2]
        u, v, w = camera(other, pose)
        # Mismo encaje que los vértices de verdad: se deduce de cómo se movieron ellos.
        i, j = int(x.argmin()), int(x.argmax())
        scale = (low[0][j] - low[0][i]) / (x[j] - x[i])
        spot = low[0][i] + (u - x[i]) * scale, low[1][i] - (v - y[i]) * scale
        close = np.abs(w - at(depth, *spot)) < 0.06
        twin = photo_colors(picture, *spot), np.where(close & (tilt > 0.3) & sure(tilt, spot), tilt, 0)
    return photo_colors(picture, *low), front, pose, score, twin


def paint(vertices, faces, normals, image, mask, others=None):
    """Devuelve colores RGB de 8 bits por vértice y un informe.

    ``others`` lleva más fotos del mismo objeto: {"atras": (imagen, máscara), "izquierda": ..., "derecha": ...}.
    """
    way, shift, alike = symmetry(vertices, normals)
    colors, front, pose, score, twin = look(vertices, normals, image, mask, plane=(way, shift) if alike > 0.2 else None)
    report, single = {}, float((front > 0).mean())

    def blend(extra, facing, trust):
        # Mezcla estrecha: una mezcla amplia de dos fotos que no encajan del todo se ve doble.
        nonlocal colors, front
        theirs = facing**8 * trust
        colors = colors + (extra - colors) * (theirs / np.maximum(front**8 + theirs, 1e-12))[:, None]
        front = np.maximum(front, facing)

    for name, (photo, shape) in (others or {}).items():
        extra, facing, where, match, _ = look(vertices, normals, photo, shape, SIDES[name], 40)
        report[name] = dict(silhouette_match=round(match, 4), azimuth=round(float(np.degrees(where[0])), 1), used=match >= FIT)
        if match < FIT:  # Mejor sin color que con el de otro objeto u otra postura.
            continue
        both = (front > 0.35) & (facing > 0.35)
        if both.sum() > 500:  # Iguala la luz con la primera foto en lo que ven las dos.
            gain = np.clip(np.median(colors[both], 0) / np.maximum(np.median(extra[both], 0), 1), 0.75, 1.35)
            extra = extra * gain
        blend(extra, facing, min(1.0, match / 0.8) ** 8)
    several, before = float((front > 0).mean()), front > 0
    if twin:
        blend(*twin, 0.004)  # Solo gana donde ninguna foto mira de frente.
    known = front > 0
    # El contorno de la foto mezcla objeto, brillos y fondo: se usa donde se ve, pero no para pintar lo oculto.
    filled = flow(vertices, normals, links(faces), colors, np.where(front > 0.3, front**4, 0))
    colors = filled + (colors - filled) * np.clip((front - 0.2) / 0.1, 0, 1)[:, None]
    return np.clip(colors + 0.5, 0, 255).astype(np.uint8), dict(
        silhouette_match=round(score, 4),
        azimuth=round(float(np.degrees(pose[0])), 1),
        elevation=round(float(np.degrees(pose[1])), 1),
        symmetry=round(alike, 3),
        from_image=round(single, 3),
        from_others=round(several - single, 3),
        from_symmetry=round(float((known & ~before).mean()), 3),
        guessed=round(float((~known).mean()), 3),
        others=report,
    )
