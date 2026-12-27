"""Extrae la superficie consultando solo las celdas que la tocan y escribe GLB y vista previa."""

import json
import struct

import numpy as np
import torch
import torch.nn.functional as F

CORNERS = torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
NEAR = 0.95  # Junto a la superficie, aunque ninguna esquina cambie de signo.
BOUND = 1.005


def flat(cells, n):
    return (cells[:, 0] * n + cells[:, 1]) * n + cells[:, 2]


def unflat(ids, n):
    return torch.stack((ids // (n * n), ids // n % n, ids % n), 1)


class Grid:
    """Valores en las esquinas de una rejilla de n celdas por lado, calculados a demanda."""

    def __init__(self, query, n):
        self.query, self.n = query, n
        self.value = torch.full(((n + 1) ** 3,), float("nan"))
        self.seen = torch.zeros(n**3, dtype=torch.bool)
        self.cells, self.corners = [], []

    def corner_ids(self, cells):
        return torch.stack([flat(cells + c, self.n + 1) for c in CORNERS], 1)

    def add(self, cells):
        """Evalúa las esquinas que falten y devuelve los valores de cada celda."""
        self.seen[flat(cells, self.n)] = True
        ids = self.corner_ids(cells)
        need = torch.zeros(len(self.value), dtype=torch.bool)
        need[ids.flatten()] = True
        need &= self.value.isnan()
        need = need.nonzero()[:, 0]
        if len(need):
            found = self.query(unflat(need, self.n + 1).float() * (2 * BOUND / self.n) - BOUND)
            if not torch.isfinite(found).all():
                raise FloatingPointError("El decodificador produjo valores no válidos")
            self.value[need] = found.cpu().float()
        corner = self.value[ids]
        self.cells.append(cells)
        self.corners.append(corner)
        return corner

    def follow(self, cells):
        """Añade celdas vecinas mientras la superficie salga de las ya evaluadas."""
        while len(cells):
            inside = self.add(cells) > 0
            found = []
            for axis in range(3):
                for side in (0, 1):
                    face = inside[:, CORNERS[:, axis] == side]
                    crossed = face.any(1) & ~face.all(1)
                    near = cells[crossed].clone()
                    near[:, axis] += 2 * side - 1
                    found.append(near[(near[:, axis] >= 0) & (near[:, axis] < self.n)])
            ids = flat(torch.cat(found), self.n)
            cells = unflat(ids[~self.seen[ids]].unique(), self.n)


def surface(query, resolution=512, base=64):
    """Devuelve (vértices, triángulos). ``query`` da valores positivos dentro del objeto."""
    n = min(base, resolution)
    if resolution % n or (resolution // n) & (resolution // n - 1):
        raise ValueError("La resolución debe ser 64, 128, 256 o 512")
    grid = Grid(query, n)
    grid.follow(unflat(torch.arange(n**3), n))
    while n < resolution:
        corner, cells = torch.cat(grid.corners), torch.cat(grid.cells)
        inside = corner > 0
        keep = (inside.any(1) & ~inside.all(1)) | (corner.abs().amin(1) < NEAR)
        cells = cells[keep]
        if 2 * n < resolution:
            mask = torch.zeros(1, 1, n, n, n)
            mask[0, 0, cells[:, 0], cells[:, 1], cells[:, 2]] = 1
            cells = F.max_pool3d(mask, 3, 1, 1)[0, 0].nonzero()
        n *= 2
        del grid
        grid = Grid(query, n)
        grid.follow((cells[:, None] * 2 + CORNERS).flatten(0, 1))
    return nets(torch.cat(grid.cells), torch.cat(grid.corners), n)


def nets(cells, corner, n):
    """Surface nets: un vértice por celda cruzada y un cuadrilátero por arista cruzada."""
    inside = corner > 0
    keep = inside.any(1) & ~inside.all(1)
    order = flat(cells[keep], n).argsort()
    cells, corner, inside = (x[keep][order] for x in (cells, corner, inside))
    if not len(cells):
        raise ValueError("El modelo no produjo ninguna superficie")
    total, hits = torch.zeros(len(cells), 3), torch.zeros(len(cells), 1)
    for a, b in EDGES:
        cross = inside[:, a] != inside[:, b]
        va, vb = corner[cross, a, None], corner[cross, b, None]
        total[cross] += CORNERS[a] + va / (va - vb) * (CORNERS[b] - CORNERS[a])
        hits[cross] += 1
    vertices = (cells + total / hits) * (2 * BOUND / n) - BOUND
    ids, faces = flat(cells, n), []
    for axis in range(3):
        u, v = torch.eye(3, dtype=torch.long)[[(axis + 1) % 3, (axis + 2) % 3]]
        far = 4 >> axis
        cross = (inside[:, 0] != inside[:, far]) & (cells[:, (axis + 1) % 3] > 0)
        cross &= cells[:, (axis + 2) % 3] > 0
        c, positive = cells[cross], inside[cross, 0]
        quad = torch.stack(
            [torch.searchsorted(ids, flat(x, n)) for x in (c, c - u, c - u - v, c - v)], 1
        )
        quad[~positive] = quad[~positive].flip(1)
        faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    return vertices.numpy(), torch.cat(faces).numpy()


def normals(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    face = np.cross(b - a, c - a)
    out = np.stack(
        [
            np.bincount(faces.T.ravel(), np.tile(face[:, i], 3), len(vertices))
            for i in range(3)
        ],
        1,
    )
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(length > 0, out / np.maximum(length, 1e-30), [0, 1, 0]).astype(np.float32)


def linear_color(colors):
    """glTF guarda los colores por vértice en luz lineal, no en sRGB."""
    x = np.arange(256) / 255
    table = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    table = (table * 65535 + 0.5).astype("<u2")
    return np.concatenate((table[colors], np.full((len(colors), 1), 65535, "<u2")), 1)


def write_glb(path, vertices, faces, colors=None):
    vertices = vertices.astype("<f4")
    parts = [vertices, normals(vertices, faces).astype("<f4"), faces.astype("<u4")]
    names, base = dict(POSITION=0, NORMAL=1), 0.75
    if colors is not None:
        parts.append(linear_color(colors))
        names["COLOR_0"], base = 3, 1
    data = b"".join(x.tobytes() for x in parts)
    views, start = [], 0
    for x, target in zip(parts, (34962, 34962, 34963, 34962), strict=False):
        views.append(dict(buffer=0, byteOffset=start, byteLength=x.nbytes, target=target))
        start += x.nbytes
    n = len(vertices)
    bounds = dict(min=vertices.min(0).tolist(), max=vertices.max(0).tolist())
    material = dict(
        pbrMetallicRoughness=dict(
            baseColorFactor=[base, base, base, 1], metallicFactor=0, roughnessFactor=0.7
        )
    )
    scene = dict(
        asset=dict(version="2.0", generator="KiboEngine"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        materials=[material],
        meshes=[dict(primitives=[dict(attributes=names, indices=2, material=0)])],
        accessors=[
            dict(bufferView=0, componentType=5126, count=n, type="VEC3", **bounds),
            dict(bufferView=1, componentType=5126, count=n, type="VEC3"),
            dict(bufferView=2, componentType=5125, count=faces.size, type="SCALAR"),
        ],
        bufferViews=views,
        buffers=[dict(byteLength=len(data))],
    )
    if colors is not None:
        scene["accessors"].append(
            dict(bufferView=3, componentType=5123, normalized=True, count=n, type="VEC4")
        )
    text = json.dumps(scene).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0") + data)


def preview(path, vertices, faces, size=480, colors=None):
    """Cuatro vistas sombreadas, sin tarjeta gráfica ni programas externos."""
    from PIL import Image

    shade = normals(vertices, faces)
    center = (vertices.max(0) + vertices.min(0)) / 2
    scale = 0.46 * size / max(np.linalg.norm(vertices - center, axis=1).max(), 1e-6)
    # Más puntos que píxeles: vértices y muestras dentro de cada triángulo.
    tint = np.full((len(vertices), 3), 255.0) if colors is None else colors.astype(float)
    points, normal, paint = [vertices], [shade], [tint]
    longest = max(np.ptp(vertices[faces[:20000]], axis=1).max() * scale, 1)
    # Una malla muy densa ya cubre los píxeles: se limita a unos 6 millones de puntos.
    steps = int(max(1, min(np.ceil(longest * 1.5), 8, np.sqrt(12e6 / len(faces)))))
    for i in range(steps):
        for j in range(steps - i):
            w = np.array([i + 1 / 3, j + 1 / 3, 0]) / steps
            w[2] = 1 - w[0] - w[1]
            points.append(np.einsum("nij,i->nj", vertices[faces], w))
            normal.append(np.einsum("nij,i->nj", shade[faces], w))
            paint.append(np.einsum("nij,i->nj", tint[faces], w))
    points, normal = np.concatenate(points) - center, np.concatenate(normal)
    paint = np.concatenate(paint)
    dark, bright = (0.24, 0.7) if colors is None else (0.6, 0.45)
    sheet = np.full((size, 4 * size, 3), 245, np.uint8)
    light = np.array([0.35, 0.6, 0.72])
    for view, degrees in enumerate((0, 90, 180, 270)):
        a = np.radians(degrees + 20)
        turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        p, q = points @ turn.T, normal @ turn.T
        x = np.clip((p[:, 0] * scale + size / 2).astype(int), 0, size - 1)
        y = np.clip((size / 2 - p[:, 1] * scale).astype(int), 0, size - 1)
        order = np.argsort(p[:, 2], kind="stable")  # El más cercano se escribe al final.
        value = paint * (dark + bright * np.clip(q @ light, 0, 1))[:, None]
        tile = sheet[:, view * size : (view + 1) * size]
        tile[y[order], x[order]] = np.minimum(value[order], 255).astype(np.uint8)
    Image.fromarray(sheet).save(path)
