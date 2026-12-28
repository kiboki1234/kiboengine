"""La vista de Unlimited-OCR: dos redes que miran una página, SAM y CLIP, y una capa que las une.

Solo usa NumPy. Los pesos se leen del SSD capa a capa y se sueltan, así que no ocupan RAM entre páginas.
La aritmética es FP32 con los pesos publicados en BF16.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

PATCH, CELL = 16, 64  # píxeles de un trozo de SAM y de una casilla final
MOST = 32  # recortes de una página, como mucho


def cubic(x):
    """El filtro bicúbico de Pillow, que PyTorch usa al reducir con antialias."""
    x, a = np.abs(x), -0.5
    return np.where(x < 1, ((a + 2) * x - (a + 3)) * x * x + 1, np.where(x < 2, (((x - 5) * x + 8) * x - 4) * a, 0.0))


def smaller(old, new):
    """Matriz [new, old] que cambia el tamaño de una fila con el filtro bicúbico."""
    scale = old / new
    wide = max(scale, 1.0)
    center = (np.arange(new) + 0.5) * scale
    out = np.zeros((new, old))
    for i, c in enumerate(center):
        a, b = max(int(c - 2 * wide + 0.5), 0), min(int(c + 2 * wide + 0.5), old)
        w = cubic((np.arange(a, b) + 0.5 - c) / wide)
        out[i, a:b] = w / w.sum()
    return out.astype(np.float32)


def resized(grid, size):
    """Una rejilla de posiciones [n, n, d] llevada a [size, size, d]."""
    if len(grid) == size:
        return grid
    m = smaller(len(grid), size)
    return np.einsum("ia,jb,abd->ijd", m, m, grid, optimize=True).astype(np.float32)


def stretched(table, size):
    """Tabla de distancias [n, d] interpolada en línea recta a ``size`` filas."""
    n = len(table)
    if n == size:
        return table
    at = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1)
    low = at.astype(int)
    high, part = np.minimum(low + 1, n - 1), (at - low)[:, None].astype(np.float32)
    return table[low] * (1 - part) + table[high] * part


def gelu(x):
    """GELU exacta. La función de error, con un polinomio de error menor de 1,5e-7."""
    z = np.abs(x) * np.float32(1 / math.sqrt(2))
    t = 1 / (1 + np.float32(0.3275911) * z)
    p = t * (np.float32(0.254829592) + t * (np.float32(-0.284496736) + t * (np.float32(1.421413741) + t * (np.float32(-1.453152027) + t * np.float32(1.061405429)))))
    erf = 1 - p * np.exp(-z * z)
    return np.float32(0.5) * x * (1 + np.copysign(erf, x))


def quick_gelu(x):
    return x / (1 + np.exp(np.float32(-1.702) * x))


def softmax(x):
    x -= x.max(-1, keepdims=True)
    np.exp(x, x)
    x /= x.sum(-1, keepdims=True)
    return x


def normal(x, weight, bias, eps):
    mean = x.mean(-1, keepdims=True)
    y = x - mean
    var = np.mean(y * y, -1, keepdims=True)
    y /= np.sqrt(var + eps)
    return y * weight + bias


class Vision:
    """``reader`` abre los pesos. ``progress(hechas, total)`` se llama al terminar cada capa."""

    def __init__(self, reader, threads=None, progress=None):
        self.reader, self.progress = reader, progress
        self.pool = ThreadPoolExecutor(threads or max(2, (os.cpu_count() or 4) // 2), "vista")
        info = reader.files.info
        self.sam = sum(k.startswith("model.sam_model.blocks.") and k.endswith("norm1.weight") for k in info)
        self.clip = sum(k.startswith("model.vision_model.transformer.layers.") and k.endswith("norm1.weight") for k in info)
        self.heads = reader.cfg["vision_config"]["width"]["sam_vit_b"]["heads"], reader.cfg["vision_config"]["width"]["clip-l-14-224"]["heads"]
        self.globals = set(reader.cfg["vision_config"]["width"]["sam_vit_b"]["global_attn_indexes"])

    def close(self):
        self.pool.shutdown()

    def get(self, *names):
        return [self.reader.floats("model." + n) for n in names]

    def spread(self, f, x):
        """Aplica ``f`` por partes en varios hilos."""
        flat = x.reshape(-1, x.shape[-1])
        out, step = np.empty_like(flat), max(1, -(-len(flat) // (4 * self.pool._max_workers)))

        def part(a):
            out[a : a + step] = f(flat[a : a + step])

        list(self.pool.map(part, range(0, len(flat), step)))
        return out.reshape(x.shape)

    def linear(self, x, name):
        weight, bias = self.get(name + ".weight", name + ".bias")
        y = x.reshape(-1, x.shape[-1]) @ weight.T
        y += bias
        return y.reshape(*x.shape[:-1], -1)

    def norm(self, x, name, eps):
        weight, bias = self.get(name + ".weight", name + ".bias")
        return self.spread(lambda part: normal(part, weight, bias, eps), x)

    # ----- SAM -----

    def look(self, x, name, heads, size=None):
        """Atención de todos con todos. x: [grupos, n, d]. ``size``: lado de la rejilla, con distancias relativas."""
        b, n, wide = x.shape
        d = wide // heads
        q, k, v = self.linear(x, name + (".qkv" if size else ".qkv_proj")).reshape(b, n, 3, heads, d).transpose(2, 0, 3, 1, 4)
        if size:
            place = np.arange(size)[:, None] - np.arange(size)[None] + size - 1
            tall, broad = (stretched(t, 2 * size - 1)[place] for t in self.get(name + ".rel_pos_h", name + ".rel_pos_w"))  # [lado, lado, d]
        out = np.empty((b, heads, n, d), np.float32)

        def one(at):
            g, h = at
            score = (q[g, h] * np.float32(d**-0.5)) @ k[g, h].T
            if size:
                grid = q[g, h].reshape(size, size, d)
                rows = grid @ tall.transpose(0, 2, 1)  # [alto, ancho, lado]
                cols = (grid.transpose(1, 0, 2) @ broad.transpose(0, 2, 1)).transpose(1, 0, 2)
                score.reshape(size, size, size, size)[:] += rows[:, :, :, None] + cols[:, :, None, :]
            out[g, h] = softmax(score) @ v[g, h]

        list(self.pool.map(one, np.ndindex(b, heads)))
        return self.linear(out.transpose(0, 2, 1, 3).reshape(b, n, wide), name + (".proj" if size else ".out_proj"))

    def windows(self, x, size):
        """Parte [b, h, w, d] en cuadros de ``size``, con relleno."""
        b, h, w, d = x.shape
        ph, pw = -h % size, -w % size
        x = np.pad(x, ((0, 0), (0, ph), (0, pw), (0, 0)))
        rows, cols = (h + ph) // size, (w + pw) // size
        return x.reshape(b, rows, size, cols, size, d).transpose(0, 1, 3, 2, 4, 5).reshape(-1, size * size, d), (rows, cols)

    def joined(self, x, size, grid, shape):
        b, h, w, d = shape
        rows, cols = grid
        return x.reshape(b, rows, cols, size, size, d).transpose(0, 1, 3, 2, 4, 5).reshape(b, rows * size, cols * size, d)[:, :h, :w]

    def conv(self, x, weight, stride):
        """Convolución de 3 por 3 sin sesgo, con un píxel de borde. x: [b, h, w, c]"""
        out, c = weight.shape[:2]
        x = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        h, w = ((n - 3) // stride + 1 for n in x.shape[1:3])
        y = np.zeros((len(x), h, w, out), np.float32)
        for i in range(3):
            for j in range(3):
                part = x[:, i : i + stride * (h - 1) + 1 : stride, j : j + stride * (w - 1) + 1 : stride]
                y += (part.reshape(-1, c) @ weight[:, :, i, j].T).reshape(y.shape)
        return y

    def shapes(self, images):
        """SAM. images: [b, 3, lado, lado] -> [b, lado/64, lado/64, 1024]"""
        b, _, side, _ = images.shape
        n, p = side // PATCH, "sam_model."
        weight, bias, place = self.get(p + "patch_embed.proj.weight", p + "patch_embed.proj.bias", p + "pos_embed")
        x = images.reshape(b, 3, n, PATCH, n, PATCH).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 3 * PATCH * PATCH)
        x = (x @ weight.reshape(len(weight), -1).T + bias).reshape(b, n, n, -1) + resized(place[0], n)
        for l in range(self.sam):
            name, y = f"{p}blocks.{l}.", None
            y = self.norm(x, name + "norm1", 1e-6)
            if l in self.globals:
                y = self.look(y.reshape(b, n * n, -1), name + "attn", self.heads[0], n).reshape(x.shape)
            else:
                parts, grid = self.windows(y, 14)
                y = self.joined(self.look(parts, name + "attn", self.heads[0], 14), 14, grid, x.shape)
            x = x + y
            y = self.linear(self.norm(x, name + "norm2", 1e-6), name + "mlp.lin1")
            x += self.linear(self.spread(gelu, y), name + "mlp.lin2")
            self.step()
        first, second, two, three = self.get(p + "neck.0.weight", p + "neck.2.weight", p + "net_2.weight", p + "net_3.weight")
        x = (x.reshape(-1, x.shape[-1]) @ first.reshape(first.shape[:2]).T).reshape(b, n, n, -1)
        x = self.norm(x, p + "neck.1", 1e-6)
        x = self.norm(self.conv(x, second, 1), p + "neck.3", 1e-6)
        return self.conv(self.conv(x, two, 2), three, 2)

    # ----- CLIP -----

    def meaning(self, seen):
        """CLIP, que parte de lo que vio SAM. [b, n, n, 1024] -> [b, n·n, 1024]"""
        b, n, _, d = seen.shape
        p = "vision_model."
        start, place = self.get(p + "embeddings.class_embedding", p + "embeddings.position_embedding.weight")
        side = math.isqrt(len(place) - 1)
        place = np.concatenate([place[:1], resized(place[1:].reshape(side, side, d), n).reshape(-1, d)])
        x = np.concatenate([np.broadcast_to(start, (b, 1, d)), seen.reshape(b, n * n, d)], 1) + place
        x = self.norm(x, p + "pre_layrnorm", 1e-5)
        for l in range(self.clip):
            name = f"{p}transformer.layers.{l}."
            x = x + self.look(self.norm(x, name + "layer_norm1", 1e-5), name + "self_attn", self.heads[1])
            y = self.linear(self.norm(x, name + "layer_norm2", 1e-5), name + "mlp.fc1")
            x += self.linear(self.spread(quick_gelu, y), name + "mlp.fc2")
            self.step()
        return x[:, 1:]

    def step(self):
        self.done += 1
        if self.progress:
            self.progress(self.done, self.total)

    def features(self, images):
        """[b, 3, lado, lado] -> [b, n, n, h], una casilla por cada cuadro de 64 píxeles."""
        seen = self.shapes(images)
        b, n = seen.shape[:2]
        both = np.concatenate([self.meaning(seen), seen.reshape(b, n * n, -1)], -1)
        return self.linear(both, "projector.layers").reshape(b, n, n, -1)

    def page(self, whole, crops=None, shape=(1, 1), at_once=4):
        """Lo que el modelo lee en lugar de una imagen: los recortes, la página entera y un separador, por filas."""
        packs = [] if crops is None else [crops[i : i + at_once] for i in range(0, len(crops), at_once)]
        self.done, self.total = 0, (self.sam + self.clip) * (1 + len(packs))
        line, end = self.get("image_newline", "view_seperator")

        def rows(grid):
            return np.concatenate([grid, np.broadcast_to(line, (len(grid), 1, len(line)))], 1).reshape(-1, len(line))

        out = []
        if packs:
            wide, tall = shape
            parts = np.concatenate([self.features(p) for p in packs])
            n, h = parts.shape[1], parts.shape[-1]
            out.append(rows(parts.reshape(tall, wide, n, n, h).transpose(0, 2, 1, 3, 4).reshape(tall * n, wide * n, h)))
        out += [rows(self.features(whole[None])[0]), end[None]]
        return np.concatenate(out)


# ----- De una imagen a números -----


def layout(width, height, side=640, most=MOST):
    """Cuántos recortes, a lo ancho y a lo alto, se parecen más a la página."""
    shapes = sorted({(i, j) for i in range(1, most + 1) for j in range(1, most + 1) if 2 <= i * j <= most}, key=lambda s: s[0] * s[1])
    best, least = (1, 1), math.inf
    for shape in shapes:
        off = abs(width / height - shape[0] / shape[1])
        if off < least or (off == least and width * height > 0.5 * side * side * shape[0] * shape[1]):
            best, least = shape, off
    return best


def pixels(image):
    return np.asarray(image, np.float32).transpose(2, 0, 1) / np.float32(127.5) - 1


def prepare(image, detail=False):
    """(página de 1.024 píxeles, recortes de 640 o None, forma). ``detail``: añade los recortes."""
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")
    whole, crops, shape = pixels(ImageOps.pad(image, (1024, 1024), color=(127, 127, 127))), None, (1, 1)
    if detail and max(image.size) > 640:
        shape = wide, tall = layout(*image.size)
        big = image.resize((640 * wide, 640 * tall))
        crops = np.stack([pixels(big.crop((640 * i, 640 * j, 640 * (i + 1), 640 * (j + 1)))) for j in range(tall) for i in range(wide)])
    return whole, crops, shape
