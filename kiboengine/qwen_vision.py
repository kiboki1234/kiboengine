"""La vista de Qwen3.5 y 3.6 en el motor propio: 27 capas que convierten una imagen en casillas que el modelo lee.

Funciona como la de Gemma (``gemma_vision.py``): los pesos se leen del SSD capa a capa y, si hay tarjeta, la imagen entra una vez y
solo sale al final. Los pesos publicados son FP16 y la aritmética es FP32.
"""

import ctypes
import math

import numpy as np

from .core.gguf import header
from .gemma_vision import LAYER, Bench, GemmaVision

LEAST, MOST = 64, 1024  # casillas de una imagen, de 32 x 32 píxeles. El modelo admite más, pero cada una tarda en leerse como una palabra
MATRICES = "attn_qkv", "attn_out", "ffn_up", "ffn_down"
PLAIN = "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias", "attn_qkv.bias", "attn_out.bias", "ffn_up.bias", "ffn_down.bias"


def shape(width, height, side):
    """Tamaño al que se lleva una imagen: conserva la forma y mide un número entero de casillas de ``side`` píxeles."""
    w, h, area = round(width / side) * side, round(height / side) * side, side * side
    if w * h > MOST * area:
        k = math.sqrt(width * height / (MOST * area))
        w, h = (max(side, math.floor(x / k / side) * side) for x in (width, height))
    elif w * h < LEAST * area:
        k = math.sqrt(LEAST * area / (width * height))
        w, h = (math.ceil(x * k / side) * side for x in (width, height))
    if w * h > MOST * area:  # una imagen muy alargada
        w, h = (min(w, MOST * side), side) if w > h else (side, min(h, MOST * side))
    return w, h


def readable(path):
    """Las opciones de una vista que este módulo sabe calcular, o None."""
    facts, info = header(path, strict=False)
    get = lambda key, other=None: facts.get("clip.vision." + key, other)  # noqa: E731
    if (get("projector_type") or facts.get("clip.projector_type")) != "qwen3vl_merger" or any(get("is_deepstack_layers", ())):
        return None
    layers, merge, wide, heads, inner = get("block_count"), get("spatial_merge_size", 2), get("embedding_length"), get("attention.head_count"), get("feed_forward_length")
    names = [LAYER.format(l) + p for l in range(layers) for p in MATRICES] + ["mm.0", "mm.2", "v.patch_embd"]
    if any(info.get(n + ".weight", (0, 0, ""))[2] != "F16" for n in names) or "v.patch_embd.weight.1" not in info:
        return None  # comprimida: no es la publicada para este modelo
    if wide % 32 or inner % 16 or wide // heads % 8:
        return None
    return dict(layers=layers, heads=heads, wide=wide, inner=inner, patch=get("patch_size"), out=get("projection_dim"), merge=merge, eps=get("attention.layer_norm_epsilon"), info=info)


class QwenBench(Bench):
    def __init__(self, card, wide, inner, heads, n):
        self.scale = (wide // heads) ** -0.5
        super().__init__(card, wide, inner, heads, n)

    def weights(self):
        wide, inner = self.wide, self.inner
        return dict(ask=6 * wide * wide, out=2 * wide * wide, up=2 * inner * wide, down=2 * wide * inner, norms=4 * (9 * wide + inner))

    def tile(self, x, w, y, rows, cols, n):
        self.crew.block("tile5", 256 * -(-rows // 64) * -(-n // 32), (x, w, 0, 0, y), (rows, cols, n))

    def layer(self, matrices, plain, n, eps):
        at, crew, wide, inner, self.count = self.at, self.crew, self.wide, self.inner, n
        for name, part in zip(("ask", "out", "up", "down"), matrices, strict=True):
            crew.upload(at[name], part)
        crew.upload(at["norms"], np.concatenate(plain))
        x, a, b, eps = at["x"], at["a"], at["b"], ctypes.c_float(eps)
        one, two, ask, out, up, down = (at["norms"] + 4 * p for p in (0, 2 * wide, 4 * wide, 7 * wide, 8 * wide, 8 * wide + inner))
        crew.block("poise", n, (x, one, a), (n, wide, eps), 64)
        for t in range(0, n, self.BATCH):
            m = min(self.BATCH, n - t)
            self.tile(a + 4 * t * wide, at["ask"], at["wides"], 3 * wide, wide, m)
            crew.block("allot", 3 * m * self.heads, (at["wides"], ask, at["turn"], at["parts"]), (m, t, n, self.heads, self.d), 128)
        self.mix(n)
        crew.block("join", n * self.heads, (b, a), (n, self.heads, self.d), 128)
        self.tile(a, at["out"], b, wide, wide, n)
        crew.block("hoard", n * wide, (x, b, out), (n * wide, wide), 128)
        crew.block("poise", n, (x, two, a), (n, wide, eps), 64)
        for t in range(0, n, self.BATCH):
            m = min(self.BATCH, n - t)
            self.tile(a + 4 * t * wide, at["up"], at["wides"], inner, wide, m)
            crew.block("bulge", inner * m, (at["wides"], up), (inner * m, inner), 128)
            self.tile(at["wides"], at["down"], b + 4 * t * wide, wide, inner, m)
        crew.block("hoard", n * wide, (x, b, down), (n * wide, wide), 128)


class QwenVision(GemmaVision):
    bench_class, read = QwenBench, staticmethod(readable)
    size = staticmethod(shape)

    def layer(self, l):
        both = self.raw(*(LAYER.format(l) + p for p in (*MATRICES, *PLAIN)))
        return both[: len(MATRICES)], both[len(MATRICES) :]

    def turns(self, rows, cols):
        """Giros de cada trozo: por su fila y por su columna, cada uno en un cuarto de la cabeza."""
        half, k = self.set["wide"] // self.set["heads"] // 2, self.set["merge"]
        speed = np.float32(1) / np.float32(10000) ** (np.arange(0, half, 2, dtype=np.float32) / half)
        spot = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), -1)
        angle = (self.blocks(spot, k)[:, :, None].astype(np.float32) * speed).reshape(rows * cols, half)
        return np.cos(angle), np.sin(angle)

    @staticmethod
    def blocks(x, k):
        """[filas, columnas, …] en una lista: los ``k`` x ``k`` trozos de cada casilla van seguidos."""
        rows, cols, *rest = x.shape
        return np.ascontiguousarray(x.reshape(rows // k, k, cols // k, k, *rest).swapaxes(1, 2)).reshape(rows * cols, *rest)

    def start(self, image):
        s = self.set
        side, wide = s["patch"], s["wide"]
        size = shape(*image.size, side * s["merge"])
        if image.size != size:
            from PIL import Image

            image = image.resize(size, Image.BICUBIC)
        cols, rows = size[0] // side, size[1] // side
        x = np.asarray(image, np.float32) / np.float32(255) * 2 - 1
        x = self.blocks(x.reshape(rows, side, cols, side, 3).transpose(0, 2, 4, 1, 3), s["merge"]).reshape(rows * cols, -1)
        one, two, bias, place = self.raw("v.patch_embd", "v.patch_embd.weight.1", "v.patch_embd.bias", "v.position_embd")
        x = x @ (one.astype(np.float32) + two.astype(np.float32)).reshape(wide, -1).T + bias  # una foto son dos fotogramas iguales
        x += self.blocks(self.stretch(place, rows, cols), s["merge"])
        self.grid = rows // s["merge"], cols // s["merge"]
        return np.ascontiguousarray(x, np.float32), rows, cols

    @staticmethod
    def stretch(place, rows, cols):
        """Los sitios aprendidos, para una cuadrícula cuadrada, llevados a la forma de la imagen."""
        side = math.isqrt(len(place))
        place = place.reshape(side, side, -1)

        def spots(n):
            at = np.linspace(0, side - 1, n, dtype=np.float32)
            low = at.astype(np.int64)
            return low, np.minimum(low + 1, side - 1), (at - low)[:, None]

        (t, b, down), (l, r, right) = spots(rows), spots(cols)
        top, low = (place[v][:, l] * (1 - right) + place[v][:, r] * right for v in (t, b))
        return top * (1 - down[:, None]) + low * down[:, None]

    @staticmethod
    def poise(x, w, b, eps):
        x = x - x.mean(1, keepdims=True)
        return x / np.sqrt((x * x).mean(1, keepdims=True) + np.float32(eps)) * w + b

    def layer_here(self, x, matrices, plain, turns):
        """Una capa en el procesador. Cambia ``x``."""
        m, eps, (n, wide), heads = self.model, self.set["eps"], x.shape, self.set["heads"]
        d, (cos, sin) = wide // heads, (t[:, None] for t in turns)
        ask, out, up, down = (w.astype(np.float32).T for w in matrices)
        w1, b1, w2, b2, asks, outs, ups, downs = plain
        both = np.ascontiguousarray(self.poise(x, w1, b1, eps) @ ask + asks).reshape(n, 3, heads, d)
        a, b = both[:, :2, :, : d // 2].copy(), both[:, :2, :, d // 2 :].copy()
        cos, sin = cos[:, None], sin[:, None]
        both[:, :2, :, : d // 2], both[:, :2, :, d // 2 :] = a * cos - b * sin, b * cos + a * sin
        seen = np.empty((n, wide), np.float32)
        m.lib.kibo_look(m.engine[1], both.ctypes.data, 1, n, heads, d, 0, None, None, seen.ctypes.data)
        x += seen @ out + outs
        mid = self.poise(x, w2, b2, eps) @ up + ups
        mid = np.ascontiguousarray(mid, np.float32)
        ones = np.ones_like(mid)  # con nombre: tiene que seguir viva durante la llamada
        m.lib.kibo_gelu(mid.ctypes.data, ones.ctypes.data, mid.size, mid.ctypes.data)
        x += mid @ down + downs

    def finish(self, x, rows, cols):
        m, s = self.model, self.set
        w, b, one, first, two, second = self.raw("v.post_ln.weight", "v.post_ln.bias", "mm.0", "mm.0.bias", "mm.2", "mm.2.bias")
        x = self.poise(x, w, b, s["eps"]).reshape(-1, s["merge"] ** 2 * s["wide"])
        x = np.ascontiguousarray(x @ one.astype(np.float32).T + first, np.float32)
        m.lib.kibo_curve(m.engine[1], x.ctypes.data, x.size, 0)
        return np.ascontiguousarray(x @ two.astype(np.float32).T + second, np.float32)
