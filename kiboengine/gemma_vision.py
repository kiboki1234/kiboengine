"""La vista de Gemma 4 en el motor propio: una red de 27 capas que convierte una imagen en casillas que el modelo lee.

Sus pesos ocupan 1,1 GB, pero solo hace falta una capa cada vez: se leen del SSD mientras se calcula la anterior y se sueltan. En la
tarjeta basta con entre 60 y 130 MB según la imagen, así que la vista cabe junto al modelo en 4 GB. La aritmética es FP32 con los pesos publicados en BF16.
"""

import ctypes
import math
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from .core.gguf import header
from .gemma_gpu import GpuError

LEAST, MOST = 70, 280  # casillas de una imagen
LAYER = "v.blk.{}."
PARTS = "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"
NORMS = "ln1", "attn_post_norm", "ln2", "ffn_post_norm", "attn_q_norm", "attn_k_norm"


def shape(width, height, side):
    """Tamaño al que se lleva una imagen: conserva la forma y mide un número entero de casillas de ``side`` píxeles."""
    near = lambda x: max(side, math.floor(x / side + 0.5) * side)  # noqa: E731
    w, h, area = near(width), near(height), side * side
    if w * h > MOST * area:
        k = math.sqrt(width * height / (MOST * area))
        w, h = (max(side, math.floor(x / k / side) * side) for x in (width, height))
    elif w * h < LEAST * area:
        k = math.sqrt(LEAST * area / (width * height))
        w, h = (math.ceil(x * k / side) * side for x in (width, height))
    if w * h > MOST * area:  # una imagen muy alargada
        if w > h:
            w = max(side, MOST * area // h // side * side)
        else:
            h = max(side, MOST * area // w // side * side)
    return w, h


def readable(path):
    """Las opciones de una vista que este módulo sabe calcular, o None."""
    facts, info = header(path, strict=False)
    get = lambda key: facts.get("clip.vision." + key)  # noqa: E731
    kind = get("projector_type") or facts.get("clip.projector_type")  # el segundo, en archivos antiguos
    if kind != "gemma4v":
        return None
    layers = get("block_count")
    names = [LAYER.format(l) + p for l in range(layers) for p in PARTS] + ["mm.input_projection"]
    if any(info.get(n + ".weight", (0, 0, ""))[2] != "BF16" for n in names) or any(k.endswith((".input_max", ".output_max")) for k in info):
        return None  # comprimida o con topes: no es la publicada para este modelo
    return dict(layers=layers, heads=get("attention.head_count"), wide=get("embedding_length"), inner=get("feed_forward_length"), patch=get("patch_size"), out=get("projection_dim"), merge=get("projector.scale_factor") or 3, info=info)


class Bench:
    """La vista en la tarjeta. La imagen entra una vez y solo sale al final; por el camino solo llegan los pesos de cada capa."""

    scale = 1  # entre qué se dividen los parecidos de la atención
    BATCH = 256  # trozos de imagen por tanda en los productos anchos

    def __init__(self, card, wide, inner, heads, n):
        self.card, self.crew = card, card.crew
        self.wide, self.inner, self.heads, self.d, self.n = wide, inner, heads, wide // heads, n
        batch, desk, row = self.BATCH, self.crew.desk_bytes, 4 * -(-n // 8) * 8 + 4
        self.asks = min(n, (desk - 1024) // row // 32 * 32)  # preguntas por tanda en la atención
        if self.asks < min(n, 32):
            raise GpuError("La imagen es demasiado grande para la tarjeta")
        sizes = self.weights()
        sizes |= dict(x=4 * n * wide, a=4 * n * wide, b=4 * n * wide, parts=12 * n * wide, turn=4 * n * self.d)
        sizes |= dict(wides=4 * batch * max(3 * wide, 2 * inner), mids=4 * batch * inner)
        self.size = sum(-(-s // 256) * 256 for s in sizes.values())
        card.lend(self.size)
        try:
            at = self.base = self.crew.submit(card.alloc, self.size).result()
        except GpuError:
            card.lend(0)
            raise
        self.at = {}
        for name, s in sizes.items():
            self.at[name] = at
            at += -(-s // 256) * 256
        self.sinks = self.crew.desk
        self.inverse = self.sinks + 4 * self.asks
        self.scores = self.sinks + -(-8 * self.asks // 256) * 256

    def weights(self):
        """Bytes de los pesos de una capa."""
        wide, inner = self.wide, self.inner
        return dict(ask=6 * wide * wide, out=2 * wide * wide, up=4 * inner * wide, down=2 * wide * inner, norms=4 * (4 * wide + 3 * self.d))

    def begin(self, x, cos, sin):
        self.crew.upload(self.at["x"], x)
        self.crew.upload(self.at["turn"], np.stack([cos, sin]))

    def give(self):
        out = np.empty((self.count, self.wide), np.float32)
        self.crew.download(out, self.at["x"])
        return out

    def tile(self, x, w, y, rows, cols, n):
        self.crew.block("tile1", 256 * -(-rows // 64) * -(-n // 32), (x, w, 0, 0, y), (rows, cols, n))

    def settle(self, x, norm, add, y, eps):
        self.crew.block("settle", self.count, (x, self.at["norms"] + 4 * norm * self.wide, add, y), (self.count, self.wide, eps), 64)

    def load(self, matrices, norms):
        for name, parts in zip(("ask", "out", "up", "down"), (matrices[:3], matrices[3:4], matrices[4:6], matrices[6:]), strict=True):
            place = self.at[name]
            for part in parts:
                self.crew.upload(place, part)
                place += part.nbytes
        self.crew.upload(self.at["norms"], np.concatenate([*norms, np.ones(self.d, np.float32)]))

    def layer(self, matrices, norms, n, eps):
        """Una capa entera. ``norms``, en el orden de ``NORMS``."""
        self.load(matrices, norms)
        at, crew, wide, inner, eps, self.count = self.at, self.crew, self.wide, self.inner, ctypes.c_float(eps), n
        x, a, b = at["x"], at["a"], at["b"]
        self.settle(x, 0, 0, a, eps)
        for t in range(0, n, self.BATCH):
            m = min(self.BATCH, n - t)
            self.tile(a + 4 * t * wide, at["ask"], at["wides"], 3 * wide, wide, m)
            crew.block("split", 3 * m * self.heads, (at["wides"], at["norms"] + 16 * wide, at["turn"], at["parts"]), (m, t, n, self.heads, self.d, eps), 128)
        self.mix(n)
        crew.block("join", n * self.heads, (b, a), (n, self.heads, self.d), 128)
        self.tile(a, at["out"], b, wide, wide, n)
        self.settle(b, 1, x, x, eps)
        self.settle(x, 2, 0, a, eps)
        for t in range(0, n, self.BATCH):
            m = min(self.BATCH, n - t)
            self.tile(a + 4 * t * wide, at["up"], at["wides"], 2 * inner, wide, m)
            crew.block("gelu", inner * m, (at["wides"], at["mids"]), (inner * m, inner), 128)
            self.tile(at["mids"], at["down"], b + 4 * t * wide, wide, inner, m)
        self.settle(b, 3, x, x, eps)

    def mix(self, n):
        """Atención de cada cabeza por separado: todos los trozos se ven entre sí. De ``parts`` a ``b``.

        Usa los cálculos de la atención de textos. Allí cada palabra solo ve las anteriores, pero las preguntas de un mismo
        lugar ven lo mismo: aquí todas se ponen en el último.
        """
        crew, d, wide, last, each = self.crew, self.d, -(-n // 8) * 8, n - 1, self.asks
        crew.upload(self.sinks, np.full(each, -1e30, np.float32))
        step = 4 * n * d  # bytes de una cabeza
        for h in range(self.heads):
            q, k, v = (self.at["parts"] + (kind * self.heads + h) * step for kind in range(3))
            for t in range(0, n, each):
                m, skip = min(each, n - t), 4 * t * d
                blocks = -(-m // 32)
                crew.block("match", 256 * blocks * -(-n // 64), (q + skip, k, self.scores), (m, n, wide, d, each, last, 0, 1, 0))
                crew.block("weigh", 256 * blocks, (self.scores, self.sinks, self.inverse), (m, wide, each, last, 0, 0, ctypes.c_float(self.scale)))
                crew.block("mingle", 256 * -(-m // 128) * -(-d // 64), (self.scores, self.inverse, v, self.at["b"] + h * step + skip), (m, n, wide, d, each, last, 0, 0))

    def close(self):
        self.crew.submit(self.card.call, "cuMemFree_v2", ctypes.c_uint64(self.base)).result()
        self.card.lend(0)


class GemmaVision:
    """``model``: el motor de texto, que presta sus hilos y su tarjeta. ``path``: el archivo ``mmproj``."""

    EARLY = 3  # capas que se leen por adelantado
    bench_class, read, size = Bench, staticmethod(readable), staticmethod(shape)
    grid = None  # casillas a lo alto y a lo ancho, si el modelo lo necesita

    def __init__(self, model, path):
        self.model, self.path, self.set = model, Path(path), self.read(path)
        self.bench, self.error = None, ""
        self.times = {}  # segundos de cada parte en la última imagen
        model.number(self.path)  # se abre aquí, antes de que lean varios hilos a la vez
        self.hand = ThreadPoolExecutor(self.EARLY, "vista")

    def raw(self, *names):
        """Tensores enteros, leídos a la vez y sin pasar por la caché del sistema."""
        info = self.set["info"]
        found = [info[n + ".weight"] if n + ".weight" in info else info[n] for n in names]
        kinds = [dict(BF16=np.uint16, F16=np.float16, F32=np.float32)[kind] for _, _, kind in found]
        places = [(self.path, at, math.prod(size) * np.dtype(k).itemsize) for (at, size, _), k in zip(found, kinds, strict=True)]
        out = []
        for part, (_, size, _), kind in zip(self.model.pull(places), found, kinds, strict=True):
            part = part if part.ctypes.data % 4 == 0 else part.copy()
            out.append(part.view(kind).reshape(size))
        return out

    def layer(self, l):
        both = self.raw(*(LAYER.format(l) + p for p in (*PARTS, *NORMS)))
        return both[: len(PARTS)], both[len(PARTS) :]

    def count(self, name, begin):
        self.times[name] = self.times.get(name, 0) + time.perf_counter() - begin

    def fetch(self, f, *args):
        return self.hand.submit(f, *args)

    def on_card(self, name, function, *args):
        begin = time.perf_counter()
        out = self.model.card.crew.submit(function, *args).result()
        self.count(name, begin)
        return out

    def ready(self, n):
        """Abre el sitio de la tarjeta para ``n`` trozos, si hay. Sin él, todo va en el procesador."""
        card = self.model.card
        if self.bench and self.bench.card is not card:
            self.bench = None  # el modelo perdió la tarjeta, y con ella esa memoria
        if self.bench and self.bench.n < n:
            self.rest()
        if self.bench or self.error or card is None or card.crew is None:
            return
        try:
            self.bench = self.bench_class(card, self.set["wide"], self.set["inner"], self.set["heads"], n)
        except GpuError as exc:
            self.error = str(exc)

    def turns(self, rows, cols):
        """Giros de cada trozo: la primera mitad de cada cabeza por su columna y la segunda por su fila."""
        half = self.set["wide"] // self.set["heads"] // 2
        speed = 100.0 ** (-np.arange(0, half, 2, dtype=np.float32) / half)
        x, y = np.tile(np.arange(cols), rows), np.repeat(np.arange(rows), cols)
        angle = np.stack([x, y], 1)[:, :, None].astype(np.float32) * speed
        return np.cos(angle)[:, None], np.sin(angle)[:, None]

    @staticmethod
    def spin(x, cos, sin):
        """x: [n, cabezas, d]"""
        n, heads, d = x.shape
        a, b = x.reshape(n, heads, 2, 2, d // 4).transpose(3, 0, 1, 2, 4)
        return np.stack([a * cos - b * sin, a * sin + b * cos], 3).reshape(n, heads, d)

    def attention(self, x, matrices, norms, turns):
        m, (n, wide), heads = self.model, x.shape, self.set["heads"]
        d = wide // heads
        q, k, v = (a.reshape(n, heads, d) for a in m.linears(x, *((w, None) for w in matrices[:3])))
        q, k = (self.spin(m.rms(a, w), *turns) for a, w in ((q, norms[4]), (k, norms[5])))
        v = m.rms(v, np.ones(1, np.float32))
        q *= math.sqrt(d)  # el núcleo divide por esa raíz y Gemma no
        both, out = np.stack([q, k, v], 1), np.empty((n, wide), np.float32)
        m.lib.kibo_look(m.engine[1], both.ctypes.data, 1, n, heads, d, 0, None, None, out.ctypes.data)
        return m.linears(out, (matrices[3], None))[0]

    def mlp(self, x, matrices):
        m = self.model
        gate, up = m.linears(x, (matrices[4], None), (matrices[5], None))
        mid = np.empty_like(gate)
        m.lib.kibo_gelu(gate.ctypes.data, up.ctypes.data, gate.size, mid.ctypes.data)
        return m.linears(mid, (matrices[6], None))[0]

    def layer_here(self, x, matrices, norms, turns):
        """Una capa en el procesador. Cambia ``x``."""
        rms = self.model.rms
        x += rms(self.attention(rms(x, norms[0]), matrices, norms, turns), norms[1])
        x += rms(self.mlp(rms(x, norms[2]), matrices), norms[3])

    def start(self, image):
        """Los trozos de la imagen con su sitio, y cuántos hay a lo alto y a lo ancho."""
        side = self.set["patch"]
        size = shape(*image.size, side * self.set["merge"])
        if image.size != size:
            from PIL import Image

            image = image.resize(size, Image.BICUBIC)
        cols, rows = size[0] // side, size[1] // side
        x = np.asarray(image, np.float32) / np.float32(255) * 2 - 1
        x = np.ascontiguousarray(x.reshape(rows, side, cols, side, 3).transpose(0, 2, 4, 1, 3).reshape(rows * cols, -1))
        weight, place = self.raw("v.patch_embd", "v.position_embd")
        x = x @ weight.reshape(len(weight), -1).T
        x += np.tile(place[0, :cols], (rows, 1)) + np.repeat(place[1, :rows], cols, 0)
        return x, rows, cols

    def look(self, image):
        """``image``: imagen de Pillow en RGB. [casillas, ancho del modelo]"""
        w, h = self.size(*image.size, self.set["patch"] * self.set["merge"])
        self.ready(w * h // self.set["patch"] ** 2)
        try:
            return self.see(image)
        except GpuError as exc:  # la tarjeta falló a medias: se repite en el procesador
            self.bench, self.error = None, str(exc)
            return self.see(image)

    def see(self, image):
        m, s, self.times, bench = self.model, self.set, {}, self.bench
        coming = [self.fetch(self.layer, l) for l in range(min(self.EARLY, s["layers"]))]
        try:
            begin = time.perf_counter()
            x, rows, cols = self.start(image)
            turns = self.turns(rows, cols)
            self.count("preparar", begin)
            if bench:
                self.on_card("subir", bench.begin, x, *turns)
            for l in range(s["layers"]):
                begin = time.perf_counter()
                matrices, norms = coming.pop(0).result()
                self.count("disco", begin)
                if l + self.EARLY < s["layers"]:
                    coming.append(self.fetch(self.layer, l + self.EARLY))
                if bench:
                    m.card.touch()  # sin trabajo seguido la tarjeta se duerme y cuesta más despertarla
                    self.on_card("capas", bench.layer, matrices, norms, len(x), s.get("eps") or m.eps)
                else:
                    self.layer_here(x, matrices, norms, turns)
            if bench:
                x = self.on_card("bajar", bench.give)
        finally:
            wait([f for f in coming if not f.cancel()])
        out = self.finish(x, rows, cols)
        if not np.isfinite(out).all():
            raise ValueError("La imagen no dio un resultado válido")
        return out

    def finish(self, x, rows, cols):
        """De los trozos a las casillas que lee el modelo."""
        m, s = self.model, self.set
        k, wide = s["merge"], s["wide"]
        x = x.reshape(rows // k, k, cols // k, k, wide).mean((1, 3), dtype=np.float32).reshape(-1, wide) * np.float32(math.sqrt(wide))
        if "v.std_bias" in s["info"]:
            bias, scale = self.raw("v.std_bias", "v.std_scale")
            x = (x - bias) * scale
        x = np.ascontiguousarray(x, np.float32)
        return m.linears(m.rms(x, np.ones(1, np.float32)), (self.raw("mm.input_projection")[0], None))[0]

    def rest(self):
        """Devuelve el sitio de la tarjeta."""
        bench, self.bench = self.bench, None
        if bench and self.model.card:
            try:
                bench.close()
            except GpuError as exc:
                self.error = str(exc)

    def close(self):
        self.rest()
        self.hand.shutdown()
