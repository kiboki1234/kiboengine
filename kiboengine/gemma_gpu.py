"""La parte fija de Gemma 4 en una GPU NVIDIA: atención, parte densa y puntuaciones, para un token.

La CPU calcula mientras tanto los expertos. Las claves y los valores están en los dos sitios: si la tarjeta
falla o no tiene sitio, la CPU sigue desde el mismo punto.
"""

import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import reading
from .swarm_gpu import MIB, ROWS, TILE, GpuError, Vigil
from .swarm_gpu import TOKENS as WIDTH

KERNELS = "flip", "flat4", "flat6", "gelu", "heads", "keep", "score", "peak", "soft", "blend", "shrink", "crowd", "narrow", "vigil"
CHUNK, TOKENS = 32 * MIB, 64
CALLS = "cuLaunchKernel", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuStreamQuery", "cuCtxSetCurrent"


class Board(ctypes.Structure):
    """Lo que el núcleo necesita para usar la tarjeta sin pasar por Python. Igual que Board en swarm.cpp."""

    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("launch", "upload", "download", "query", "current", "context")),
        *((k, ctypes.c_void_p) for k in KERNELS),
        *((k, ctypes.c_uint64) for k in ("x", "raw", "turn", "asks", "scores", "top", "second", "mixed", "back", "wide", "mid", "out")),
        *((k, ctypes.c_uint64) for k in ("table", "logits", "ints", "units", "wides", "mints", "munits")),
        ("rows", ctypes.c_int64),
        ("ns", ctypes.c_int64),
        ("broken", ctypes.c_int64),
        ("watch", ctypes.c_void_p),
        ("crowdk", ctypes.c_void_p),
        ("narrowk", ctypes.c_void_p),
        ("msums", ctypes.c_uint64),
    ]


class Crew:
    """La tarjeta al leer un texto: muchos tokens a la vez, con los mismos bits que la CPU."""

    NAMES = "flip", "tile1", "tile2", "tile3", "gelu", "match", "weigh", "mingle", "split", "settle", "join"
    BATCH = 128  # tokens por tanda

    def __init__(self, card, module, desk):
        m = self.model = card.model
        self.card, self.free, self.staging, self.desk_bytes = card, (), card.staging, desk
        self.kernels = {}
        for k in self.NAMES:
            self.kernels[k] = ctypes.c_void_p()
            card.call("cuModuleGetFunction", ctypes.byref(self.kernels[k]), module, f"kibo_{k}".encode())
        shapes = [m.family.shape(l) for l in range(m.n)]
        self.xs, self.wides, self.mids, self.outs, self.desk = (card.alloc(s) for s in self.sizes(m, shapes, desk))
        self.thread = ThreadPoolExecutor(1, thread_name_prefix="kibo-lectura", initializer=self.enter)

    @classmethod
    def sizes(cls, m, shapes, desk):
        wide = max(m.q * d for _, d in shapes)
        most = max(max((m.q + 2 * k) * d for k, d in shapes), 2 * m.family.dense, 2 * m.i)
        return [4 * cls.BATCH * s for s in (max(wide, m.h), most, max(m.family.dense, m.i), m.h)] + [desk]

    def enter(self):
        self.card.call("cuCtxSetCurrent", self.card.context)

    def submit(self, function, *args):
        return self.thread.submit(function, *args)

    def block(self, name, threads, addresses, numbers, group=TILE):
        values = [ctypes.c_uint64(v) for v in addresses] + [ctypes.c_int(v) if isinstance(v, int) else v for v in numbers]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        self.card.call("cuLaunchKernel", self.kernels[name], -(-threads // group), 1, 1, group, 1, 1, 0, None, pointers, None)

    def upload(self, place, data):
        self.card.upload(place, data)

    def download(self, data, place):
        self.card.call("cuMemcpyDtoH_v2", ctypes.c_void_p(data.ctypes.data), ctypes.c_uint64(place), ctypes.c_size_t(data.nbytes))

    def tile(self, turned, x, weight, y, rows, cols, n):
        self.block("tile3" if turned else "tile2", TILE * -(-rows // ROWS) * -(-n // WIDTH), (x, weight, 0, 0, y), (rows, cols, n))

    def attend(self, *args):
        reading.attend(self, self.desk, *args, size=self.desk_bytes)

    def product(self, weight, x, rows):
        out = self.model.pool.take((len(x), rows))
        for a in range(0, len(x), self.BATCH):
            part = np.ascontiguousarray(x[a : a + self.BATCH], np.float32)
            self.upload(self.xs, part)
            self.tile(True, self.xs, weight, self.wides, rows, x.shape[1], len(part))
            self.download(out[a : a + len(part)], self.wides)
        return out

    def gated(self, turned, up, down, x, inner):
        """Dos matrices con una compuerta GELU en medio: la parte densa o un experto."""
        out, h = self.model.pool.take(x.shape), x.shape[1]
        for a in range(0, len(x), self.BATCH):
            part = np.ascontiguousarray(x[a : a + self.BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.tile(turned, self.xs, up, self.wides, 2 * inner, h, n)
            self.block("gelu", inner * n, (self.wides, self.mids), (inner * n, inner), 128)
            self.tile(turned, self.mids, down, self.outs, h, inner, n)
            self.download(out[a : a + n], self.outs)
        return out

    def store(self, place, parts):
        for part in parts:
            self.upload(place, part)
            place += part.nbytes

    def expert(self, place, x):
        m = self.model
        return self.gated(place != self.staging, place, place + 2 * m.i * m.h // 32 * 18, x, m.i)

    def exact(self):
        """Comprueba en esta tarjeta un experto con varios tokens, tal como llega del disco y girado, y una atención."""
        m, r = self.model, np.random.default_rng(2)
        parts = [r.integers(0, 256, (rows, cols // 32, 18), np.uint8) for rows, cols in ((2 * m.i, m.h), (m.h, m.i))]
        for p in parts:
            p[:, :, :2] = r.uniform(-0.02, 0.02, (*p.shape[:2], 1)).astype(np.float16).view(np.uint8)
        x = r.standard_normal((13, m.h)).astype(np.float32)
        wide, mid, y = (np.empty((13, n), np.float32) for n in (2 * m.i, m.i, m.h))
        m.lib.kibo_q4(x.ctypes.data, 13, parts[0].ctypes.data, 2 * m.i, m.h, wide.ctypes.data)
        for a, b in zip(wide, mid, strict=True):
            m.lib.kibo_gelu(a.ctypes.data, a[m.i :].ctypes.data, m.i, b.ctypes.data)
        m.lib.kibo_q4(mid.ctypes.data, 13, parts[1].ctypes.data, m.h, m.i, y.ctypes.data)

        def both():
            self.store(self.staging, [p.reshape(-1) for p in parts])
            plain, at = self.expert(self.staging, x), self.desk
            for part, rows, cols in zip(parts, (2 * m.i, m.h), (m.h, m.i), strict=True):
                self.upload(self.staging, part)
                self.block("flip", rows * cols // 32 * 9, (self.staging, at), (0, rows, rows, cols // 32 * 9), 128)
                at += part.nbytes
            return plain, self.expert(self.desk, x)

        if sum(p.nbytes for p in parts) > self.desk_bytes:
            return False
        self.parts = [p.reshape(-1) for p in parts]
        good = all(z.tobytes() == y.tobytes() for z in self.submit(both).result())
        return good and reading.exact(self, m.lib, m.engine[1])

    def close(self):
        self.thread.shutdown()


class Card:
    """``model``: un Gemma ya cargado en RAM."""

    FILL = 4  # expertos que se copian por palabra mientras quede sitio
    START, MOST = 2048, 8192  # tokens que caben en las capas globales al empezar y como mucho

    def __init__(self, model, *, reserve_mib=512, library=None, awake=False):
        self.model, self.context = model, ctypes.c_void_p()
        self.awake, self.vigil, self.crew = awake, None, None
        try:
            self.open(library, reserve_mib)
        except BaseException:
            self.close()
            raise

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise GpuError(f"{name}: error {code} de la GPU")

    def alloc(self, size):
        place = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(place), ctypes.c_size_t(size))
        return place.value

    def upload(self, place, data):
        data = np.ascontiguousarray(data)
        self.call("cuMemcpyHtoD_v2", ctypes.c_uint64(place), ctypes.c_void_p(data.ctypes.data), ctypes.c_size_t(data.nbytes))

    def crowd(self, place, x, unit, y, rows, groups):
        self.run("crowd", rows, (x, unit, y), (rows, groups, 1, 0, 0), (place, *[0] * 7))

    def run(self, name, threads, addresses, numbers, more=()):
        values = [ctypes.c_uint64(v) for v in addresses] + [ctypes.c_int(v) for v in numbers] + [ctypes.c_uint64(v) for v in more]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        self.call("cuLaunchKernel", self.kernels[name], -(-threads // 128), 1, 1, 128, 1, 1, 0, None, pointers, None)

    def open(self, library, reserve_mib):
        m = self.model
        name = library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        try:
            self.lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
        except OSError as exc:
            raise GpuError("No hay controlador de NVIDIA") from exc
        self.call("cuInit", 0)
        device = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        # 1: las esperas son de una fracción de milisegundo y dormir tarda más que esperar.
        self.call("cuCtxCreate_v2", ctypes.byref(self.context), 1, device)
        module = ctypes.c_void_p()
        self.call("cuModuleLoadData", ctypes.byref(module), Path(__file__).with_name("_swarm.ptx").read_bytes() + b"\0")
        self.kernels = {}
        for k in KERNELS:
            self.kernels[k] = ctypes.c_void_p()
            self.call("cuModuleGetFunction", ctypes.byref(self.kernels[k]), module, f"kibo_{k}".encode())

        f = m.family
        shapes = [f.shape(l) for l in range(m.n)]
        wide = max(m.q * d for _, d in shapes)
        # La ventana guarda exactamente lo que se puede ver. Las capas globales, el contexto hasta un máximo.
        # Estas empiezan cortas y crecen con la conversación: mientras sobre, ese sitio es para expertos.
        self.limit = min(m.context, self.MOST)
        self.reserve = reserve_mib * MIB
        self.ring = [w or min(self.limit, self.START) for w in m.window]
        weights = sum(m.layers[l][k].nbytes for l in range(m.n) for k in m.layers[l] if hasattr(m.layers[l][k], "code")) + m.table.nbytes
        memory = sum(8 * r * k * d for r, (k, d) in zip(self.ring, shapes, strict=True))
        most = max(self.limit, *self.ring) * m.q
        work = CHUNK + 4 * most * 2 + 8 * TOKENS * max(k * d for k, d in shapes) + 64 * wide + 8 * m.table.shape[0] + 4 * MIB
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        if free.value < weights + memory + work + reserve_mib * MIB:
            raise GpuError(f"La tarjeta tiene {free.value // MIB} MiB libres y hacen falta {(weights + memory + work) // MIB + reserve_mib}")

        self.staging = self.alloc(CHUNK)
        self.moving = self.alloc(8 * TOKENS * max(k * d for k, d in shapes))
        b = self.board = Board()
        for name, call in zip(("launch", "upload", "download", "query", "current"), CALLS, strict=True):
            setattr(b, name, ctypes.cast(getattr(self.lib, call), ctypes.c_void_p).value)
        b.context = self.context.value
        for k in KERNELS:
            setattr(b, k, self.kernels[k].value)
        b.x, b.raw, b.asks, b.mixed = self.alloc(4 * max(wide, m.h)), self.alloc(12 * wide), self.alloc(4 * wide), self.alloc(4 * wide)
        b.turn, b.back = self.alloc(4 * wide), self.alloc(4 * m.h + 8 * wide)
        b.scores, b.top, b.second = (self.alloc(4 * most + 256) for _ in range(3))
        b.wide, b.mid, b.out = self.alloc(8 * f.dense), self.alloc(4 * f.dense), self.alloc(4 * m.h * (m.top + 1))
        b.ints, b.units = self.alloc(2 * m.h), self.alloc(m.h)
        b.wides, b.mints, b.munits = (self.alloc(k * m.i * m.top) for k in (8, 2, 1))
        b.table, b.logits, b.rows = self.matrix(m.table), self.alloc(4 * m.table.shape[0]), m.table.shape[0]
        self.keys, self.values, self.done = [], [], 0
        for l, (step, (groups, d)) in enumerate(zip(m.steps, shapes, strict=True)):
            w = m.layers[l]
            step.g_ask = self.matrix(*(w[k] for k in ("attn_q", "attn_k", "attn_v") if k in w))
            step.g_o, step.g_gate, step.g_down = self.matrix(w["attn_output"]), self.matrix(w["ffn_gate"], w["ffn_up"]), self.matrix(w["ffn_down"])
            step.g_norms = self.alloc(8 * d)
            self.upload(step.g_norms, np.concatenate((w["attn_q_norm"].ravel(), w["attn_k_norm"].ravel())).astype(np.float32))
            step.g_keys, step.g_values = (self.alloc(4 * groups * d * self.ring[l]) for _ in range(2))
            step.ring = self.ring[l]
        self.stale = set()  # capas cuyas claves hay que volver a copiar enteras
        self.used = weights + memory + work
        if self.awake:
            self.vigil = Vigil(m.lib, self.lib, self.context, self.kernels["vigil"], self.alloc(16384))
            b.watch = self.vigil.handle
        # Lo que sobre, para los expertos más usados. Allí dan los mismos bits que en la CPU.
        self.here = np.zeros((m.n, m.experts), bool)
        self.items, self.free, self.hits, self.copies = {}, [], 0, 0
        self.expert_bytes = m.expert_bytes
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        desk = min(reading.DESK // 2, 6 * MIB + 64 * max(self.limit, *self.ring) * max(d for _, d in shapes))
        if free.value > sum(Crew.sizes(m, shapes, desk)) + (reserve_mib + 16) * MIB:
            self.crew = Crew(self, module, desk)
            if not self.crew.exact():  # leer se queda en la CPU
                self.crew.close()
                self.crew = None
        self.lent = self.loan = 0  # sitios de expertos cedidos a la conversación, y bytes prestados a la vista
        self.settle()
        if self.free and (m.top > 8 or not self.check()):
            self.free = []
        self.slots = len(self.free)
        self.hosts = self.slots > 0  # admite expertos, aunque en este momento no quepa ninguno

    def settle(self):
        """Reparte entre los expertos la memoria que queda por encima de la reserva, y lo que cedieron."""
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        # La tarjeta reserva por bloques: lo libre no llega a la reserva aunque quepa lo que había antes.
        back, self.lent = min(self.lent, max(0, free.value - self.reserve // 2) // self.expert_bytes), 0
        for _ in range(max(back, (free.value - self.reserve) // self.expert_bytes)):
            try:
                self.free.append(self.alloc(self.expert_bytes))
            except GpuError:
                break  # otra aplicación tomó memoria entretanto

    def spare(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        return free.value

    def lend(self, size):
        """Aparta ``size`` bytes para la vista, o los recupera con 0."""
        before, self.loan = self.loan, size
        self.reserve += size - before
        if size == before:
            return
        self.call("cuCtxSetCurrent", self.context)
        if size > before:
            while self.spare() < size + 64 * MIB and self.yield_slot():
                pass
        elif self.hosts:
            self.settle()
            self.slots = len(self.free) + len(self.items)

    def yield_slot(self):
        """Devuelve a la tarjeta el sitio de un experto: uno vacío o el que menos se usa."""
        self.model.cache  # noqa: B018 - el bucle nativo tiene que volver a mirar qué hay en la tarjeta
        if not self.free:
            if not self.items:
                return False
            worst = min(self.items, key=lambda k: self.model.use[k])
            self.here[worst] = False
            self.free.append(self.items.pop(worst))
        self.call("cuMemFree_v2", ctypes.c_uint64(self.free.pop()))
        self.slots -= 1
        self.lent += 1
        return True

    def fit(self, pos):
        """Ajusta a la conversación el sitio de las capas globales. Crece al doble y encoge al empezar otra."""
        wide = [l for l, w in enumerate(self.model.window) if not w]
        now, size = min((self.ring[l] for l in wide), default=self.limit), min(self.limit, self.START)
        while size <= pos and size < self.limit:
            size = min(self.limit, 2 * size)
        if not wide or size == now or (size < now and self.done):
            return
        shapes = [self.model.family.shape(l) for l in wide]
        for l in wide:
            step = self.model.steps[l]
            self.call("cuMemFree_v2", ctypes.c_uint64(step.g_keys))
            self.call("cuMemFree_v2", ctypes.c_uint64(step.g_values))
        if self.hosts and size > now:
            for _ in range(-(-sum(8 * k * d * (size - now) for k, d in shapes) // self.expert_bytes)):
                self.yield_slot()
        for l, (k, d) in zip(wide, shapes, strict=True):
            step, places = self.model.steps[l], []
            while len(places) < 2:
                try:
                    places.append(self.alloc(4 * k * d * size))
                except GpuError:
                    if not self.yield_slot():
                        raise
            step.g_keys, step.g_values = places
            step.ring = self.ring[l] = size
            self.stale.add(l)
        if self.hosts and size < now:
            self.settle()
            self.slots = len(self.free) + len(self.items)

    def matrix(self, *parts):
        """Matrices con las mismas columnas, una debajo de otra, giradas en la propia tarjeta."""
        rows, cols = sum(p.shape[0] for p in parts), parts[0].shape[1]
        units, groups = (9, cols // 32) if parts[0].code == 2 else (105, cols // 256)
        each = 2 * units * groups
        place, first = self.alloc(rows * each), 0
        for p in parts:
            data = p.data.reshape(p.shape[0], each)
            step = CHUNK // each
            for a in range(0, len(data), step):
                part = data[a : a + step]
                self.upload(self.staging, part)
                self.run("flip", len(part) * units * groups, (self.staging, place), (first + a, len(part), rows, units * groups))
            first += len(data)
        return place

    def keep(self, key, parts):
        """Guarda un experto. ``parts``: sus dos matrices, tal como están en el archivo."""
        m, place = self.model, self.free.pop()
        self.items[key] = place
        for part, rows, cols in zip(parts, (2 * m.i, m.h), (m.h, m.i), strict=True):
            self.upload(self.staging, part)
            self.run("flip", rows * cols // 32 * 9, (self.staging, place), (0, rows, rows, cols // 32 * 9))
            place += part.nbytes
        self.copies += 1

    def check(self):
        """Un experto al azar debe dar en esta tarjeta los mismos bits que en la CPU."""
        m, b, r = self.model, self.board, np.random.default_rng(0)
        parts = [r.integers(0, 256, (rows, cols // 32, 18), np.uint8) for rows, cols in ((2 * m.i, m.h), (m.h, m.i))]
        for p in parts:
            p[:, :, :2] = r.uniform(-0.02, 0.02, (*p.shape[:2], 1)).astype(np.float16).view(np.uint8)
        x, wide, mid, y, got = (np.empty(n, np.float32) for n in (m.h, 2 * m.i, m.i, m.h, m.h))
        x[:] = r.standard_normal(m.h)
        m.lib.kibo_short(x.ctypes.data, parts[0].ctypes.data, 2 * m.i, m.h, 2, wide.ctypes.data)
        m.lib.kibo_gelu(wide.ctypes.data, wide[m.i :].ctypes.data, m.i, mid.ctypes.data)
        m.lib.kibo_short(mid.ctypes.data, parts[1].ctypes.data, m.h, m.i, 2, y.ctypes.data)
        self.keep(None, [p.reshape(-1) for p in parts])
        place = self.items.pop(None)
        self.copies = 0
        self.upload(b.x, x)
        self.run("shrink", m.h // 32, (b.x, b.ints, b.units), (m.h // 32,))
        self.crowd(place, b.ints, b.units, b.wides, 2 * m.i, m.h // 32)
        self.run("narrow", m.i // 32, (b.wides, b.mints, b.munits), (m.i, 1))
        self.crowd(place + parts[0].nbytes, b.mints, b.munits, b.out, m.h, m.i // 32)
        self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(got.ctypes.data), ctypes.c_uint64(b.out), ctypes.c_size_t(got.nbytes))
        self.free.append(place)
        return got.tobytes() == y.tobytes()

    def profile(self, times=40):
        """Milisegundos de cada paso en esta tarjeta: solo, con su espera, y encadenado."""
        m, b, step = self.model, self.board, self.model.steps[0]
        self.call("cuCtxSetCurrent", self.context)
        groups, d = m.family.shape(0)
        wide, g, ring, small = m.q * d, m.h // 32, self.ring[0], np.empty(m.h, np.float32)
        rows, seen = wide + 2 * groups * d, min(128, ring)
        cases = dict(
            nada=lambda: None,
            preguntas=lambda: self.run("flat4", rows, (b.x, step.g_ask, b.raw), (rows, g)),
            salida=lambda: self.run("flat4", m.h, (b.mixed, step.g_o, b.back), (m.h, wide // 32)),
            densa=lambda: self.run("flat4", 2 * m.family.dense, (b.x, step.g_gate, b.wide), (2 * m.family.dense, g)),
            puntos=lambda: self.run("score", m.q * seen, (b.asks, step.g_keys, b.scores), (m.q, groups, d, ring, seen)),
            maximo=lambda: self.run("peak", m.q * -(-seen // 32), (b.scores, b.top), (m.q, seen)),
            mezcla=lambda: self.run("blend", wide, (b.scores, step.g_values, b.mixed), (m.q, groups, d, ring, seen)),
            palabras=lambda: self.run("flat6", b.rows, (b.x, b.table, b.logits), (b.rows, m.h // 256)),
        )
        if self.slots:
            place = (self.free or list(self.items.values()))[0]
            cases["experto_fp32"] = lambda: self.run("flat4", 2 * m.i, (b.x, place, b.wides), (2 * m.i, g))
            cases["enteros_fija"] = lambda: self.crowd(step.g_ask, b.ints, b.units, b.wides, 2 * m.i, g)
            cases["experto"] = lambda: self.crowd(place, b.ints, b.units, b.wides, 2 * m.i, g)
        wait = lambda: self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(small.ctypes.data), ctypes.c_uint64(b.out), ctypes.c_size_t(small.nbytes))
        out = {}
        for name, work in cases.items():
            work(), wait()
            marks = [time.perf_counter()]
            for _ in range(times):
                work(), wait()
            marks.append(time.perf_counter())
            for _ in range(times):
                work()
            wait()
            marks.append(time.perf_counter())
            out[name] = [round(1000 * (y - x) / times, 3) for x, y in zip(marks, marks[1:], strict=False)]
        return out

    def refresh(self, use, cache):
        """Trae de la RAM los expertos que más se usan en la conversación y libera su sitio allí.

        ``use`` olvida despacio: así se queda un grupo estable y no se gasta el tiempo en copias.
        """
        if not self.slots:
            return
        for l, e in np.argwhere(cache.items.here & self.here).tolist():  # calculado en la CPU por falta de sitio: sobra
            if (l, e) not in cache.busy and not cache.items[l, e].loading:
                cache.free.append(cache.items.pop((l, e)))
        most = self.FILL if self.free else 1
        ready = np.where(cache.items.here & ~self.here, use, 0).ravel()
        worst = None if self.free else min(self.items, key=lambda k: use[k])
        for i in np.argpartition(-ready, most)[:most].tolist():
            key = divmod(i, use.shape[1])
            slot = cache.items.get(key)
            if ready[i] < 1 or slot is None or key in cache.busy or slot.loading or slot.state != slot.DONE:
                continue
            if worst is not None:
                if use[worst] * 1.5 + 1 >= use[key]:
                    return
                self.here[worst] = False
                self.free.append(self.items.pop(worst))
            if self.free:
                self.keep(key, slot.parts)
                self.here[key] = True
                cache.free.append(cache.items.pop(key))

    def catch_up(self, pos):
        """Copia las claves y los valores que calculó la CPU desde el último token de la tarjeta."""
        self.done = min(self.done, pos)
        self.call("cuCtxSetCurrent", self.context)
        self.fit(pos)
        if self.done == pos and not self.stale:
            return
        m = self.model
        for l in range(m.n):
            memory, (groups, d), step = m.memory[l], m.family.shape(l), m.steps[l]
            for a in range(max(0 if l in self.stale else self.done, pos - self.ring[l] + 1, 0), pos, TOKENS):
                n = min(TOKENS, pos - a)
                at = a - memory.base
                part = np.stack((memory.keys[:, at : at + n], memory.values[:, at : at + n]), 1).transpose(2, 1, 0, 3)
                self.upload(self.moving, part)
                self.run("keep", part.size, (self.moving, step.g_keys, step.g_values), (groups, d, self.ring[l], a, n))
        self.done = pos
        self.stale.clear()

    def touch(self):
        if self.vigil:
            self.vigil.touch()

    def close(self):
        if self.crew:
            self.crew.close()
            self.crew = None
        if self.vigil:
            self.vigil.close()
            self.vigil = None
        if self.context.value:
            self.lib.cuCtxDestroy_v2(self.context)  # libera también toda la memoria
            self.context.value = None
