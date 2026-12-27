"""Las últimas capas de un modelo de tres valores en una GPU NVIDIA, con las puntuaciones finales.

Estas capas viven solo en la tarjeta. Cada palabra cruza una vez: entra el estado que dejó la CPU y salen las
puntuaciones. Todos los encargos de una palabra se preparan al cargar y el núcleo nativo los envía seguidos.
"""

import ctypes
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .swarm_gpu import MIB, GpuError, Vigil

KERNELS = "turn3", "walk1", "walk2", "bytes3", "trit4", "fold3", "add3", "slim3", "conv3", "delta3", "close3", "asks3", "leave3"
KERNELS += "flat3", "flip", "silu", "score", "peak", "soft", "blend", "vigil"
CHUNK = 32 * MIB
MOST = 32768  # palabras que caben en los tres pasos de ``peak``
BUSY = 16384  # hilos con los que una tarjeta pequeña trabaja sin huecos


class Launch(ctypes.Structure):
    _fields_ = [("kernel", ctypes.c_void_p), ("threads", ctypes.c_void_p), ("values", ctypes.c_void_p)]


class Card:
    """``model``: un Ternary que aún no ha leído sus capas. ``layers``: cuántas llevar. Por defecto, las que quepan."""

    def __init__(self, model, *, library=None, reserve_mib=512, limit_mib=None, layers=None, awake=False):
        self.model, self.context, self.vigil, self.awake = model, ctypes.c_void_p(), None, awake
        self.keep, self.plan, self.zeros = [], [], []
        self.hits = self.slots = self.copies = 0  # aquí no hay expertos
        try:
            self.open(library, reserve_mib, limit_mib, layers)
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
        self.used += size
        return place.value

    def upload(self, place, data):
        self.call("cuMemcpyHtoD_v2", ctypes.c_uint64(place), ctypes.c_void_p(data.ctypes.data), ctypes.c_size_t(data.nbytes))

    def send(self, data):
        data = np.ascontiguousarray(data)
        place = self.alloc(data.nbytes)
        self.upload(place, data)
        return place

    def pack(self, name, threads, values):
        """Un encargo. Los enteros sueltos pueden cambiar después: ``threads`` y ``values`` admiten c_int ya creados."""
        kinds = {int: ctypes.c_int, float: ctypes.c_float}
        boxes = [v if isinstance(v, ctypes._SimpleCData) else kinds[type(v)](v) for v in values]
        count = threads if isinstance(threads, ctypes._SimpleCData) else ctypes.c_int(threads)
        pointers = (ctypes.c_void_p * len(boxes))(*(ctypes.addressof(b) for b in boxes))
        self.keep.append((boxes, count, pointers))
        return Launch(self.kernels[name], ctypes.addressof(count), ctypes.addressof(pointers))

    def play(self, steps, count):
        code = self.model.lib.kibo_play(self.launch, steps, count)
        if code:
            raise GpuError(f"error {code} de la GPU al calcular")

    def once(self, name, threads, *values):
        kept = len(self.keep)
        step = (Launch * 1)(self.pack(name, threads, values))
        self.play(step, 1)
        del self.keep[kept:]

    @staticmethod
    def at(place):
        return ctypes.c_uint64(place)

    def open(self, library, reserve_mib, limit_mib, layers):
        m, f = self.model, self.model.family
        name = library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        try:
            self.lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
        except OSError as exc:
            raise GpuError("No hay controlador de NVIDIA") from exc
        if m.context > MOST:
            raise GpuError("El contexto es demasiado largo para la tarjeta")
        self.used = 0
        self.call("cuInit", 0)
        device = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        self.call("cuCtxCreate_v2", ctypes.byref(self.context), 1, device)  # 1: espera activa, son milésimas
        module = ctypes.c_void_p()
        self.call("cuModuleLoadData", ctypes.byref(module), Path(__file__).with_name("_swarm.ptx").read_bytes() + b"\0")
        self.launch, self.kernels = ctypes.cast(self.lib.cuLaunchKernel, ctypes.c_void_p), {}
        for k in KERNELS:
            handle = ctypes.c_void_p()
            self.call("cuModuleGetFunction", ctypes.byref(handle), module, f"kibo_{k}".encode())
            self.kernels[k] = handle.value
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        room = free.value - reserve_mib * MIB
        if limit_mib is not None:
            room = min(room, limit_mib * MIB)

        both = (2 * f.state_groups + f.state_heads) * f.state
        wide = max(m.wide(l) for l in range(m.n))
        rows = max(both + wide, 2 * wide + 2 * f.groups * f.head, 2 * f.inner)
        work = CHUNK + 4 * (9 * rows + 12 * max(f.inner, wide, m.h) + 3 * f.heads * m.context + 2 * m.words) + 4 * MIB + m.output.nbytes
        self.first = m.n
        while self.first and (layers is None or m.n - self.first < layers):
            work += self.weight(self.first - 1)
            if work > room:
                break
            self.first -= 1
        if self.first == m.n:
            raise GpuError(f"La tarjeta solo tiene {free.value // MIB} MiB libres")
        m.fits = m.n - self.first

        self.staging, self.x = self.alloc(CHUNK), self.alloc(4 * m.h)
        self.walk, self.part, self.factor = self.alloc(4 * max(f.inner, wide, m.h)), self.alloc(4 * f.inner), self.alloc(4)
        self.flat = self.alloc(4 * max(f.inner, wide, m.h))
        self.ints, self.unit, self.sum = self.alloc(4 * max(f.inner, wide, m.h)), self.alloc(4 * f.inner), self.alloc(4 * f.inner)
        self.parts, self.raw, self.mix = self.alloc(4 * 8 * rows), self.alloc(4 * rows), self.alloc(4 * max(both, wide))
        self.gates, self.said = self.alloc(8 * f.state_heads * m.h // 128), self.alloc(4 * max(f.inner, wide))
        self.turn, self.query = self.alloc(4 * f.turn), self.alloc(4 * wide)
        self.shares, self.tops = self.alloc(4 * f.heads * m.context + 256), [self.alloc(4 * f.heads * n + 256) for n in (m.context // 32 + 1, m.context // 1024 + 1, 1)]
        self.signs = {w: self.send(s) for w, s in m.signs.items()}
        self.head, self.logits = self.matrix([m.output], 55), self.alloc(4 * m.words)
        # Lo que cambia con cada palabra.
        self.pos, self.seen, self.levels = ctypes.c_int(), ctypes.c_int(), [ctypes.c_int() for _ in range(2)]
        self.counts = [ctypes.c_int() for _ in range(4)]
        for l in range(self.first, m.n):
            self.add_layer(l)
        self.steps = (Launch * len(self.plan))(*self.plan)
        self.last = (Launch * 1)(self.pack("flat3", m.words, [*map(self.at, (self.ints, self.unit, self.head, self.logits)), m.words, m.h // 256]))
        self.busy = nullcontext()
        if self.awake:
            handle = ctypes.c_void_p(self.kernels["vigil"])
            self.vigil = self.busy = Vigil(m.lib, self.lib, self.context, handle, self.alloc(16384))

    def weight(self, l):
        """Bytes de una capa en la tarjeta, con su memoria de la conversación."""
        m, f = self.model, self.model.family
        fixed = sum(m.files.size(k) for k in m.files.info if k.startswith(f"blk.{l}."))
        if not f.linear[l]:
            return fixed + 8 * f.groups * f.head * m.context + MIB
        both = (2 * f.state_groups + f.state_heads) * f.state
        return fixed + 4 * (4 * both + f.state_heads * f.state**2 + 2 * f.state_heads * m.h) + MIB

    def matrix(self, parts, units=None):
        """Matrices con las mismas columnas, una debajo de otra, giradas en la propia tarjeta."""
        rows, each = sum(p.shape[0] for p in parts), parts[0].nbytes // parts[0].shape[0]
        place, first = self.alloc(rows * each), 0
        if rows % 4:
            raise GpuError("Número de filas no admitido")
        for p in parts:
            data, step = p.data.reshape(p.shape[0], each), CHUNK // each // 4 * 4
            for a in range(0, len(data), step):
                part = np.ascontiguousarray(data[a : a + step])
                self.upload(self.staging, part)
                if units:
                    self.once("flip", part.size // 2, self.at(self.staging), self.at(place), first + a, len(part), rows, each // 2)
                else:
                    self.once("turn3", part.size // 4, self.at(self.staging), self.at(place), first + a, len(part), rows, each)
            first += len(data)
        return place

    def put(self, name, threads, addresses, *numbers):
        self.plan.append(self.pack(name, threads, [*map(self.at, addresses), *numbers]))

    def turned(self, source, cols, norm=None):
        """La entrada de una matriz: normalizada si hace falta, girada y en enteros."""
        before = int(not self.model.after)
        self.put("walk1", cols // 32, (source, norm or 0, self.signs[cols], self.walk, self.part), cols, int(norm is not None), before)
        self.put("walk2", cols // 32, (self.walk, self.part, self.signs[cols], self.flat, self.factor), cols, int(norm is not None), before, float(self.model.eps))
        self.put("bytes3", cols // 32, (self.flat, self.ints, self.unit, self.sum), cols // 256)

    def product(self, place, rows, cols, out):
        spans = cols // 256
        parts = max(1, min(8, spans, -(-BUSY // (rows // 4))))
        each = -(-spans // parts)
        parts = -(-spans // each)
        self.put("trit4", rows // 4 * parts, (self.ints, self.unit, self.sum, place, self.parts), rows, spans, each)
        self.put("fold3", rows, (self.parts, out), rows, parts)

    def add_layer(self, l):
        m, f = self.model, self.model.family
        (ask, out, shapes), w, eps = m.parts(l), m.small(l), float(m.eps)
        load = lambda *names: self.matrix([m.packed(f"blk.{l}.{n}.weight") for n in names])  # noqa: E731
        rows, wide, norm = sum(shapes[n][0] for n in ask), m.wide(l), self.send(w["attn_norm"])
        self.turned(self.x, m.h, norm)
        self.product(load(*ask), rows, m.h, self.raw)
        if f.linear[l]:
            d, hk, hv = f.state, f.state_groups, f.state_heads
            both, parts = (2 * hk + hv) * d, m.h // 128
            past, state = self.alloc(16 * both), self.alloc(4 * hv * d * d)
            self.zeros += [(past, 16 * both), (state, 4 * hv * d * d)]
            slim = self.send(np.concatenate((w["alpha"], w["beta"])))
            fixed = self.send(np.concatenate((w["bias"].ravel(), w["decay"].ravel())))
            self.put("slim3", 2 * hv * parts, (self.x, norm, slim, self.gates), 2 * hv, m.h)
            self.put("conv3", both, (self.raw, self.send(w["conv"]), past, self.mix), both, self.pos)
            self.put("delta3", hv * d, (self.mix, self.gates, self.factor, fixed, state, self.said), hk, hv, d, parts, eps)
            self.put("close3", hv * d, (self.said, self.send(w["head_norm"]), self.raw + 4 * both, self.mix), hk, hv, d, int(m.grouped), eps)
        else:
            q, k, d, ring = f.heads, f.groups, f.head, m.context
            keys, values = self.alloc(4 * k * d * ring), self.alloc(4 * k * d * ring)
            norms = self.send(np.concatenate((w["q_norm"].ravel(), w["k_norm"].ravel())))
            self.put("asks3", q + 2 * k, (self.raw, norms, self.turn, self.query, keys, values), q, k, d, f.turn // 2, ring, self.pos, eps)
            self.put("score", self.counts[0], (self.query, keys, self.shares), q, k, d, ring, self.seen)
            source, seen = self.shares, self.seen
            for top, count, after in zip(self.tops, self.counts[1:], (*self.levels, None), strict=True):
                self.put("peak", count, (source, top), q, seen)
                source, seen = top, after
            self.put("soft", self.counts[0], (self.shares, self.tops[-1]), q, self.seen)
            self.put("blend", q * d, (self.shares, values, self.said), q, k, d, ring, self.seen)
            self.put("leave3", q * d, (self.said, self.raw, self.mix), q, d)
        self.turned(self.mix, wide)
        self.product(load(out), m.h, wide, self.flat)
        self.put("add3", m.h, (self.x, self.flat), m.h)
        self.turned(self.x, m.h, self.send(w["ffn_norm"]))
        self.product(load("ffn_gate", "ffn_up"), 2 * f.inner, m.h, self.raw)
        self.put("silu", f.inner, (self.raw, self.raw + 4 * f.inner, self.said), f.inner)
        self.turned(self.said, f.inner)
        self.product(load("ffn_down"), m.h, f.inner, self.flat)
        self.put("add3", m.h, (self.x, self.flat), m.h)

    def forget(self):
        self.call("cuCtxSetCurrent", self.context)
        empty = np.zeros(max((n for _, n in self.zeros), default=0), np.uint8)
        for place, size in self.zeros:
            self.upload(place, empty[:size])

    def run(self, x, pos, scores):
        """Pasa ``x`` por las capas de la tarjeta, palabra a palabra. Devuelve las puntuaciones de la última."""
        m, f = self.model, self.model.family
        self.call("cuCtxSetCurrent", self.context)
        out = np.empty((1, m.h), np.float32)
        with self.busy:
            for i in range(len(x)):
                seen = pos + i + 1
                self.pos.value, self.seen.value = pos + i, seen
                self.levels[0].value = one = -(-seen // 32)
                self.levels[1].value = two = -(-one // 32)
                for box, n in zip(self.counts, (seen, one, two, -(-two // 32)), strict=True):
                    box.value = f.heads * n
                angle = np.float32(pos + i) * m.inv
                self.upload(self.turn, np.concatenate((np.cos(angle), np.sin(angle))).astype(np.float32))
                self.upload(self.x, np.ascontiguousarray(x[i]))
                self.play(self.steps, len(self.steps))
            if not scores:
                self.call("cuCtxSynchronize")
                return None
            self.download(out, self.x)
            v = np.ascontiguousarray(m.rms(out, m.norm), np.float32)
            y, unit, logits = np.empty(m.h, np.int32), np.empty(m.h // 256, np.float32), np.empty(m.words, np.float32)
            m.lib.kibo_round3(v.ctypes.data, m.h, y.ctypes.data, unit.ctypes.data)
            self.upload(self.ints, y)
            self.upload(self.unit, unit)
            self.play(self.last, 1)
            self.download(logits, self.logits)
        return logits

    def download(self, data, place):
        self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(data.ctypes.data), ctypes.c_uint64(place), ctypes.c_size_t(data.nbytes))

    def touch(self, ms=400):
        if self.vigil:
            self.vigil.touch(ms)

    def close(self):
        if self.vigil:
            self.vigil.close()
            self.vigil = None
        if self.context.value:
            self.lib.cuCtxDestroy_v2(self.context)  # libera también toda la memoria
            self.context.value = None
