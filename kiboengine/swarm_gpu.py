"""Expertos guardados y calculados en una GPU NVIDIA, sin PyTorch ni CUDA instalados.

Usa la biblioteca del controlador (nvcuda.dll) y un núcleo PTX propio. El núcleo repite el orden
de operaciones de la versión AVX2, por lo que un experto da los mismos bits en la GPU y en la CPU.
Todas las llamadas salen de un solo hilo: las copias y los cálculos nunca se cruzan.
"""

import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import reading
from .core.cache import Pool

MIB = 2**20
GROUP = 128
FEWEST = 24  # expertos que deben caber además de las matrices compartidas para que compense dejarlas
BATCH = 256  # tokens por tanda al leer textos
TILE, ROWS, TOKENS = 256, 64, 32  # hilos, filas y tokens de cada bloque de kibo_tile
KERNELS = "kibo_row", "kibo_gate", "kibo_silu", "kibo_row4", "kibo_gelu"
KERNELS += "kibo_flip", "kibo_tall", "kibo_vigil"
KERNELS += "kibo_tile0", "kibo_tile1", "kibo_tile2", "kibo_match", "kibo_weigh", "kibo_mingle", "kibo_tile4"


class GpuError(RuntimeError):
    pass


def present():
    """Si hay una tarjeta NVIDIA utilizable, sin reservar nada en ella."""
    try:
        name = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
        lib, count = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name), ctypes.c_int()
        return not lib.cuInit(0) and not lib.cuDeviceGetCount(ctypes.byref(count)) and count.value > 0
    except (OSError, AttributeError):
        return False


class Vigil:
    """Mantiene despierta la tarjeta mientras se genera. ``native``: el motor en C++, que lleva su propio hilo."""

    STEPS = 700  # unas cincuenta millonésimas de segundo

    def __init__(self, native, cuda, context, kernel, place):
        self.native = native
        address = [ctypes.cast(getattr(cuda, n), ctypes.c_void_p) for n in ("cuLaunchKernel", "cuCtxSynchronize", "cuCtxSetCurrent")]
        self.handle = native.kibo_vigil_open(*address, context, kernel, place, self.STEPS)

    def touch(self, ms=400):
        """Seguirá despierta ``ms`` más."""
        self.native.kibo_vigil_touch(self.handle, ms)

    def __enter__(self):
        self.native.kibo_vigil_busy(self.handle, 1)

    def __exit__(self, *exc):
        self.native.kibo_vigil_busy(self.handle, -1)

    def close(self):
        self.native.kibo_vigil_close(self.handle)


class Gpu:
    def __init__(self, sizes, hidden, inner, batch, gate, *, kind=0, extras=(), dense=0, dense_rows=0, limit_mib=None, reserve_mib=384, library=None, shared=(), worth=None, native=None, awake=False, desk=0):
        self.pool = Pool(0)  # el modelo pone aquí la suya
        self.desk_bytes = desk  # mesa para la atención de textos largos
        self.h, self.i, self.sizes, self.batch = hidden, inner, sizes, batch
        self.kind = kind  # formato del experto, como en Job
        self.extras = extras  # bytes de los sesgos que acompañan a cada experto
        self.dense_bytes = dense  # matriz BF16 compartida más grande
        self.rows = max(2 * inner, hidden, dense_rows)
        self.gate = gate  # activación entre las dos matrices, la misma que usa la CPU
        self.shared, self.held = shared, []  # matrices compartidas que se quedan en la tarjeta
        self.worth = worth  # decide, midiendo, si compensa dejar las compartidas en la tarjeta
        self.native, self.awake, self.vigil = native, awake, nullcontext()
        self.context = ctypes.c_void_p()
        self.thread = ThreadPoolExecutor(1, thread_name_prefix="kibo-gpu")
        self.slots, self.free = [], []
        try:
            self.thread.submit(self.open, limit_mib, reserve_mib, library).result()
        except BaseException:
            self.close()
            raise

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise GpuError(f"{name}: error {code} de la GPU")

    def alloc(self, size):
        ptr = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(ptr), ctypes.c_size_t(size))
        return ptr.value

    def open(self, limit_mib, reserve_mib, library):
        name = library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        try:
            self.lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
        except OSError as exc:
            raise GpuError("No hay controlador de NVIDIA") from exc
        self.call("cuInit", 0)
        device = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        # 4: espera sin ocupar un núcleo del procesador. 1: espera activa, para pasos de una fracción de milisegundo.
        self.call("cuCtxCreate_v2", ctypes.byref(self.context), 1 if self.shared or self.awake else 4, device)
        module = ctypes.c_void_p()
        code = Path(__file__).with_name("_swarm.ptx").read_bytes() + b"\0"
        self.call("cuModuleLoadData", ctypes.byref(module), code)
        self.functions = {}
        for name in KERNELS:
            self.functions[name] = ctypes.c_void_p()
            self.call("cuModuleGetFunction", ctypes.byref(self.functions[name]), module, name.encode())
        wide, mid = 2 * self.i, self.i
        self.x = self.alloc(4 * self.h)
        self.wide = self.alloc(4 * wide * self.batch)
        self.mid = self.alloc(4 * mid * self.batch)
        self.out = self.alloc(4 * self.h * self.batch)
        # Un experto con sus dos sesgos en un único bloque, cada parte alineada a 256 bytes.
        parts = [*self.sizes, *self.extras]
        room = [(n + 255) // 256 * 256 for n in parts]
        self.offsets = [sum(room[:j]) for j in range(len(room))]
        self.slot_bytes = sum(room)
        # Zona de trabajo para leer textos: un experto de paso, una matriz compartida y resultados.
        self.staging = self.alloc(self.slot_bytes)
        self.matrix = self.alloc(max(self.dense_bytes, 256))
        self.xs = self.alloc(4 * BATCH * max([self.rows, self.h, *(g[0].shape[1] for g in self.shared)]))
        self.wides = self.alloc(4 * BATCH * self.rows)
        self.mids = self.alloc(4 * BATCH * self.i)
        # Las matrices compartidas van juntas: sus filas pueden sumar más que la mayor de todas.
        together = max([sum(map(len, g)) for g in self.shared], default=0)
        self.outs = self.alloc(4 * BATCH * max(self.rows, together))
        self.desk = self.alloc(self.desk_bytes) if self.desk_bytes else 0
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        budget = free.value - reserve_mib * MIB
        if limit_mib is not None:
            budget = min(budget, limit_mib * MIB)
        size = sum(w.nbytes for group in self.shared for w in group)
        if self.shared and budget - size >= FEWEST * self.slot_bytes:
            most = max(self.rows, *(sum(map(len, g)) for g in self.shared), *(g[0].shape[1] for g in self.shared))
            self.one = self.alloc(4 * most), self.alloc(4 * most)
            self.start_vigil()
            self.held = [self.hold(group) for group in self.shared[:2]]
            if self.worth is None or self.worth(self):
                self.held += [self.hold(group) for group in self.shared[2:]]
                budget -= size
            else:
                for place, *_ in self.held:
                    self.call("cuMemFree_v2", ctypes.c_uint64(place))
                self.held = []
        for _ in range(max(0, budget // self.slot_bytes)):
            try:
                self.slots.append(self.alloc(self.slot_bytes))
            except GpuError:
                break  # Otra aplicación tomó memoria entretanto.
        if not self.slots:
            raise GpuError("No queda memoria de vídeo libre")
        self.free = list(self.slots)
        self.shared, self.worth = (), None  # ya no hacen falta y sujetarían su copia en RAM
        self.start_vigil()

    def start_vigil(self):
        if self.awake and self.native is not None and not isinstance(self.vigil, Vigil):
            self.vigil = Vigil(self.native, self.lib, self.context, self.functions["kibo_vigil"], self.alloc(16384))

    def touch(self):
        if isinstance(self.vigil, Vigil):
            self.vigil.touch()

    def hold(self, group):
        """Deja en la tarjeta varias matrices BF16 con las mismas columnas, una debajo de otra y giradas."""
        rows, cols = sum(len(w) for w in group), group[0].shape[1]
        place, first = self.alloc(2 * rows * cols), 0
        step = self.slot_bytes // (2 * cols)
        for w in group:
            for a in range(0, len(w), step):
                part = w[a : a + step]
                self.upload(self.staging, part)
                self.run("kibo_flip", part.size, (self.staging, place), (first + a, len(part), rows, cols))
            first += len(w)
        return place, rows, cols

    def tall(self, index, x):
        """x @ W.T con una matriz de ``hold``. Con un token se llama desde el hilo que genera: no hay relevo."""
        place, rows, cols = self.held[index]
        out = np.empty((len(x), rows), np.float32)
        if len(x) == 1:
            with self.vigil:
                self.call("cuCtxSetCurrent", self.context)
                self.upload(self.one[0], x)
                self.run("kibo_tall", rows, (self.one[0], place, self.one[1]), (rows, cols))
                self.download(out, self.one[1])
            return out
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.tile(4, self.xs, place, self.outs, rows, cols, n)
            self.download(out[a : a + n], self.outs)
        return out

    def upload(self, target, data):
        self.call("cuMemcpyHtoD_v2", ctypes.c_uint64(target), ctypes.c_void_p(data.ctypes.data), ctypes.c_size_t(data.nbytes))

    def download(self, data, source):
        self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(data.ctypes.data), ctypes.c_uint64(source), ctypes.c_size_t(data.nbytes))

    def store(self, slot, parts):
        for offset, part in zip(self.offsets, parts, strict=True):
            self.upload(slot + offset, part)

    def run(self, name, threads, addresses, numbers, group=GROUP):
        values = [ctypes.c_uint64(v) for v in addresses] + [ctypes.c_int(v) if isinstance(v, int) else v for v in numbers]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        blocks = -(-threads // group)
        self.call(
            "cuLaunchKernel", self.functions[name], blocks, 1, 1, group, 1, 1, 0, ctypes.c_void_p(), pointers, None
        )

    def launch(self, x, blocks, scales, bias, y, rows, groups):
        self.run("kibo_row", rows, (x, blocks, scales, bias, y), (rows, groups))

    def block(self, name, threads, addresses, numbers):
        self.run("kibo_" + name, threads, addresses, numbers, TILE)

    def attend(self, *args):
        reading.attend(self, self.desk, *args, size=self.desk_bytes)

    def tile(self, kind, x, weight, y, rows, cols, n, scales=0, bias=0):
        """y = x @ W.T para ``n`` tokens. ``kind``: 0 MXFP4, 1 BF16, 2 Q4_0."""
        threads = TILE * -(-rows // ROWS) * -(-n // TOKENS)
        self.run(f"kibo_tile{kind}", threads, (x, weight, scales, bias, y), (rows, cols, n), TILE)

    def expert(self, slot, x):
        """Un experto para los tokens de ``x``. Con uno solo usa el orden de la escritura."""
        if self.kind == 1:
            return self.swiglu(slot, x)
        if self.kind == 2 and len(x) > 1:
            return self.packed(slot, x)
        if len(x) == 1:
            return self.compute([slot], x)
        out, o = self.pool.take((len(x), self.h)), self.offsets
        wide = 2 * self.i
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.tile(0, self.xs, slot + o[0], self.wides, wide, self.h, n, slot + o[1], slot + o[4])
            self.run("kibo_gate", self.i * n, (self.wides, self.mids), (self.i * n,))
            self.tile(0, self.mids, slot + o[2], self.outs, self.h, self.i, n, slot + o[3], slot + o[5])
            self.download(out[a : a + n], self.outs)
        return out

    def matrix_product(self, x, weight, y, rows, cols, n):
        self.tile(1, x, weight, y, rows, cols, n)

    def swiglu(self, slot, x):
        """Experto BF16 con compuerta SiLU. El orden de sumas es el mismo con uno o más tokens."""
        out, (gate, up, down) = self.pool.take((len(x), self.h)), self.offsets[:3]
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            second = self.wides + 4 * n * self.i
            self.upload(self.xs, part)
            self.matrix_product(self.xs, slot + gate, self.wides, self.i, self.h, n)
            self.matrix_product(self.xs, slot + up, second, self.i, self.h, n)
            self.run("kibo_silu", self.i * n, (self.wides, second, self.mids), (self.i * n,))
            self.matrix_product(self.mids, slot + down, self.outs, self.h, self.i, n)
            self.download(out[a : a + n], self.outs)
        return out

    def product4(self, x, weight, y, rows, cols, n):
        self.tile(2, x, weight, y, rows, cols, n)

    def packed(self, slot, x):
        """Experto Q4_0 con compuerta GELU para varios tokens."""
        out, (up, down) = self.pool.take((len(x), self.h)), self.offsets[:2]
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.product4(self.xs, slot + up, self.wides, 2 * self.i, self.h, n)
            self.run("kibo_gelu", self.i * n, (self.wides, self.mids), (self.i * n, self.i))
            self.product4(self.mids, slot + down, self.outs, self.h, self.i, n)
            self.download(out[a : a + n], self.outs)
        return out

    def dense(self, weight, x):
        """x @ weight.T con pesos BF16, para muchos tokens."""
        rows, cols = weight.shape
        self.upload(self.matrix, weight)
        out = self.pool.take((len(x), rows))
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.matrix_product(self.xs, self.matrix, self.outs, rows, cols, n)
            self.download(out[a : a + n], self.outs)
        return out

    def denses(self, weights, x):
        """Varias matrices con la misma entrada, que se envía una sola vez."""
        x = np.ascontiguousarray(x, np.float32)
        if x.nbytes > self.desk_bytes:
            return [self.dense(w, x) for w in weights]
        self.upload(self.desk, x)
        outs = []
        for w in weights:
            rows, cols = w.shape
            self.upload(self.matrix, w)
            out = self.pool.take((len(x), rows))
            for a in range(0, len(x), BATCH):
                n = min(BATCH, len(x) - a)
                self.matrix_product(self.desk + 4 * a * cols, self.matrix, self.outs, rows, cols, n)
                self.download(out[a : a + n], self.outs)
            outs.append(out)
        return outs

    def compute(self, slots, x):
        """Salidas de varios expertos para un token. Las filas siguen el orden de ``slots``."""
        if self.kind == 1:
            return np.concatenate([self.swiglu(s, x) for s in slots])
        n, o = len(slots), self.offsets
        x = np.ascontiguousarray(x, np.float32).reshape(-1)
        self.upload(self.x, x)
        if self.kind == 2:
            for j, s in enumerate(slots):
                self.run("kibo_row4", 2 * self.i, (self.x, s + o[0], self.wide + 8 * self.i * j), (2 * self.i, self.h // 32))
            self.run("kibo_gelu", self.i * n, (self.wide, self.mid), (self.i * n, self.i))
            for j, s in enumerate(slots):
                self.run("kibo_row4", self.h, (self.mid + 4 * self.i * j, s + o[1], self.out + 4 * self.h * j), (self.h, self.i // 32))
            out = np.empty((n, self.h), np.float32)
            self.download(out, self.out)
            return out
        for j, s in enumerate(slots):
            y = self.wide + 8 * self.i * j
            self.launch(self.x, s + o[0], s + o[1], s + o[4], y, 2 * self.i, self.h // 32)
        self.run("kibo_gate", self.i * n, (self.wide, self.mid), (self.i * n,))  # sin volver a la CPU a mitad de camino
        for j, s in enumerate(slots):
            y = self.out + 4 * self.h * j
            self.launch(self.mid + 4 * self.i * j, s + o[2], s + o[3], s + o[5], y, self.h, self.i // 32)
        out = np.empty((n, self.h), np.float32)
        self.download(out, self.out)
        return out

    def profile(self, times=20):
        """Milisegundos de cada paso de un token en esta tarjeta, con el envío y la vuelta de los datos."""
        cases = dict(experto=lambda x=np.ones((1, self.h), np.float32): self.compute(self.slots[:1], x))
        for index, (_, _, cols) in enumerate(self.held[:2]):
            cases[("preguntas", "salida")[index]] = lambda index=index, x=np.ones((1, cols), np.float32): self.tall(index, x)
        out = {}
        for name, work in cases.items():
            work()
            start = time.perf_counter()
            for _ in range(times):
                work()
            out[name] = round(1000 * (time.perf_counter() - start) / times, 3)
        return out

    def submit(self, function, *args):
        def work():
            with self.vigil:
                return function(*args)

        return self.thread.submit(work)

    def close(self):
        if isinstance(self.vigil, Vigil):
            self.vigil.close()
            self.vigil = nullcontext()

        def end():
            if self.context.value:
                self.lib.cuCtxDestroy_v2(self.context)  # Libera también toda la memoria.
                self.context.value = None

        self.thread.submit(end).result()
        self.thread.shutdown(wait=True)
