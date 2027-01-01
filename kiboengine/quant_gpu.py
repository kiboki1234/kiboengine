"""Expertos GGUF de formatos K en una GPU NVIDIA, para un token.

La tarjeta guarda los expertos más usados y los calcula mientras el procesador hace los demás. Da los mismos
bits que la CPU, así que el resultado no depende de dónde esté cada uno.
"""

import ctypes
import os
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import reading
from .gemma_gpu import CALLS, Board, Card, Crew
from .swarm_gpu import MIB, ROWS, TILE, GpuError, Vigil
from .swarm_gpu import TOKENS as WIDTH

KERNELS = "flip", "crowdk", "narrowk"  # los que usa el núcleo: tienen sitio en Board
BYTES = {8: 272, 12: 144, 13: 176, 14: 210}  # de cada bloque de 256 pesos
SURE = {2, 8, 12, 13, 14}  # formatos que saben los núcleos tensoriales
GROUP = 32  # sitios que se piden juntos: la tarjeta reserva por bloques de 2 MiB y uno a uno se perdería una cuarta parte


class Loose(NamedTuple):
    """Una matriz de pesos empaquetados."""

    data: np.ndarray
    shape: tuple
    code: int


def loose(m):
    """Las matrices del modelo que viven enteras en la RAM: las de la atención y las del experto fijo."""
    for w in m.layers:
        for a in w.values():
            for one in a if isinstance(a, list) else [a]:
                if isinstance(one, tuple) and hasattr(one[0], "code"):
                    yield one[0]


class Trip:
    """Una copia en marcha entre la tarjeta y la rueda."""

    def __init__(self, crew, start, event):
        self.crew, self.start, self.event, self.spot, self.data = crew, start, event, crew.pin.value + start, None

    def go(self, data, lane=None):
        """``data``: a dónde va lo que llegue. None: era un envío."""
        self.data = data
        self.crew.card.call("cuEventRecord", self.event, lane)
        self.crew.busy.append(self)

    def finish(self):
        if self.event is None:
            return
        self.crew.card.call("cuEventSynchronize", self.event)
        if self.data is not None:
            ctypes.memmove(self.data.ctypes.data, self.spot, self.data.nbytes)
        self.crew.marks.append(self.event)
        self.event = self.data = None


class Later:
    """La salida de un experto que la tarjeta aún puede estar calculando."""

    def __init__(self, crew, out, trips):
        self.crew, self.out, self.trips = crew, out, trips

    def finish(self):
        for trip in self.trips:
            if trip:
                trip.finish()
        return self.out


class QuantCrew(Crew):
    """La tarjeta al leer un texto: muchos tokens a la vez, con los mismos bits que la CPU."""

    PIN = 64 * MIB
    NAMES = "flip", "tilek", "silu2", "pick", "match", "weigh", "mingle", "slender", "narrowk"

    def __init__(self, card, module, desk):
        self.form = card.model.layers[0]["format"]
        super().__init__(card, module, desk)
        # RAM que la tarjeta lee y escribe sola. Se usa en rueda: mientras ella calcula, aquí se prepara lo siguiente.
        self.pin, self.at, self.busy, self.marks = ctypes.c_void_p(), 0, deque(), []
        try:
            card.call("cuMemHostAlloc", ctypes.byref(self.pin), ctypes.c_size_t(self.PIN), 0)
        except (GpuError, AttributeError):
            self.pin.value = None
        self.sure = {}  # núcleos tensoriales por formato, si la tarjeta los tiene
        self.tensor_on = False  # se enciende al cargar si la tarjeta da los mismos bits
        m = card.model
        if card.tensor:  # la entrada en enteros de 16 bits, con la unidad y la suma de cada tramo de 32
            self.vq, self.vu, self.vs = card.alloc(2 * self.BATCH * m.h), card.alloc(4 * self.BATCH * m.h // 32), card.alloc(4 * self.BATCH * m.h // 32)
            self.mq, self.mu, self.ms = card.alloc(2 * self.BATCH * m.i), card.alloc(4 * self.BATCH * m.i // 32), card.alloc(4 * self.BATCH * m.i // 32)
        self.stages = []  # sitios donde llega un experto mientras se calcula el anterior, por un camino aparte
        self.turn, self.lane = 0, ctypes.c_void_p()
        if self.pin:
            card.call("cuStreamCreate", ctypes.byref(self.lane), 1)  # 1: no espera a lo demás
            self.stages = [(card.alloc(card.expert_bytes), self.mark()) for _ in range(3)]
            for _, used in self.stages:
                card.call("cuEventRecord", used, None)

    def close(self):
        super().close()
        if self.pin:
            self.enter()
            self.card.lib.cuCtxSynchronize()
            self.card.lib.cuMemFreeHost(self.pin)
            self.pin = ctypes.c_void_p()

    def region(self, size):
        """Un tramo libre de la rueda. Si hace falta, espera a quien lo tenía."""
        size = -(-size // 64) * 64
        if self.at + size > self.PIN:
            while self.busy and self.busy[0].start >= self.at:  # lo que queda hasta el final
                self.busy.popleft().finish()
            self.at = 0
        while self.busy and self.at <= self.busy[0].start < self.at + size:
            self.busy.popleft().finish()
        trip = Trip(self, self.at, self.marks.pop() if self.marks else self.mark())
        self.at += size
        return trip

    def mark(self):
        event = ctypes.c_void_p()
        self.card.call("cuEventCreate", ctypes.byref(event), 0)
        return event

    def store(self, place, parts):
        """Un experto que pasa por la tarjeta: se copia mientras ella calcula el anterior."""
        if place != self.staging or not self.stages:
            return super().store(place, parts)
        self.turn = (self.turn + 1) % len(self.stages)
        spot, used = self.stages[self.turn]
        self.card.call("cuStreamWaitEvent", self.lane, used, 0)
        for part in parts:
            self.upload(spot, part, self.lane)
            spot += part.nbytes

    def upload(self, place, data, lane=None):
        if not self.pin or data.nbytes > self.PIN // 4:
            return super().upload(place, data)
        data = np.ascontiguousarray(data)
        trip = self.region(data.nbytes)
        ctypes.memmove(trip.spot, data.ctypes.data, data.nbytes)
        self.card.call("cuMemcpyHtoDAsync_v2", ctypes.c_uint64(place), ctypes.c_void_p(trip.spot), ctypes.c_size_t(data.nbytes), lane)
        trip.go(None, lane)
        if lane:  # lo que se encargue después espera a que llegue
            self.card.call("cuStreamWaitEvent", None, trip.event, 0)

    def bring(self, data, place):
        """Pide ``data`` sin esperar. Devuelve el viaje: ``finish`` lo termina."""
        if not self.pin or data.nbytes > self.PIN // 4:
            super().download(data, place)
            return None
        trip = self.region(data.nbytes)
        self.card.call("cuMemcpyDtoHAsync_v2", ctypes.c_void_p(trip.spot), ctypes.c_uint64(place), ctypes.c_size_t(data.nbytes), None)
        trip.go(data)
        return trip

    def download(self, data, place):
        if trip := self.bring(data, place):
            trip.finish()

    @classmethod
    def sizes(cls, m, shapes, desk):
        shapes = [a.shape for a in loose(m)]
        rows, cols = (max(s[i] for s in shapes) for i in (0, 1))
        return [4 * cls.BATCH * s for s in (max(cols, m.h), max(rows, 2 * m.i, m.h), m.i, m.h)] + [desk]

    def tile(self, turned, x, weight, y, rows, cols, n, code):
        self.block("tilek", TILE * -(-rows // ROWS) * -(-n // WIDTH), (x, weight, y), (rows, cols, n, 64 + code + 32 * turned))

    def product(self, weight, x):
        """x @ W.T con una matriz de la RAM."""
        rows, cols = weight.shape
        out = self.model.pool.take((len(x), rows))
        self.upload(self.staging, weight.data)
        for a in range(0, len(x), self.BATCH):
            part = np.ascontiguousarray(x[a : a + self.BATCH], np.float32)
            self.upload(self.xs, part)
            self.tile(False, self.xs, self.staging, self.wides, rows, cols, len(part), weight.code)
            self.download(out[a : a + len(part)], self.wides)
        return out

    def lay(self, x):
        """Deja ``x`` en la mesa. False si no cabe."""
        if x.nbytes > self.desk_bytes:
            return False
        for a in range(0, len(x), 256):
            self.upload(self.desk + 4 * a * x.shape[1], x[a : a + 256])
        return True

    def expert(self, place, x):
        return self.later(place, x).finish()

    def later(self, place, x):
        """Encarga un experto y no lo espera. ``x``: los valores, o las filas de lo que hay en la mesa."""
        m, turned, picked, used = self.model, place != self.staging, x.ndim == 1, None
        if not turned and self.stages:
            place, used = self.stages[self.turn]
        out, trips = m.pool.take((len(x), m.h)), []
        gate, down = self.form >> 8 & 255, self.form >> 24 & 255
        after = place + 2 * m.i * m.h // 256 * BYTES[gate]
        for a in range(0, len(x), self.BATCH):
            part = np.ascontiguousarray(x[a : a + self.BATCH], np.int32 if picked else np.float32)
            n = len(part)
            if picked:
                self.upload(self.mids, part)
                self.block("pick", n * m.h // 4, (self.desk, self.mids, self.xs), (n, m.h), 128)
            else:
                self.upload(self.xs, part)
            if self.tensor_on:
                self.sure_step(turned, place, after, gate, down, n)
            else:
                self.tile(turned, self.xs, place, self.wides, 2 * m.i, m.h, n, gate)
                self.block("silu2", m.i * n, (self.wides, self.mids), (m.i * n, m.i), 128)
                self.tile(turned, self.mids, after, self.outs, m.h, m.i, n, down)
            trips.append(self.bring(out[a : a + n], self.outs))
        if used:
            self.card.call("cuEventRecord", used, None)
        self.card.lib.cuStreamQuery(None)  # para que empiece ya
        return Later(self, out, trips)

    def sure_step(self, turned, place, after, gate, down, n):
        """Un experto con los núcleos tensoriales: entrada a enteros de 16 bits, dos matrices en enteros y un silu en medio."""
        m, t = self.model, int(turned)
        grid = lambda rows: 256 * -(-rows // 128) * -(-n // 128)
        self.block("slender", n * m.h // 32, (self.xs, self.vq, self.vu, self.vs), (n * m.h // 32,), 128)
        self.block(f"sure{gate}", grid(2 * m.i), (self.vq, self.vu, self.vs, place, self.wides), (2 * m.i, m.h, n, t), 256)
        self.block("narrowk", n * m.i // 32, (self.wides, self.mq, self.mu, self.ms), (m.i, n), 128)
        self.block(f"sure{down}", grid(m.h), (self.mq, self.mu, self.ms, after, self.outs), (m.h, m.i, n, t), 256)

    def cpu_sure(self, x, w, rows, cols, kind):
        y = np.empty((len(x), rows), np.float32)
        self.model.lib.kibo_whole(x.ctypes.data, len(x), w.ctypes.data, rows, cols, kind, y.ctypes.data)
        return y

    def trials(self, r):
        """Qué se comprueba: un experto al azar de cada formato, y uno de cada formato de los que viven siempre en la tarjeta."""
        m, seen = self.model, set()
        for form in {w["format"] for w in m.layers}:
            yield form, self.card.sample(form, r), None
        for w, (place, form) in zip(m.layers, getattr(self.card, "fixed", None) or (), strict=False):
            if form not in seen:
                seen.add(form)
                yield form, [w[k][0].data for k in ("fixed_gate", "fixed_up", "fixed_down")], place

    def tensor_check(self):
        """En ESTA tarjeta: un experto de cada formato con los núcleos tensoriales da los mismos bits que el procesador,
        tal como llega del disco y girado. Si no, se apagan."""
        if not self.sure:
            return False
        m, r = self.model, np.random.default_rng(5)
        x = r.standard_normal((self.BATCH + 13, m.h)).astype(np.float32)  # una tanda completa y otra a medias
        self.tensor_on, ok = True, True
        for form, parts, home in self.trials(r):
            gate, up, down = (form >> 8 * i & 255 for i in (1, 2, 3))
            if not {gate, up, down} <= SURE:
                ok = False
                break
            self.form = form
            g, u = self.cpu_sure(x, parts[0], m.i, m.h, gate), self.cpu_sure(x, parts[1], m.i, m.h, up)
            mid = np.empty((len(x), m.i), np.float32)
            for a, b, c in zip(g, u, mid, strict=True):
                m.lib.kibo_silu(a.ctypes.data, b.ctypes.data, m.i, c.ctypes.data)
            ref, place = self.cpu_sure(mid, parts[2], m.h, m.i, down), home or self.card.free[-1]

            def run(parts=parts, place=place, home=home):
                out = []
                if not home:
                    self.store(self.staging, parts)
                    out.append(self.expert(self.staging, x))
                    self.card.put(place, parts)
                return [*out, self.expert(place, x), self.expert(place, x[:3])]

            if any(y.tobytes() != ref[: len(y)].tobytes() for y in self.submit(run).result()):
                ok = False
                break
        self.form = m.layers[0]["format"]
        self.parts = self.card.sample(self.form, r)
        self.tensor_on = ok
        return ok

    def exact(self):
        """Un experto de cada formato con varios tokens, tal como llega del disco y girado, y una atención."""
        m, r = self.model, np.random.default_rng(2)
        x = r.standard_normal((13, m.h)).astype(np.float32)
        for form in {w["format"] for w in m.layers}:
            self.form, parts = form, self.card.sample(form, r)
            kinds = [form >> 8 * i & 255 for i in (1, 2, 3)]
            gate, up, mid, y = (np.empty((13, n), np.float32) for n in (m.i, m.i, m.i, m.h))
            many = lambda x, w, rows, code, y: m.lib.kibo_many(x.ctypes.data, 13, w.ctypes.data, rows, x.shape[1], code, y.ctypes.data)
            many(x, parts[0], m.i, kinds[0], gate), many(x, parts[1], m.i, kinds[1], up)
            for a, b, c in zip(gate, up, mid, strict=True):
                m.lib.kibo_silu(a.ctypes.data, b.ctypes.data, m.i, c.ctypes.data)
            many(mid, parts[2], m.h, kinds[2], y)
            place = self.card.free[-1]

            def both(parts=parts, place=place):
                self.store(self.staging, parts)
                plain = self.expert(self.staging, x)
                self.card.put(place, parts)
                return plain, self.expert(place, x)

            if any(z.tobytes() != y.tobytes() for z in self.submit(both).result()):
                return False
            self.parts = parts
        for code in {a.code for a in loose(m)}:  # y una matriz suelta de cada formato
            raw, z = self.card.weights(code, 67, m.h, r), np.empty((13, 67), np.float32)
            many(x, raw, 67, code, z)
            if self.submit(self.product, Loose(raw, (67, m.h), code), x).result().tobytes() != z.tobytes():
                return False
        self.form = m.layers[0]["format"]
        self.parts = self.card.sample(self.form, r)
        return reading.exact(self, m.lib, m.engine[1])


class QuantCard(Card):
    """``model``: un Quant ya cargado en RAM."""

    FILL = 12
    MORE, CREW = (), QuantCrew  # núcleos que añade quien hereda, y con qué se leen los textos

    def open(self, library, reserve_mib):
        m = self.model
        if m.top > 8 or any((w["format"] >> 8 & 255) != (w["format"] >> 16 & 255) for w in m.layers):
            raise GpuError("Los expertos de este archivo no tienen una forma que la tarjeta sepa calcular")
        name = library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        try:
            self.lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
        except OSError as exc:
            raise GpuError("No hay controlador de NVIDIA") from exc
        self.call("cuInit", 0)
        device, module = ctypes.c_int(), ctypes.c_void_p()
        self.call("cuDeviceGet", ctypes.byref(device), 0)
        self.call("cuCtxCreate_v2", ctypes.byref(self.context), 1, device)  # 1: espera activa, son fracciones de milisegundo
        self.call("cuModuleLoadData", ctypes.byref(module), Path(__file__).with_name("_swarm.ptx").read_bytes() + b"\0")
        self.kernels, b = {}, Board()
        self.board = b
        for k in (*KERNELS, "vigil", *self.MORE):
            self.kernels[k] = ctypes.c_void_p()
            self.call("cuModuleGetFunction", ctypes.byref(self.kernels[k]), module, f"kibo_{k}".encode())
            if k in KERNELS:
                setattr(b, k, self.kernels[k].value)
        for k, call in zip(("launch", "upload", "download", "query", "current"), CALLS, strict=True):
            setattr(b, k, ctypes.cast(getattr(self.lib, call), ctypes.c_void_p).value)
        b.context = self.context.value
        self.expert_bytes, self.reserve = -(-m.expert_bytes // 256) * 256, reserve_mib * MIB
        self.staging = self.alloc(max(2 * self.expert_bytes, *(a.nbytes for a in loose(m))))
        b.ints, b.out = self.alloc(2 * m.h + m.h // 4), self.alloc(4 * m.h * (m.top + 1))
        b.wides, b.mints, b.munits, b.msums = (self.alloc(k * m.i * m.top) for k in (8, 2, 1, 1))
        if self.awake:
            self.vigil = Vigil(m.lib, self.lib, self.context, self.kernels["vigil"], self.alloc(16384))
            b.watch = self.vigil.handle
        self.here = np.zeros((m.n, m.experts), bool)
        self.items, self.free, self.hits, self.copies = {}, [], 0, 0
        self.blocks, self.loans = [], {}  # [(primer sitio, cuántos)], y bytes prestados a cada cual
        # Sitio para leer textos: va antes que los expertos, que se quedan con todo lo demás.
        self.tensor = self.tensor_module()
        desk = min(reading.DESK // 2, 6 * MIB + 64 * m.context * m.d)
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        if free.value > sum(self.CREW.sizes(m, (), desk)) + self.reserve + 64 * self.expert_bytes or self.model.gpu_mib:
            self.crew = self.CREW(self, module, desk)
        self.fix()
        self.settle()
        if not self.free:
            raise GpuError("No queda memoria de vídeo libre")
        if not self.check():
            raise GpuError("Esta tarjeta no da los mismos resultados que la CPU")
        if self.crew and not self.crew.exact():  # leer se queda en la CPU
            self.crew.close()
            self.crew = None
        if self.crew and self.tensor:
            self.wake_tensor()
        self.settled()
        self.slots = len(self.free)
        self.used = self.slots * self.expert_bytes

    def tensor_module(self):
        """Los núcleos tensoriales, si se piden con KIBO_TENSOR=1 y la tarjeta los admite (RTX 30 en adelante: capacidad 8.0). Si no, None.

        Leen en enteros de 16 bits. Con ellos encendidos el procesador también (``Quant.integers``), así que el resultado no
        depende de quién calcule cada experto. Se aparta del de FP32 en unas 5 cienmilésimas.
        """
        path = Path(__file__).with_name("_tensor.ptx")
        if os.environ.get("KIBO_TENSOR") != "1" or not path.exists():
            return None
        major, device, module = ctypes.c_int(), ctypes.c_int(), ctypes.c_void_p()
        try:
            self.call("cuDeviceGet", ctypes.byref(device), 0)
            self.call("cuDeviceGetAttribute", ctypes.byref(major), 75, device)  # 75: capacidad de cálculo, la cifra mayor
            if major.value < 8:
                return None
            self.call("cuModuleLoadData", ctypes.byref(module), path.read_bytes() + b"\0")
        except (GpuError, AttributeError):
            return None
        return module

    def wake_tensor(self):
        """Los enciende solo si en esta tarjeta dan los mismos bits que ``kibo_whole`` en el procesador."""
        crew = self.crew
        try:
            for kind in sorted(SURE):
                crew.sure[kind] = crew.kernels[f"sure{kind}"] = ctypes.c_void_p()
                self.call("cuModuleGetFunction", ctypes.byref(crew.sure[kind]), self.tensor, f"kibo_sure{kind}".encode())
            crew.tensor_check()
        except GpuError:
            crew.sure, crew.tensor_on = {}, False

    def fix(self):
        """Lo que se queda siempre en la tarjeta, además de los expertos."""

    def settled(self):
        """Última comprobación de quien hereda."""

    def settle(self):
        """Reparte entre los expertos la memoria que queda por encima de la reserva."""
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        have = sum(n for _, n in self.blocks)
        room = min((free.value - self.reserve) // self.expert_bytes, self.model.n * self.model.experts - have)
        if self.model.gpu_mib:
            room = min(room, self.model.gpu_mib * MIB // self.expert_bytes - have)
        while room > 0:
            n = min(room, GROUP)
            try:
                place = self.alloc(n * self.expert_bytes)
            except GpuError:
                break  # otra aplicación tomó memoria entretanto
            self.blocks.append((place, n))
            self.free += [place + i * self.expert_bytes for i in range(n)]
            room -= n

    @property
    def loan(self):
        return sum(self.loans.values())

    def lend(self, size, who="vista"):
        """Aparta ``size`` bytes para ``who``, o los recupera con 0."""
        before, self.loans[who] = self.loans.get(who, 0), size
        self.reserve += size - before
        if size == before:
            return
        self.model.cache  # noqa: B018 - el bucle nativo tiene que volver a mirar qué hay en la tarjeta
        self.ready()
        if size > before:
            while self.spare() < size - before + 64 * MIB and self.yield_block():
                pass
        else:
            self.settle()
        self.slots = sum(n for _, n in self.blocks)
        self.used = self.slots * self.expert_bytes

    def yield_block(self):
        """Devuelve a la tarjeta el bloque de sitios cuyos expertos se usan menos."""
        if not self.blocks:
            return False
        use, owner = self.model.use, {place: key for key, place in self.items.items()}
        each = self.expert_bytes
        inside = lambda block: [owner[p] for p in range(block[0], block[0] + block[1] * each, each) if p in owner]  # noqa: E731
        block = min(self.blocks, key=lambda b: sum(float(use[k]) for k in inside(b)))
        for key in inside(block):
            self.here[key] = False
            del self.items[key]
        first, last = block[0], block[0] + block[1] * each
        self.free = [p for p in self.free if not first <= p < last]
        self.blocks.remove(block)
        self.call("cuMemFree_v2", ctypes.c_uint64(first))
        return True

    def put(self, place, parts):
        """Gira las tres matrices: compuerta y valor quedan como una sola, y detrás la salida."""
        m, (gate, up, down) = self.model, parts
        for first, rows, all_rows, at, part in ((0, m.i, 2 * m.i, 0, gate), (m.i, m.i, 2 * m.i, 0, up), (0, m.h, m.h, gate.nbytes + up.nbytes, down)):
            units = part.nbytes // rows // 2
            self.upload(self.staging, part)
            self.run("flip", rows * units, (self.staging, place + at), (first, rows, all_rows, units))

    def keep(self, key, parts):
        place = self.free.pop()
        self.items[key] = place
        self.put(place, parts)
        self.copies += 1

    def sample(self, form, r):
        """Un experto al azar con los formatos ``form``."""
        m, parts = self.model, []
        for i, rows, cols in ((1, m.i, m.h), (2, m.i, m.h), (3, m.h, m.i)):
            parts.append(self.weights(form >> 8 * i & 255, rows, cols, r))
        return parts

    @staticmethod
    def weights(code, rows, cols, r):
        """Una matriz al azar en uno de los formatos, con escalas de tamaño normal."""
        raw = r.integers(0, 256, (rows * cols // 256, BYTES[code]), np.uint8)
        if code == 8:
            each = raw.reshape(-1, 34)
            each[:, :2] = r.uniform(1e-4, 4e-4, (len(each), 1)).astype(np.float16).view(np.uint8)
        else:
            raw[:, slice(208, 210) if code == 14 else slice(0, 4)] = r.uniform(1e-4, 4e-4, (len(raw), 1 if code == 14 else 2)).astype(np.float16).view(np.uint8)
        return raw.reshape(-1)

    def fill(self, use, cache):
        """De una vez, los expertos más usados que ya están en la RAM: así la respuesta empieza a toda velocidad."""
        order = np.where(cache.items.here & ~self.here, use, 0).ravel()
        for i in np.argsort(-order, kind="stable")[: len(self.free)].tolist():
            key = divmod(i, use.shape[1])
            slot = cache.items.get(key)
            if order[i] <= 0:
                break
            if slot is None or key in cache.busy or slot.loading or slot.state != slot.DONE:
                continue
            self.keep(key, slot.parts)
            self.here[key] = True
            cache.free.append(cache.items.pop(key))

    def check(self):
        """Un experto al azar de cada formato debe dar aquí los mismos bits que en la CPU."""
        m, b, r = self.model, self.board, np.random.default_rng(0)
        place = self.free[-1]
        for form in {w["format"] for w in m.layers}:
            kinds = [form >> 8 * i & 255 for i in (1, 2, 3)]
            parts = self.sample(form, r)
            x = r.standard_normal(m.h).astype(np.float32)
            gate, up, mid, y, got = (np.empty(n, np.float32) for n in (m.i, m.i, m.i, m.h, m.h))
            short = lambda x, w, rows, cols, code, y: m.lib.kibo_short(x.ctypes.data, w.ctypes.data, rows, cols, code, y.ctypes.data)
            short(x, parts[0], m.i, m.h, kinds[0], gate), short(x, parts[1], m.i, m.h, kinds[1], up)
            m.lib.kibo_silu(gate.ctypes.data, up.ctypes.data, m.i, mid.ctypes.data)
            short(mid, parts[2], m.h, m.i, kinds[2], y)
            self.put(place, parts)
            v, unit, total = np.empty(m.h, np.int16), np.empty(m.h // 32, np.float32), np.empty(m.h // 32, np.float32)
            m.lib.kibo_brief_input(x.ctypes.data, m.h, v.ctypes.data, unit.ctypes.data, total.ctypes.data)
            self.upload(b.ints, np.concatenate((v.view(np.uint8), unit.view(np.uint8), total.view(np.uint8))))
            units = b.ints + 2 * m.h
            wide, more = 2 * m.i, (place, *[0] * 7)
            self.run("crowdk", wide, (b.ints, units, units + m.h // 8, b.wides), (wide, m.h // 256, 1, 0, 0, kinds[0]), more)
            self.run("narrowk", m.i // 32, (b.wides, b.mints, b.munits, b.msums), (m.i, 1))
            self.run("crowdk", m.h, (b.mints, b.munits, b.msums, b.out), (m.h, m.i // 256, 1, parts[0].nbytes + parts[1].nbytes, 1, kinds[2]), more)
            self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(got.ctypes.data), ctypes.c_uint64(b.out), ctypes.c_size_t(got.nbytes))
            if got.tobytes() != y.tobytes():
                return False
        return True

    def profile(self, times=40):
        """Milisegundos de un encargo completo con 1, 2, 4 y 8 expertos, y de un viaje vacío: solo, con su espera, y encadenado."""
        m, b = self.model, self.board
        self.ready()
        form, where = m.layers[0]["format"], ([*self.items.values()] + self.free)[:8]
        gate, last = form >> 8 & 255, form >> 24 & 255
        wide, units, skip = 2 * m.i, b.ints + 2 * m.h, 2 * m.layers[0]["experts"][0][0][2]
        data, back = np.ones(2 * m.h + m.h // 4, np.uint8), np.empty(m.h * m.top, np.float32)

        def work(n):
            self.upload(b.ints, data)
            if n:
                more = (*where[:n], *[0] * (8 - n))
                self.run("crowdk", wide * n, (b.ints, units, units + m.h // 8, b.wides), (wide, m.h // 256, n, 0, 0, gate), more)
                self.run("narrowk", m.i // 32 * n, (b.wides, b.mints, b.munits, b.msums), (m.i, n))
                self.run("crowdk", m.h * n, (b.mints, b.munits, b.msums, b.out), (m.h, m.i // 256, n, skip, 1, last), more)

        out = {}
        for n in [k for k in (0, 1, 2, 4, 8) if k <= min(len(where), m.top)]:
            wait = lambda n=n: self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(back.ctypes.data), ctypes.c_uint64(b.out), ctypes.c_size_t(4 * m.h * max(n, 1)))
            work(n), wait()
            marks = [time.perf_counter()]
            for _ in range(times):
                work(n), wait()
            marks.append(time.perf_counter())
            for _ in range(times):
                work(n)
            wait()
            marks.append(time.perf_counter())
            out[f"expertos_{n}"] = [round(1000 * (y - x) / times, 3) for x, y in zip(marks, marks[1:], strict=False)]
        return out

    def ready(self):
        """Antes de cada palabra: las llamadas son para la tarjeta en este hilo."""
        self.call("cuCtxSetCurrent", self.context)
