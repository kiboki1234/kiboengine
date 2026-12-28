"""Expertos GGUF de formatos K en una GPU NVIDIA, para un token.

La tarjeta guarda los expertos más usados y los calcula mientras el procesador hace los demás. Da los mismos
bits que la CPU, así que el resultado no depende de dónde esté cada uno.
"""

import ctypes
import os
import time
from pathlib import Path

import numpy as np

from .gemma_gpu import CALLS, CHUNK, Board, Card
from .swarm_gpu import MIB, GpuError, Vigil

KERNELS = "flip", "crowdk", "narrowk", "vigil"
GROUP = 32  # sitios que se piden juntos: la tarjeta reserva por bloques de 2 MiB y uno a uno se perdería una cuarta parte


class QuantCard(Card):
    """``model``: un Quant ya cargado en RAM."""

    FILL = 12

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
        for k in KERNELS:
            self.kernels[k] = ctypes.c_void_p()
            self.call("cuModuleGetFunction", ctypes.byref(self.kernels[k]), module, f"kibo_{k}".encode())
            if k != "vigil":
                setattr(b, k, self.kernels[k].value)
        for k, call in zip(("launch", "upload", "download", "query", "current"), CALLS, strict=True):
            setattr(b, k, ctypes.cast(getattr(self.lib, call), ctypes.c_void_p).value)
        b.context = self.context.value
        self.expert_bytes, self.reserve = -(-m.expert_bytes // 256) * 256, reserve_mib * MIB
        self.staging = self.alloc(min(CHUNK, 2 * self.expert_bytes))
        b.ints, b.out = self.alloc(2 * m.h + m.h // 4), self.alloc(4 * m.h * (m.top + 1))
        b.wides, b.mints, b.munits, b.msums = (self.alloc(k * m.i * m.top) for k in (8, 2, 1, 1))
        if self.awake:
            self.vigil = Vigil(m.lib, self.lib, self.context, self.kernels["vigil"], self.alloc(16384))
            b.watch = self.vigil.handle
        self.here = np.zeros((m.n, m.experts), bool)
        self.items, self.free, self.hits, self.copies = {}, [], 0, 0
        self.settle()
        if not self.free:
            raise GpuError("No queda memoria de vídeo libre")
        if not self.check():
            raise GpuError("Esta tarjeta no da los mismos resultados que la CPU")
        self.slots = len(self.free)
        self.used = self.slots * self.expert_bytes

    def settle(self):
        """Reparte entre los expertos la memoria que queda por encima de la reserva."""
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        room = min((free.value - self.reserve) // self.expert_bytes, self.model.n * self.model.experts)
        if self.model.gpu_mib:
            room = min(room, self.model.gpu_mib * MIB // self.expert_bytes)
        while room > 0:
            n = min(room, GROUP)
            try:
                place = self.alloc(n * self.expert_bytes)
            except GpuError:
                break  # otra aplicación tomó memoria entretanto
            self.free += [place + i * self.expert_bytes for i in range(n)]
            room -= n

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

    def check(self):
        """Un experto al azar de cada formato debe dar aquí los mismos bits que en la CPU."""
        m, b, r = self.model, self.board, np.random.default_rng(0)
        sizes = {12: 144, 13: 176, 14: 210}
        place = self.free[-1]
        for form in {w["format"] for w in m.layers}:
            kinds = [form >> 8 * i & 255 for i in (1, 2, 3)]
            parts = []
            for code, rows, cols in zip(kinds, (m.i, m.i, m.h), (m.h, m.h, m.i), strict=True):
                raw = r.integers(0, 256, (rows * cols // 256, sizes[code]), np.uint8)
                raw[:, slice(208, 210) if code == 14 else slice(0, 4)] = r.uniform(1e-4, 4e-4, (len(raw), 1 if code == 14 else 2)).astype(np.float16).view(np.uint8)
                parts.append(raw.reshape(-1))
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
