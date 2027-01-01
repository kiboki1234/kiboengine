"""Enjambre: modelos con expertos (MoE) leyendo del SSD solo los expertos elegidos.

Los pesos se usan en el formato en que se publicaron: expertos MXFP4 o BF16 y resto BF16. No hay
cuantización añadida ni cambios en el enrutamiento. La aritmética es FP32 en CPU.

* Los pesos compartidos se leen a RAM. No se asignan desde el archivo (mmap): en Windows, una
  lectura directa de un archivo que además está asignado espera a las demás, y el SSD rinde como
  si solo recibiera una petición.
* Cada experto ocupa unos 13 MB. Unos hilos nativos (``swarm.cpp``) leen y otros calculan, de
  modo que mientras unos expertos llegan del disco otros ya se multiplican. Python solo decide.
* Una caché conserva los expertos usados con más frecuencia reciente y se reduce si falta RAM.
* ``ahead`` estima los expertos de la capa siguiente y adelanta su lectura. Nunca cambia el
  enrutamiento. Por defecto solo actúa si en la caché no caben los expertos de un token: con
  más caché ganó un 3 % de velocidad a cambio de leer un 56 % más.
* Con una GPU NVIDIA, los expertos más usados se quedan en la memoria de vídeo y se calculan
  allí. El resultado es idéntico bit a bit al de la CPU. Si la GPU falla, sigue la CPU.

Este módulo no importa PyTorch. Lo propio de cada modelo está en ``families.py``.

    python -m kiboengine.swarm models/gpt-oss-20b --prompt "¿Por qué el cielo es azul?"
"""

import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import wait
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import reading, tuning
from .bucle import Loop, Start, Word
from .core.cache import ExpertCache, Forecast, Lookahead, Memory, Pool
from .core import twin
from .core.native import MIB, Attend, Job, native  # noqa: F401
from .core.store import Checkpoint, Reader, Slot  # noqa: F401
from .families import family, read_config
from .memo import STEP, Memo
from .swarm_gpu import Gpu, GpuError, present

PIECE = 2048  # tokens por tanda en la atención. Múltiplo de 16, el reparto de kibo_attend.
BULK = 24  # Tokens de un experto a partir de los cuales compensa enviarlo a la GPU.
DENSE = 64  # Lo mismo para las matrices de atención.
FADE = 0.93  # lo que recuerda la RAM de cada palabra escrita a la siguiente
HABIT = 0.2  # peso de un texto leído frente a lo aprendido al escribir. Elegido con rutas grabadas de gpt-oss-120b


class Lost(Exception):
    """La tarjeta falló y se llevó el resumen de lo leído."""


def yarn(cfg):
    rp = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    kind = rp.get("rope_type", rp.get("type", "default"))
    base = float(rp.get("rope_theta") or cfg["rope_theta"])
    dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    freq = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    if kind == "default":
        return (1 / freq).astype(np.float32), 1.0
    if kind != "yarn":
        raise ValueError(f"RoPE no admitido: {kind}")
    factor = float(rp["factor"])
    original = rp.get("original_max_position_embeddings") or cfg["max_position_embeddings"]

    def correction(turns):
        return dim * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(base))

    low, high = correction(rp.get("beta_fast") or 32), correction(rp.get("beta_slow") or 1)
    if rp.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    ramp = np.clip((np.arange(dim // 2) - low) / max(high - low, 0.001), 0, 1)
    inv = ramp / (factor * freq) + (1 - ramp) / freq
    scale = rp.get("attention_factor") or (0.1 * math.log(factor) + 1 if factor > 1 else 1.0)
    return inv.astype(np.float32), float(scale)


class Output:
    """Matriz de salida resumida en un byte por peso, para elegir la palabra más probable.

    El resumen acota por arriba y por abajo cada puntuación. Las palabras que no pueden ganar se
    descartan y las demás se calculan con sus pesos originales, leídos por filas: la elegida es
    siempre la misma que con la matriz completa, con la mitad de RAM y de lecturas de memoria.
    """

    STEP = 8192  # filas por lectura al cargar
    KEEP = 4096  # filas originales que se conservan
    LEVELS = 8191

    def __init__(self, reader, key):
        self.reader, self.lib = reader, reader.lib
        self.path, self.offset, (self.rows, self.cols), dtype = reader.files.info[key]
        if dtype != "BF16" or self.cols % 16 or self.cols > 16384:
            raise ValueError("Matriz de salida sin resumen posible")
        self.brief = np.empty((self.rows, self.cols), np.int8)
        self.scale, self.error, self.norm = (np.empty(self.rows, np.float32) for _ in range(3))
        self.sums = np.empty(self.rows, np.int32)
        self.kept = OrderedDict()
        self.asked = self.count = 0
        size = 2 * self.cols
        for a in range(0, self.rows, self.STEP):
            n = min(self.STEP, self.rows - a)
            (part,) = reader.pull([(self.path, self.offset + a * size, n * size)])
            places = (part.ctypes.data, n, self.cols, *(x[a:].ctypes.data for x in (self.brief, self.scale, self.error, self.norm)))
            if not self.lib.kibo_brief(*places):
                raise ValueError("Matriz de salida con valores no finitos")

    def bytes(self):
        return sum(x.nbytes for x in (self.brief, self.scale, self.error, self.norm, self.sums))

    def original(self, ids):
        """Filas con sus pesos originales. Se leen del disco solo las que no se usaron hace poco."""
        size, kept = 2 * self.cols, self.kept
        missing = [t for t in ids if t not in kept]
        if missing:
            parts = self.reader.pull([(self.path, self.offset + t * size, size) for t in missing])
            kept.update((t, part.copy().view(np.uint16)) for t, part in zip(missing, parts, strict=True))
        for t in ids:
            kept.move_to_end(t)
        out = np.stack([kept[t] for t in ids])
        while len(kept) > self.KEEP:
            kept.popitem(last=False)
        return out

    def rivals(self, x):
        """Palabras que podrían tener la puntuación más alta, en orden."""
        peak = float(np.abs(x).max())
        length = float(np.linalg.norm(x.astype(np.float64)))
        if not math.isfinite(length) or length == 0:
            return None
        unit = peak / self.LEVELS
        small = np.rint(x / unit).astype(np.int16)
        self.lib.kibo_brief_dense(self.reader.engine[1], small.ctypes.data, self.brief.ctypes.data, self.rows, self.cols, self.sums.ctypes.data)
        # |w·x - s q·x'| <= |w - s q| |x| + (|w| + |w - s q|) |x - x'|, más el redondeo de las sumas FP32.
        off = float(np.linalg.norm(x.astype(np.float64) - small * np.float64(unit))) + (4e-9 * self.cols + 2e-6) * length
        score = self.sums * (self.scale * np.float32(unit))
        margin = self.error * np.float32(length + off) + self.norm * np.float32(off)
        margin += np.abs(score) * np.float32(1e-6)
        return np.flatnonzero(score + margin >= (score - margin).max())

    def best(self, x):
        """La palabra que elegiría ``argmax`` sobre todas las puntuaciones."""
        ids = self.rivals(x)
        if ids is None:
            ids = np.arange(self.rows)
        self.asked += 1
        self.count += len(ids)
        best, chosen = -math.inf, int(ids[0])
        for a in range(0, len(ids), self.KEEP):
            part = ids[a : a + self.KEEP].tolist()
            weight, y = self.original(part), np.empty(len(part), np.float32)
            self.lib.kibo_bf16(x.ctypes.data, 1, weight.ctypes.data, len(part), self.cols, 0, len(part), y.ctypes.data)
            j = int(y.argmax())
            if y[j] > best:
                best, chosen = float(y[j]), part[j]
        return chosen


class Swarm(Reader):
    slow = 0.93  # como ``FADE``, para la tarjeta

    def __init__(self, root, *, context=1024, cache_mib=1024, threads=4, reserve_mib=1536, ahead=None, readers=4, trace=None, gpu_mib=0, grow_mib=0, look=0, second=True, video_mib=512, hold=None, awake=False, memo=None, stretch=None, bulk=None):
        c = read_config(root)
        f = self.family = family(c)
        self.cfg = c = f.cfg
        if not 1 <= context <= f.limit or threads < 1:
            raise ValueError("Contexto o hilos inválidos")
        super().__init__(root, readers, threads)
        self.h, self.i, self.n = f.hidden, f.inner, f.layers
        self.q, self.k, self.d = f.heads, f.groups, f.head
        self.experts, self.top, self.eps, self.window = f.experts, f.top, f.eps, f.window
        self.setup_rope(c)
        self.context, self.trace = context, trace
        self.turn, self.pool = (None, None, None), Pool()
        self.look = Lookahead(look, self.top, self.lib) if look else None
        self.job_kind = f.kind
        self.memo = Memo(memo, root, f.rooms()) if memo and f.kind != 4 else None
        self.longest = stretch  # tokens que se leen juntos como mucho. None: según la RAM libre
        self.few = BULK if bulk in (None, "medir") else bulk  # tokens de un experto desde los que va a la tarjeta
        self.few_dense = DENSE if bulk in (None, "medir") else bulk
        self.weigh = bulk == "medir"  # lo decide midiendo en este equipo
        self.recalled = 0  # tokens de la última entrada que no hizo falta leer
        self.kept = set()  # expertos reservados para la capa que se está leyendo
        self.hidden = None  # estado de la última palabra tras la atención, para pronosticar
        self.forget()
        self.progress = None  # se llama con (capas hechas, capas totales) al leer una entrada
        self.layers = [self.load_layer(l) for l in range(self.n)]
        self.load_tail()
        # En un GGUF, cada capa puede llevar su formato: la ranura es para el mayor.
        sizes = [max(s) for s in zip(*([size for _, _, size in w["experts"][0]] for w in self.layers), strict=True)]
        self.expert_bytes = sum(sizes)
        self.threads = threads
        self.gpu, self.gpu_items, self.gpu_error = None, {}, None
        self.gpu_hits = self.gpu_copies = self.gpu_left = 0
        self.gpu_seconds = 0.0
        if gpu_mib is None or gpu_mib > 0:  # None: toda la libre menos una reserva
            try:
                shapes = self.shared_shapes()
                shapes.append((67, self.h))  # la que usa la comprobación de arranque
                room = dict(dense=max(2 * a * b for a, b in shapes), dense_rows=max(a for a, _ in shapes))
                room["dense_rows"] = max(room["dense_rows"], *(b for _, b in shapes))
                extras = tuple(4 * x.shape[1] for x in self.layers[0]["extras"])
                room.update(kind=f.kind, extras=extras, limit_mib=gpu_mib, reserve_mib=video_mib)
                room.update(native=self.lib, awake=awake, desk=min(reading.DESK, 2 * MIB + 8 * self.context * self.d * 48))
                self.duel = None  # milisegundos de la atención de una capa: CPU y tarjeta
                if hold or (hold is None and gpu_mib is None):
                    room.update(shared=self.shared_groups(), worth=None if hold else self.compare)
                self.gpu = Gpu(sizes, self.h, self.i, self.top, self.gate, **room)
                self.gpu.pool = self.pool
                room.clear()
                self.check_gpu(sizes)
                self.give_away()
            except (GpuError, OSError, AttributeError) as exc:
                self.lose_gpu(exc)
        fast = cache_mib * MIB + (len(self.gpu.slots) * self.expert_bytes if self.gpu else 0)
        if ahead is None:
            ahead = 6 if not look and fast < self.expert_bytes * self.n * self.top else 0
        self.ahead = ahead
        # Margen para que siempre haya lecturas, cálculos y pronósticos en vuelo.
        minimum = max(self.top, threads) + threads + ahead + 4 * look
        self.score = np.zeros((self.n, self.experts))
        self.use = np.zeros((self.n, self.experts))  # como score, pero olvida más despacio: para la tarjeta
        self.habit = HABIT  # None: la regla anterior, para comparar
        self.reads = np.zeros((self.n, self.experts))  # lecturas de esta sesión: dicen qué conviene copiar a otro disco
        self.past, self.saved = None, time.monotonic()  # lecturas de otras sesiones
        self.root = Path(root)
        self.twin = twin.attach(self) if second else 0
        self.cache = ExpertCache(sizes, cache_mib * MIB // self.expert_bytes, minimum, self.score, self.engine)
        self.forecast = Forecast(self.n, self.experts, ahead, 0.25) if ahead else None
        self.before = None  # expertos de la capa anterior, por token
        self.guessed = self.guessed_right = 0
        self.hoped = [set() for _ in range(self.n)]  # pronósticos pendientes de cada capa
        self.reserve = reserve_mib * MIB
        self.most = grow_mib * MIB // self.expert_bytes
        self.times = dict(attention=0.0, experts=0.0, head=0.0)
        self.detail = dict(comparar=0.0, guardar=0.0, proyectar=0.0)  # partes de la atención al leer
        self.checked = 0.0

    def setup_rope(self, c):
        self.inv, self.rope_scale = yarn(c)

    def load_tail(self):
        """Lo que va después de la última capa."""
        self.norm = self.floats("model.norm.weight")
        head = "lm_head.weight" if "lm_head.weight" in self.files.info else "model.embed_tokens.weight"
        self.head_key, self.head, self.output = head, None, None
        try:
            self.output = Output(self, head)
        except ValueError:
            self.head = self.view(head)

    def shared_shapes(self):
        """Matrices compartidas que la GPU puede calcular al leer textos."""
        return [w[n][0].shape for w in self.layers for n in ("q", "o")]

    def embedding(self, tokens):
        """Solo las filas pedidas: la tabla completa no ocupa RAM."""
        path, offset, (rows, cols), dtype = self.files.info["model.embed_tokens.weight"]
        kind = np.dtype(self.files.TYPES[dtype])
        ids, place = np.unique(np.asarray(tokens), return_inverse=True)
        if ids[0] < 0 or ids[-1] >= rows:
            raise ValueError("Token fuera del vocabulario")
        size = cols * kind.itemsize
        x = np.stack([p.copy().view(kind) for p in self.pull([(path, offset + int(t) * size, size) for t in ids])])
        return (self.widen(x) if kind == np.uint16 else x.astype(np.float32))[place.reshape(-1)]

    def gate(self, wide):
        mid = np.empty((len(wide), self.i), np.float32)
        for a, b in zip(wide, mid, strict=True):
            self.lib.kibo_gate(a.ctypes.data, self.i, b.ctypes.data)
        return mid

    def load_layer(self, l):
        p = f"model.layers.{l}."
        f = self.files
        out = {}
        for name, rows in (("q", self.q * self.d), ("k", self.k * self.d), ("v", self.k * self.d), ("o", self.h)):
            w = self.view(f"{p}self_attn.{name}_proj.weight")
            if w.dtype != np.uint16 or w.shape[0] != rows:
                raise ValueError("Atención con dimensiones o precisión inesperadas")
            key = f"{p}self_attn.{name}_proj.bias"
            out[name] = w, self.floats(key) if key in f.info else None
        g = self.family
        out.update(
            sinks=self.floats(p + g.sinks) if g.sinks else np.full(self.q, -1e30, np.float32),
            norm1=self.floats(p + "input_layernorm.weight"),
            norm2=self.floats(p + "post_attention_layernorm.weight"),
            router=self.floats(p + g.router) if p + g.router in f.info else None,
            router_bias=self.floats(p + g.router_bias) if g.router_bias else np.zeros(self.experts, np.float32),
            experts=g.expert_table(f.info, l),
            extras=g.extras(self, l),
        )
        for name in ("q_norm", "k_norm"):
            key = f"{p}self_attn.{name}.weight"
            if key in f.info:
                out[name] = self.floats(key)
        for path in {path for row in out["experts"] for path, _, _ in row}:
            self.number(path)
        return out

    def shared_groups(self):
        """Las matrices de atención, agrupadas como se usan: consultas, claves y valores juntas, y la salida."""
        groups = [[w[k][0] for k in names] for w in self.layers for names in (("q", "k", "v"), ("o",))]
        return groups if all(w.shape[1] % 32 == 0 for g in groups for w in g) else ()

    def compare(self, gpu):
        """Mide en este equipo la atención de una capa en la CPU y en la tarjeta. Devuelve si gana la tarjeta."""
        rng, w = np.random.default_rng(2), self.layers[0]
        x, y = (rng.standard_normal((1, n)).astype(np.float32) for n in (w["q"][0].shape[1], w["o"][0].shape[1]))

        def there():
            gpu.touch()
            gpu.tall(0, x), gpu.tall(1, y)

        def here():
            self.linears(x, w["q"], w["k"], w["v"]), self.linears(y, w["o"])

        def median(work, seconds):
            marks, end = [], time.perf_counter() + seconds
            while len(marks) < 9 or time.perf_counter() < end:
                start = time.perf_counter()
                work()
                marks.append(time.perf_counter() - start)
            return 1000 * float(np.median(marks[len(marks) // 2 :]))  # la primera mitad es para que despierte

        self.duel = dict(cpu=round(median(here, 0.1), 3), gpu=round(median(there, 0.6), 3))
        return self.duel["gpu"] < 0.8 * self.duel["cpu"]

    def give_away(self):
        """Suelta la copia en RAM de lo que ya está en la tarjeta, tras comprobar que da los mismos bits."""
        if not self.gpu.held:
            return
        rng = np.random.default_rng(1)
        for index, name in ((0, "q"), (1, "o")):
            weight = self.layers[0][name][0]
            for n in (1, 11):
                x = rng.standard_normal((n, weight.shape[1])).astype(np.float32)
                y = np.empty((n, len(weight)), np.float32)
                self.lib.kibo_bf16(x.ctypes.data, n, weight.ctypes.data, len(weight), weight.shape[1], 0, len(weight), y.ctypes.data)
                got = self.gpu.tall(index, x) if n == 1 else self.gpu.submit(self.gpu.tall, index, x).result()
                if got[:, : len(weight)].tobytes() != y.tobytes():
                    raise GpuError("La GPU no da el mismo resultado que la CPU en la atención")
        for w in self.layers:
            for name in "qkvo":
                w[name] = None, w[name][1]

    def take_back(self):
        """Vuelve a leer del disco las matrices que solo estaban en la tarjeta."""
        for l, w in enumerate(self.layers):
            for name in "qkvo":
                if name in w and w[name][0] is None:
                    w[name] = self.view(f"model.layers.{l}.self_attn.{name}_proj.weight"), w[name][1]

    def held(self, l, part, x):
        """Consultas, claves y valores (0) o la salida (1) de una capa, calculados en la tarjeta. None: toca a la CPU."""
        if self.gpu is None or not self.gpu.held:
            return None
        x = np.ascontiguousarray(x, np.float32)
        try:
            if len(x) == 1:
                return self.timed_gpu(self.gpu.tall, 2 * l + part, x)
            return self.gpu.submit(self.timed_gpu, self.gpu.tall, 2 * l + part, x).result()
        except GpuError as exc:
            self.lose_gpu(exc)
            self.cache.moving.clear()
            return None

    def check_gpu(self, sizes):
        """Un experto aleatorio debe dar los mismos bits en la GPU y en la CPU, con uno o más tokens."""
        rng, gpu = np.random.default_rng(0), self.gpu

        def half(shape):
            return (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

        if self.family.kind == 1:
            parts = [half(n // 2).view(np.uint8) for n in sizes]
        elif self.family.kind == 2:
            parts = [rng.integers(0, 256, n, np.uint8) for n in sizes]
            for part in parts:  # escalas FP16 de tamaño normal, con los dos signos
                part.reshape(-1, 18)[:, 1] = rng.choice([0x20, 0x28, 0xA4], len(part) // 18)
        else:
            low = (0, 118, 0, 118)
            parts = [rng.integers(a, 127 if a else 256, n, np.uint8) for a, n in zip(low, sizes, strict=True)]
        extras = [rng.standard_normal(n // 4).astype(np.float32) for n in gpu.extras]
        slot = gpu.slots[0]
        gpu.submit(gpu.store, slot, [*parts, *extras]).result()
        for n in (1, 13):
            x = rng.standard_normal((n, self.h)).astype(np.float32)
            expected = self.direct(x, parts, extras).tobytes()
            if gpu.submit(gpu.expert, slot, x).result().tobytes() != expected:
                raise GpuError("La GPU no da el mismo resultado que la CPU")
        weight, flat = half((67, self.h)), np.empty((13, 67), np.float32)
        self.lib.kibo_dense_rows(x.ctypes.data, 13, weight.ctypes.data, 67, self.h, flat.ctypes.data)
        if gpu.submit(gpu.dense, weight, x).result().tobytes() != flat.tobytes():
            raise GpuError("La GPU no da el mismo resultado que la CPU en la atención")
        if not reading.exact(gpu, self.lib, self.engine[1]):
            gpu.desk_bytes = 0  # comparar los tokens se queda en la CPU
        if self.weigh:
            self.few, self.few_dense = self.weigh_card(gpu, parts, extras)

    def weigh_card(self, gpu, parts, extras=()):
        """Mide aquí cuántos tokens hacen falta para que compense el viaje a la tarjeta: de un experto y de una matriz."""
        n, rng = 64, np.random.default_rng(3)
        x, out = rng.standard_normal((n, self.h)).astype(np.float32), np.empty((n, self.h), np.float32)
        place = [a.ctypes.data for a in parts] + [None] * (4 - len(parts))
        done, (lib, engine) = np.empty(1, np.int64), self.engine

        def here():
            job = Job(None, *place, *([a.ctypes.data for a in extras] or [None, None]), x.ctypes.data, out.ctypes.data, n, self.i, self.h, 0, self.job_format(0, False))
            lib.kibo_start(engine, ctypes.byref(job))
            while not lib.kibo_collect(engine, done.ctypes.data, 1):
                pass

        def best(work):
            marks = []
            for _ in range(4):
                start = time.perf_counter()
                work()
                marks.append(time.perf_counter() - start)
            return min(marks)

        whole = [*parts, *extras]
        travel = best(lambda: gpu.submit(gpu.store, gpu.staging, whole).result())
        there = best(lambda: gpu.submit(gpu.expert, gpu.staging, x).result()) / n
        cpu = best(here) / n
        self.weighed = dict(cpu_ms=round(1e3 * cpu, 4), tarjeta_ms=round(1e3 * there, 4), viaje_ms=round(1e3 * travel, 3))
        if there >= 0.9 * cpu:  # la tarjeta no gana ni sin contar el viaje
            return 10**9, 10**9
        few = travel / (cpu - there)
        # Una matriz BF16 lleva sus propios bytes por peso: el viaje cuesta en proporción.
        weights = 3 * self.i * self.h
        dense = few * 2 * weights / sum(p.nbytes for p in parts)
        return min(512, max(2, math.ceil(few))), min(1024, max(2, math.ceil(dense)))

    def direct(self, x, parts, extras):
        """Un experto completo en este hilo, con el mismo orden de sumas que el motor nativo."""
        n, i, lib = len(x), self.i, self.lib
        out = np.empty((n, self.h), np.float32)
        if self.family.kind == 1:
            gate, up, mid = (np.empty((n, i), np.float32) for _ in range(3))
            for weight, y in ((parts[0], gate), (parts[1], up)):
                lib.kibo_dense_rows(x.ctypes.data, n, weight.ctypes.data, i, self.h, y.ctypes.data)
            for a, b, c in zip(gate, up, mid, strict=True):
                lib.kibo_silu(a.ctypes.data, b.ctypes.data, i, c.ctypes.data)
            lib.kibo_dense_rows(mid.ctypes.data, n, parts[2].ctypes.data, self.h, i, out.ctypes.data)
            return out
        wide = np.empty((n, 2 * i), np.float32)
        if self.family.kind == 2:
            mid = np.empty((n, i), np.float32)
            lib.kibo_q4(x.ctypes.data, n, parts[0].ctypes.data, 2 * i, self.h, wide.ctypes.data)
            for a, b in zip(wide, mid, strict=True):
                lib.kibo_gelu(a.ctypes.data, a[i:].ctypes.data, i, b.ctypes.data)
            lib.kibo_q4(mid.ctypes.data, n, parts[1].ctypes.data, self.h, i, out.ctypes.data)
            return out
        self.product(x, parts[0], parts[1], extras[0], wide)
        self.product(self.gate(wide), parts[2], parts[3], extras[1], out)
        return out

    def lose_gpu(self, error):
        """Sigue solo con la CPU. Los expertos que estaban en la GPU se volverán a leer."""
        self.gpu_error = str(error)
        self.gpu_items.clear()
        gpu, self.gpu = self.gpu, None
        if gpu is not None:
            gpu.close()
            self.take_back()

    def product(self, x, blocks, scales, bias, out):
        n, rows = out.shape
        self.lib.kibo_mxfp4(
            x.ctypes.data, n, blocks.ctypes.data, scales.ctypes.data, bias.ctypes.data, rows, x.shape[1] // 32, out.ctypes.data
        )

    def close(self):
        if self.loop:
            self.loop.close()
            self.loop = False
        if self.memo is not None:
            self.memo.close()
            self.memo = None
        if self.gpu is not None:
            self.gpu.close()
            self.gpu = None
        twin.remember(self)
        super().close()

    def linear(self, x, weight, bias=None):
        """BF16 repartido por filas entre los hilos nativos."""
        rows, cols = weight.shape
        x = np.ascontiguousarray(x, np.float32)
        if self.gpu is not None and len(x) >= max(self.few_dense, 2) and cols % 8 == 0:
            try:
                y = self.gpu.submit(self.timed_gpu, self.gpu.dense, weight, x).result()
                return y if bias is None else y + bias
            except GpuError as exc:
                self.lose_gpu(exc)
                self.cache.moving.clear()
        y = np.empty((len(x), rows), np.float32)
        self.lib.kibo_dense(self.engine[1], x.ctypes.data, len(x), weight.ctypes.data, rows, cols, y.ctypes.data)
        return y if bias is None else y + bias

    def linears(self, x, *pairs):
        """Varios productos de la misma entrada. Con pocos tokens van en un solo reparto entre hilos."""
        if self.gpu is not None and len(x) >= max(self.few_dense, 2):
            if x.shape[1] % 8 == 0:
                try:
                    out = self.gpu.submit(self.timed_gpu, self.gpu.denses, [w for w, _ in pairs], x).result()
                    return [y if bias is None else np.add(y, bias, y) for y, (_, bias) in zip(out, pairs, strict=True)]
                except GpuError as exc:
                    self.lose_gpu(exc)
                    self.cache.moving.clear()
            return [self.linear(x, *pair) for pair in pairs]
        x = np.ascontiguousarray(x, np.float32)
        out = [np.empty((len(x), len(w)), np.float32) for w, _ in pairs]
        rows = (ctypes.c_ssize_t * len(pairs))(*(len(w) for w, _ in pairs))
        weights, places = ((ctypes.c_void_p * len(pairs))(*(a.ctypes.data for a in arrays)) for arrays in ([w for w, _ in pairs], out))
        self.lib.kibo_dense_group(self.engine[1], x.ctypes.data, len(x), x.shape[1], len(pairs), weights, rows, places)
        return [y if bias is None else y + bias for y, (_, bias) in zip(out, pairs, strict=True)]

    def rms(self, x, w):
        """Normaliza cada token. Con varios, en el núcleo nativo y repartido entre los hilos."""
        if len(x) < 2:
            return self.plain_rms(x, w)
        x, w = np.ascontiguousarray(x, np.float32), np.ascontiguousarray(w, np.float32).reshape(-1)
        out, d = self.pool.take(x.shape), x.shape[-1]
        self.lib.kibo_norm(self.engine[1], x.ctypes.data, x.size // d, d, w.ctypes.data, len(w), self.eps, out.ctypes.data)
        return out

    def plain_rms(self, x, w):
        mean = np.add.reduce(x * x, -1, keepdims=True)  # np.mean, sin sus comprobaciones
        mean /= x.shape[-1]
        mean += self.eps
        return x / np.sqrt(mean, mean) * w

    def rotate(self, x, start):
        """x: [n, cabezas, d]"""
        if self.turn[0] != (start, len(x)):  # los mismos ángulos sirven para todas las capas
            angle = np.arange(start, start + len(x), dtype=np.float32)[:, None] * self.inv
            self.turn = (start, len(x)), (np.cos(angle) * self.rope_scale)[:, None], (np.sin(angle) * self.rope_scale)[:, None]
        _, c, s = self.turn
        return self.turned(x, c, s)

    def turned(self, x, cos, sin):
        x, cos, sin = (np.ascontiguousarray(a, np.float32) for a in (x, cos, sin))
        out = self.pool.take(x.shape)
        self.lib.kibo_spin(self.engine[1], x.ctypes.data, *x.shape, cos.ctypes.data, sin.ctypes.data, out.ctypes.data)
        return out

    def attention(self, l, x):
        """La atención de una capa. Las entradas largas van por tandas: cada una ve las claves de las anteriores."""
        if len(x) <= PIECE:
            return self.attention_piece(l, x, self.pos)
        # Ninguna tanda de un solo token: sumaría en otro orden.
        starts = list(range(0, len(x) - 1, PIECE))
        cuts = zip(starts, [*starts[1:], len(x)], strict=True)
        return np.concatenate([self.attention_piece(l, x[a:b], self.pos + a) for a, b in cuts])

    def reader(self):
        """La tarjeta que ayuda a leer textos, si hay."""
        return self.gpu

    def compare_tokens(self, l, q, memory, at, scale):
        """Compara cada token con los anteriores y mezcla sus valores. En la tarjeta o en la CPU, con los mismos bits."""
        n, heads, d = q.shape
        sinks, window, groups = self.layers[l]["sinks"], self.window[l] or 0, len(memory.keys)
        out = self.pool.take((n, heads, d))
        gpu = self.reader()
        if gpu is not None and reading.fits(n, at, window, heads // groups, d, gpu.desk_bytes):
            try:
                gpu.submit(self.timed_gpu, gpu.attend, q, memory.keys, memory.values, sinks, at, window, scale, out).result()
                return out
            except GpuError as exc:
                self.lose_gpu(exc)
                self.cache.moving.clear()
        address = [a.ctypes.data for a in (q, memory.keys, memory.values, sinks, out)]
        shape = n, heads, groups, d, memory.keys.shape[1], at, window
        self.lib.kibo_attend(self.engine[1], ctypes.byref(Attend(*address, *shape, scale)))
        return out

    def attention_piece(self, l, x, start):
        w, n = self.layers[l], len(x)
        y = self.held(l, 0, x)
        if y is None:
            t = time.perf_counter()
            q, k, v = self.linears(x, w["q"], w["k"], w["v"])
            self.detail["proyectar"] += time.perf_counter() - t
        else:
            q, k, v = np.split(y, (self.q * self.d, (self.q + self.k) * self.d), 1)
            q, k, v = (part if w[name][1] is None else part + w[name][1] for part, name in ((q, "q"), (k, "k"), (v, "v")))
        q, k = self.family.norm_queries(w, q, k, self.rms)
        q = self.rotate(q.reshape(n, self.q, self.d), start)
        k = self.rotate(k.reshape(n, self.k, self.d), start)
        v = v.reshape(n, self.k, self.d)
        memory = self.memory[l]
        at = memory.room(start, n)
        memory.keys[:, at : at + n] = k.transpose(1, 0, 2)
        memory.values[:, at : at + n] = v.transpose(1, 0, 2)
        q = np.ascontiguousarray(q, np.float32)
        t = time.perf_counter()
        out = self.compare_tokens(l, q, memory, at, self.d**-0.5)
        self.detail["comparar"] += time.perf_counter() - t
        self.note(l, memory, start, n)
        memory.trim(start + n)
        y = self.held(l, 1, out.reshape(n, -1))
        if y is None:
            return self.linear(out.reshape(n, -1), *w["o"])
        return y if w["o"][1] is None else y + w["o"][1]

    def fetch(self, l, e, slot, priority):
        self.reads[l, e] += 1
        slot.load(self.numbers, self.layers[l]["experts"][e], priority)

    def job_format(self, l, single):
        """El formato de los expertos de la capa ``l`` para el núcleo."""
        return self.job_kind if single else self.family.kind

    def settle_moves(self):
        """Registra las copias a la GPU terminadas y libera su ranura en RAM."""
        cache = self.cache
        for key in [k for k, job in cache.moving.items() if job.done()]:
            target, slot = cache.moving.pop(key).result()
            self.gpu_items[key] = target
            if cache.items.get(key) is slot and key not in cache.busy:
                cache.free.append(cache.items.pop(key))

    def promote(self, l, wanted):
        """Copia a la GPU los expertos recién usados que valgan más que los que ya guarda."""
        try:
            self.settle_moves()
            cache, score = self.cache, self.use  # olvida despacio: sacar un experto de la tarjeta obliga a leerlo otra vez
            ready = [(l, e) for e in wanted if (l, e) in cache.items and (l, e) not in self.gpu_items]
            for key in sorted((k for k in ready if k not in cache.moving), key=lambda k: -score[k]):
                if self.gpu_left <= 0:
                    return
                if self.gpu.free:
                    target = self.gpu.free.pop()
                else:
                    worst = min(self.gpu_items, key=lambda k: score[k], default=None)
                    if worst is None or score[worst] * 1.5 >= score[key]:
                        return
                    target = self.gpu_items.pop(worst)
                slot, layer = cache.items[key], self.layers[l]
                parts = [*slot.parts, *(x[key[1]] for x in layer["extras"])]

                def copy(target=target, slot=slot, parts=parts, gpu=self.gpu):
                    gpu.store(target, parts)
                    return target, slot

                cache.moving[key] = self.gpu.submit(copy)
                self.gpu_left -= 1
                self.gpu_copies += 1
        except GpuError as exc:
            self.lose_gpu(exc)
            self.cache.moving.clear()

    def anticipate(self, l, ids):
        """Adelanta lecturas de la capa ``l`` si hay ranuras que valgan menos que el pronóstico."""
        self.advance(l, self.forecast.guess(l, ids))

    def look_ahead(self, l):
        """Adelanta lo que elegirían ya los selectores de las capas siguientes."""
        for distance in range(1, min(self.look.reach, self.n - 1 - l) + 1):
            self.advance(l + distance, self.look.guess(l + distance, distance, self.preview(l + distance), self.present(l + distance)))

    def preview(self, l):
        """Preferencias del selector de la capa ``l`` con el estado que hay ahora."""
        w = self.layers[l]
        return (self.rms(self.hidden, w["norm2"]) @ w["router"].T + w["router_bias"])[-1]

    def away(self):
        """Expertos que otra memoria guarda aparte."""
        return ()

    def present(self, l):
        return self.cache.items.here[l]

    def advance(self, l, experts):
        for e in experts:
            key = (l, e)
            if key in self.cache.items or key in self.gpu_items or key in self.away():
                continue
            slot = self.cache.place(key, guess=True)
            if slot is None:
                return
            self.guessed += 1
            self.hoped[l].add(key)
            self.fetch(l, e, slot, 1)

    def leanings(self, l, x):
        """Lo que elegiría el selector de la capa ``l`` con un estado cercano."""
        w = self.layers[l]
        return self.steady(self.rms(x, w["norm2"]), w["router"]) + w["router_bias"]

    def foresee(self, l, x):
        """Al leer un texto: el disco trae los expertos de la capa mientras se calcula su atención.

        El estado de antes de la atención ya acierta casi todos. Lo que sobre se anula en ``discard``.
        """
        n = len(x)
        if n < 32 or self.look is None:
            return
        some = x[:: max(1, n // 512)]
        scores = self.leanings(l, some)
        best = np.argpartition(-scores, self.top - 1, 1)[:, : self.top]
        count = np.bincount(best.ravel(), minlength=self.experts)
        order = np.argsort(-count, kind="stable")[: np.count_nonzero(count)]
        room = max(0, self.cache.limit - 12 - self.threads)
        here = self.present(l)
        # Lo que ya está y lo que se pide queda reservado hasta usarlo: si no, una lectura echaría a otra.
        # Siempre quedan ranuras sin reservar para lo que no se previó.
        self.kept.update([(l, int(e)) for e in order if here[e] and (l, int(e)) in self.cache.items][: room * 3 // 4])
        self.cache.busy |= self.kept
        for e in [int(e) for e in order if not here[e]][: room * 3 // 4 - len(self.kept)]:
            self.advance(l, [e])
            if (l, e) in self.cache.items:
                self.kept.add((l, e))
                self.cache.busy.add((l, e))

    def soonest(self, l, wanted, items):
        """Primero los expertos que ya están en la tarjeta, luego los de la RAM y al final los que están llegando."""
        cache = self.cache.items

        def turn(e):
            slot = cache.get((l, e))
            return 0 if (l, e) in items else 3 if slot is None else 2 if slot.loading else 1

        return sorted(wanted, key=turn)

    def discard(self, l, wanted):
        """Anula los pronósticos fallidos de esta capa cuya lectura no ha empezado."""
        if self.kept:
            self.cache.busy -= {key for key in self.kept if key[1] not in wanted}
            self.kept.clear()
        if self.forecast is None and self.look is None:
            return
        hoped, self.hoped[l] = self.hoped[l], set()
        for key in sorted(hoped):
            slot = self.cache.items.get(key)
            if slot is None or not slot.guess:
                continue
            slot.guess = False
            if key[1] in wanted:
                self.guessed_right += 1
                continue
            if slot.cancel():
                self.cache.drop(key)

    def steady(self, x, w):
        """x @ w.T en el núcleo: el mismo resultado para cada token, vayan los que vayan juntos."""
        x, w = (np.ascontiguousarray(a, np.float32) for a in (x, w))
        out = np.empty((len(x), len(w)), np.float32)
        self.lib.kibo_routes(self.engine[1], x.ctypes.data, len(x), x.shape[1], w.ctypes.data, len(w), out.ctypes.data)
        return out

    def mixture(self, l, x):
        w = self.layers[l]
        return self.mix(l, x, *self.family.choose(self.steady(x, w["router"]) + w["router_bias"]))

    def count_use(self, l, ids):
        """Anota qué expertos se usaron, para decidir cuáles se quedan en memoria.

        Un texto usa casi todos los de la capa, y no los mismos que hacen falta al escribir. Por eso una lectura
        solo pesa ``HABIT``: si borrara lo aprendido, cada respuesta empezaría leyendo del disco lo que ya tuvo.
        """
        n = len(ids)
        if n == 1 or self.habit is None:
            for table, keep in ((self.score, FADE if self.habit else 0.87), (self.use, 0.93)):
                table[l] *= keep**n
                np.add.at(table[l], ids, 1)
            return
        often = np.bincount(ids.reshape(-1), minlength=self.experts) / n
        for table, keep in ((self.score, FADE), (self.use, self.slow)):
            part = self.habit if table[l].any() else 1.0
            table[l] *= 1 - part
            table[l] += part * often / (1 - keep)  # lo que sumaría si se usara así al escribir

    def mix(self, l, x, ids, top):
        """Suma de los expertos ``ids`` de cada token de ``x``, con los pesos ``top``."""
        if self.trace:
            self.trace(l, ids)
        if self.look is not None:
            self.look.learn(l, ids[-1])
        wanted = np.unique(ids).tolist()
        self.count_use(l, ids)
        self.discard(l, set(wanted))
        rows, results = {}, {}
        if len(ids) > 1:
            rows.update(self.rows_of(ids, wanted))
            self.read_text(l, x, ids, wanted, rows, results)
            return self.combine(l, x, ids, top, wanted, rows, results)
        away = [e for e in wanted if (l, e) in self.gpu_items]
        job = self.gpu.submit(self.timed_gpu, self.gpu.compute, [self.gpu_items[l, e] for e in away], x) if away else None
        self.gather(l, x, ids, [e for e in wanted if e not in away], rows, results)
        if away:
            try:
                for e, out in zip(away, job.result(), strict=True):
                    rows[e], results[e] = np.nonzero(ids == e), out[None]
                self.gpu_hits += len(away)
                self.cache.hits += len(away)
            except GpuError as exc:
                self.lose_gpu(exc)
                self.cache.moving.clear()
                self.gather(l, x, ids, away, rows, results)
        return self.combine(l, x, ids, top, wanted, rows, results)

    def rows_of(self, ids, wanted):
        """Por experto, las filas de ``ids`` que lo eligen y en qué columna: todo de una vez, sin recorrer ``ids`` para cada uno."""
        flat = ids.reshape(-1)
        order = np.argsort(flat.astype(np.uint16) if self.experts < 65536 else flat, kind="stable").astype(np.int64)
        token, column = np.divmod(order, ids.shape[1])
        ends = np.cumsum(np.bincount(flat, minlength=self.experts)).tolist()
        return {e: (token[a : ends[e]], column[a : ends[e]]) for e in wanted for a in [ends[e - 1] if e else 0]}

    def combine(self, l, x, ids, top, wanted, rows, results):
        """Suma las salidas de los expertos y ajusta las cachés para lo que viene."""
        if self.gpu is not None:
            self.promote(l, wanted)
        if self.forecast is not None:
            before = self.before if self.before is not None and len(self.before) == len(ids) else None
            self.forecast.learn(l, before, ids)
            self.before = ids
        out = np.zeros_like(x)
        if len(x) > 1:
            parts = []
            for e in wanted:
                token, column = rows[e]
                parts.append((np.ascontiguousarray(token, np.int64), np.ascontiguousarray(top[token, column], np.float32), results[e]))
            places = [(ctypes.c_void_p * len(parts))(*(a.ctypes.data for a in arrays)) for arrays in zip(*parts, strict=True)]
            many = np.array([len(t) for t, _, _ in parts], np.int64)
            self.lib.kibo_pour(self.engine[1], out.ctypes.data, len(x), self.h, len(parts), *places, many.ctypes.data)
            return out
        for e in wanted:  # orden fijo: el resultado no depende de la caché
            token, column = rows[e]
            weight = np.ascontiguousarray(top[token, column], np.float32)
            token = np.ascontiguousarray(token, np.int64)
            self.lib.kibo_add(out.ctypes.data, self.h, token.ctypes.data, weight.ctypes.data, results[e].ctypes.data, len(token))
        return out

    def read_text(self, l, x, ids, wanted, rows, results):
        """Reparte los expertos de una entrada: a la GPU los que atienden a muchos tokens."""
        self.gpu_left = 10**9 if len(ids) < 256 else 4  # copias a la GPU en esta capa
        busy = np.bincount(ids.reshape(-1), minlength=self.experts)
        away = [e for e in wanted if (l, e) in self.gpu_items or busy[e] >= self.few] if self.gpu else []
        near = set(away)
        self.gather(l, x, ids, [e for e in wanted if e not in near], rows, results)
        if away:
            away = self.soonest(l, away, self.gpu_items)
            left = self.bulk(l, x, ids, away, rows, results)
            if left:
                self.gather(l, x, ids, left, rows, results)

    def bulk(self, l, x, ids, wanted, rows, results, items=None):
        """Calcula expertos completos en la GPU. Devuelve los pendientes si la tarjeta falla."""
        cache, layer, (lib, engine), gpu = self.cache, self.layers[l], self.engine, self.reader()
        items = self.gpu_items if items is None else items  # expertos que ya viven en la tarjeta
        queue, lost = deque(), None

        def work(place, slot, parts, data):
            if slot is not None:
                if slot.ticket is not None and lib.kibo_wait(engine, slot.ticket) != Slot.DONE:
                    raise IOError("No se pudo leer un experto del disco")
                gpu.store(place, parts)
            return (gpu.later if hasattr(gpu, "later") else gpu.expert)(place, data)

        def give_back(slot, place):
            if slot is not None and place is not None:
                gpu.free.append(place)

        def collect():
            e, slot, place, job = queue.popleft()
            key = l, e
            try:
                done = job.result()
                results[e] = gpu.submit(done.finish).result() if hasattr(done, "finish") else done
            except BaseException:
                give_back(slot, place)
                raise
            finally:
                if slot is not None:
                    slot.finish()
                    cache.busy.discard(key)
            if slot is not None and place is not None:  # ya vive en la GPU: su copia en RAM sobra
                items[key] = place
                cache.free.append(cache.items.pop(key))

        try:
            for e in wanted:
                key = l, e
                token, _ = rows[e]
                place, slot, parts = items.get(key), None, None
                self.gpu_hits += place is not None
                cache.hits += place is not None
                target = place
                if place is None:
                    slot = cache.items.get(key)
                    if slot is not None and slot.loading:
                        lib.kibo_raise(engine, slot.ticket)
                    elif slot is not None and slot.state != Slot.DONE:
                        cache.free.append(cache.items.pop(key))
                        slot = None
                    cache.hits += slot is not None
                    cache.misses += slot is None
                    if slot is None:
                        while len(queue) >= 12 or (slot := cache.place(key)) is None:
                            if queue:
                                collect()
                            else:
                                time.sleep(0.0005)
                        self.fetch(l, e, slot, 0)
                    cache.busy.add(key)
                    parts = [*slot.parts, *(x[e] for x in layer["extras"])]
                    if gpu.free and key not in cache.moving:
                        target = place = gpu.free.pop()
                    else:
                        target = gpu.staging
                queue.append((e, slot, place, gpu.submit(self.timed_gpu, work, target, slot, parts, self.portion(x, self.at_least_two(token, ids)))))
            while queue:
                collect()
        except GpuError as exc:
            lost = exc
        except BaseException:
            for _, slot, place, job in queue:
                wait([job])
                give_back(slot, place)
            self.wipe()
            raise
        if lost is None:
            return []
        wait([job for *_, job in queue])
        for e, slot, _, _ in queue:
            if slot is not None:
                slot.finish()
                cache.busy.discard((l, e))
        self.lose_gpu(lost)
        cache.moving.clear()
        return [e for e in wanted if e not in results]

    def portion(self, x, rows):
        """Lo que recibe la tarjeta para calcular un experto con las filas ``rows`` de ``x``."""
        return x[rows]

    @staticmethod
    def at_least_two(token, ids):
        """Al leer, un experto con un solo token lo calcula dos veces: así suma en el mismo orden que con varios.

        El resultado de una entrada deja de depender de cómo se parta.
        """
        return token if len(token) > 1 or len(ids) == 1 else np.repeat(token, 2)

    def timed_gpu(self, function, *args):
        t = time.perf_counter()
        out = function(*args)
        self.gpu_seconds += time.perf_counter() - t
        return out

    def gather(self, l, x, ids, wanted, rows, results, between=None):
        """Calcula en la CPU los expertos ``wanted``, desde la caché o desde el disco. ``between``: algo que hacer mientras tanto."""
        cache, layer, (lib, engine) = self.cache, self.layers[l], self.engine
        jobs, done = {}, np.empty(self.experts, np.int64)
        # Al leer, todos los expertos con la misma cuenta: así el resultado no depende de cómo se parta la entrada.
        kind = self.job_format(l, len(ids) == 1)

        x = np.ascontiguousarray(x, np.float32)

        def start(e, slot):
            if e not in rows:
                rows[e] = np.nonzero(ids == e)
            pick = np.ascontiguousarray(self.at_least_two(rows[e][0], ids), np.int64)
            out = np.empty((len(pick), self.h), np.float32)
            parts = [a.ctypes.data for a in slot.parts]
            parts += [None] * (4 - len(parts))
            extras = [x[e].ctypes.data for x in layer["extras"]] or [None, None]
            job = Job(slot.ticket, *parts, *extras, x.ctypes.data, out.ctypes.data, len(pick), self.i, self.h, e, kind, None if len(ids) == 1 else pick.ctypes.data)
            jobs[e] = slot, pick, out
            lib.kibo_start(engine, ctypes.byref(job))

        def collect():
            """Espera a que termine alguno. Devuelve si alguna lectura falló."""
            failed = False
            for e in done[: lib.kibo_collect(engine, done.ctypes.data, len(done))].tolist():
                failed |= e < 0
                e = e if e >= 0 else ~e
                slot, _, results[e] = jobs.pop(e)
                slot.finish()
                cache.busy.discard((l, e))
            return failed

        def step():
            if collect():
                raise IOError("No se pudo leer un experto del disco")

        try:
            present, late = [], []
            for e in wanted:
                slot = cache.items.get((l, e))
                if slot is None:
                    continue
                if slot.loading:  # pronóstico acertado que sigue en camino
                    lib.kibo_raise(engine, slot.ticket)
                    late.append(e)
                elif slot.state == Slot.DONE:
                    present.append(e)
                else:  # un pronóstico cuya lectura falló: se vuelve a pedir
                    cache.free.append(cache.items.pop((l, e)))
            cache.busy.update((l, e) for e in present + late)
            cache.hits += len(present) + len(late)
            absent = [e for e in wanted if (l, e) not in cache.items]
            cache.misses += len(absent)
            pending = []
            for e in absent[: len(absent) if between else self.threads]:  # el disco empieza antes que el cálculo
                slot = cache.place((l, e))
                if slot is None:
                    break
                cache.busy.add((l, e))
                self.fetch(l, e, slot, 0)
                pending.append(e)
            for e in present + late + pending:
                start(e, cache.items[l, e])
            if between:
                between()
            if self.look is not None and len(ids) == 1:
                self.look_ahead(l)
            if self.forecast is not None and len(ids) == 1:
                following = (l + 1) % self.n
                if following or self.pos:
                    self.anticipate(following, ids[0])
            for e in absent[len(pending) :]:
                while len(jobs) >= 2 * max(self.threads, 4):  # limita la RAM de las entradas largas
                    step()
                while (slot := cache.place((l, e))) is None:
                    if not jobs:  # solo quedan pronósticos o copias en curso
                        time.sleep(0.0005)
                        continue
                    step()
                cache.busy.add((l, e))
                self.fetch(l, e, slot, 0)
                start(e, slot)
            while jobs:
                step()
        except BaseException:
            while jobs:
                collect()
            self.wipe()
            raise

    def wipe(self):
        """Vacía la caché de RAM tras un fallo: una lectura fallida no debe quedar como válida."""
        cache = self.cache
        for slot in (*cache.items.values(), *cache.leaving):
            slot.cancel()
            slot.finish()
        cache.items.clear()
        cache.free.clear()
        cache.leaving.clear()
        cache.busy.clear()
        self.kept.clear()
        wait(list(cache.moving.values()))
        for job in cache.moving.values():
            if job.exception() is None and self.gpu is not None:
                self.gpu.free.append(job.result()[0])
        cache.moving.clear()
        cache.made = 0

    # ----- El bucle nativo: mientras escribe, las ranuras son suyas -----

    native = os.environ.get("KIBO_BUCLE") != "0"  # para comparar con el camino de Python
    loop = None  # None: sin probar todavía. False: este modelo no lo usa

    @property
    def cache(self):
        if self.loop and self.loop.held:
            self.loop.release()
        return self._cache

    @cache.setter
    def cache(self, value):
        self._cache = value

    def native_loop(self):
        """El bucle nativo, con las ranuras ya suyas, o None."""
        if not self.native:
            return None
        if self.loop is None:
            try:
                self.loop = Loop(self, FADE if self.habit else 0.87)
            except ValueError:
                self.loop = False
        if not self.loop or not self.loop.same():
            return None
        if not self.loop.held:
            self.loop.take()
        self.loop.grow()
        return self.loop

    route_plan = None  # lo que el bucle nativo necesita de cada capa
    whole = True  # toda la palabra en una llamada al bucle nativo

    def plain_starts(self, more):
        """Para el bucle nativo, si cada capa empieza con ``kibo_layer_begin``. ``more``: como en ``bucle_pedir``."""
        if self.route_plan is None:
            rows = (Start * self.n)()
            for row, step in zip(rows, self.steps, strict=True):
                row.kind, row.step = 1, ctypes.addressof(step)
            self.route_plan = None, rows, Word(more=more)
        rows, word = self.route_plan[1:3]
        card = self.card
        word.board = word.broken = word.vigil = None
        if card:
            word.board, word.vigil = ctypes.addressof(card.board), card.vigil.handle if card.vigil else None
            word.broken = word.board + type(card.board).broken.offset
        for l, step in enumerate(self.steps):
            step.next = self.layers[l + 1]["router"].ctypes.data if l + 1 < self.n else None
        return rows, word

    def whole_word(self, starts, word):
        """Todas las capas de una palabra en el bucle nativo. Devuelve la capa que hay que terminar aquí, o ninguna si acabó."""
        loop = self.native_loop()
        if not loop:
            return 0, 0  # la primera capa, desde el principio
        word.attention = word.experts = 0
        l = loop.lib.bucle_palabra(loop.handle, starts, 0, ctypes.byref(word))
        self.times["attention"] += word.attention / 1e9
        self.times["experts"] += word.experts / 1e9
        return l, word.stage

    def growth(self, spare):
        """Ranuras que se añaden de una vez: más deprisa cuanta más RAM sobra."""
        return max(8, min(128, int(spare - 640 * MIB) // (8 * self.expert_bytes)))

    def relieve(self):
        """Suelta caché si las demás aplicaciones necesitan la RAM y la amplía si sobra."""
        now = time.monotonic()
        if now - self.checked < 0.25:
            return
        self.checked = now
        if now - self.saved > 60:  # la aplicación puede cerrar este proceso sin avisar
            self.saved = now
            twin.remember(self)
        import psutil

        spare = psutil.virtual_memory().available - self.reserve
        if self.loop and self.loop.held and spare >= 0:
            counts = self.loop.counts
            if spare > 640 * MIB and counts.made >= counts.limit < self.most:
                counts.limit = min(self.most, counts.limit + self.growth(spare))
        elif spare < 0:
            self.cache.shrink(self.cache.made - math.ceil(-spare / self.expert_bytes))
        elif spare > 640 * MIB and self.cache.made >= self.cache.limit < self.most:
            self.cache.limit = min(self.most, self.cache.limit + self.growth(spare))

    def forward(self, tokens):
        """Procesa ``tokens`` y devuelve los logits del último."""
        return self.scores(self.run(tokens))

    def scores(self, x):
        """Las puntuaciones de todas las palabras para un estado."""
        t = time.perf_counter()
        if self.head is None:  # solo quien pide todas las puntuaciones necesita la matriz completa
            self.head = self.view(self.head_key)
        out = self.linear(x, self.head)[0]
        self.times["head"] += time.perf_counter() - t
        return out

    def best(self, tokens):
        """Procesa ``tokens`` y devuelve la palabra más probable, la misma que ``forward(...).argmax()``."""
        if self.output is None:
            return int(self.forward(tokens).argmax())
        return self.words_after(self.run(tokens))[0]

    def run(self, tokens):
        """Pasa ``tokens`` por todas las capas y devuelve el último estado normalizado."""
        n = len(tokens)
        self.gpu_left = 8 if n == 1 else 10**9  # copias a la GPU por token
        if not n or self.pos + n > self.context:
            raise ValueError("La entrada supera el contexto")
        x = self.through(self.embedding(tokens))
        self.pos += n
        return self.rms(x[-1:], self.norm)

    def through(self, x):
        """Todas las capas para las palabras de ``x``. Con ``lanes``, son de varias conversaciones."""
        n = len(x)
        for l, w in enumerate(self.layers):
            if self.gpu is not None:
                self.gpu.touch()
            a = time.perf_counter()
            self.foresee(l, x)
            x += self.heed(l, self.rms(x, w["norm1"]))
            b = time.perf_counter()
            self.hidden = x[-1:]
            x += self.mixture(l, self.rms(x, w["norm2"]))
            self.times["attention"] += b - a
            self.times["experts"] += time.perf_counter() - b
            self.relieve()
            if self.progress and n > 1:
                self.progress(l + 1, self.n)
        return x

    # ----- Varias conversaciones a la vez: cada una con su memoria y los expertos para todas -----

    lanes = ()  # [(conversación, primera fila, última + 1)] de la pasada en curso
    OWNED = "pos", "memory"  # lo que tiene cada conversación

    def lane(self, before=None):
        """La memoria de una conversación aparte. ``before``: empieza como esa otra, sin volver a leerla."""
        own = SimpleNamespace(pos=0, memory=self.family.memory())
        if before:
            own.pos, own.memory = before.pos, [copy(m) for m in before.memory]
            for m in own.memory:
                if m is not None:
                    m.keys, m.values = m.keys.copy(), m.values.copy()
        for m in own.memory:
            if m is not None:
                m.FINE = 32  # hay varias esperando: que no guarden sitio de sobra
        return own

    def make_room(self, size):
        """Suelta expertos de la RAM antes de ocupar ``size`` bytes con conversaciones."""
        import psutil

        spare = psutil.virtual_memory().available - self.reserve
        if spare < size:
            self.cache.shrink(self.cache.made - math.ceil((size - spare) / self.expert_bytes))

    def step_alone(self, own, token):
        """Una palabra de esa conversación por la vía rápida de escribir. Devuelve el último estado."""
        with self.inside(own):
            return self.run([token])

    def turn_to(self, own):
        """A partir de aquí se escribe en esa conversación, y no en otra."""

    def swap(self, own):
        """Cambia la conversación en curso por ``own``. Otra llamada igual las devuelve a su sitio."""
        for name in self.OWNED:
            mine = getattr(self, name)
            setattr(self, name, getattr(own, name))
            setattr(own, name, mine)

    @contextmanager
    def inside(self, own):
        self.swap(own)
        try:
            yield
        finally:
            self.swap(own)

    def heed(self, l, x):
        """La atención. Cada conversación solo se ve a sí misma."""
        if not self.lanes:
            return self.attention(l, x)
        out = []
        for own, a, b in self.lanes:
            with self.inside(own):
                out.append(self.attention(l, x[a:b]))
        return np.concatenate(out)

    def settle_in(self, tokens):
        """Lo que la conversación en curso necesita saber de ``tokens`` antes de leerlos."""

    def let_go(self, lanes):
        """Devuelve lo que ocupaban esas conversaciones fuera de la RAM."""

    def before_together(self, n):
        self.gpu_left = 8 if n <= len(self.lanes) else 10**9

    def together(self, parts):
        """Avanza varias conversaciones en una pasada: cada experto se trae una vez para todas.

        ``parts``: [(memoria de ``lane``, tokens), …]. Devuelve el último estado de cada una, normalizado.
        """
        xs, lanes, at = [], [], 0
        for own, tokens in parts:
            if not tokens or own.pos + len(tokens) > self.context:
                raise ValueError("La entrada supera el contexto")
            with self.inside(own):
                xs.append(self.embedding(tokens))
                self.settle_in(tokens)
            lanes.append((own, at, at + len(tokens)))
            at += len(tokens)
        self.lanes = lanes
        try:
            self.before_together(at)
            x = self.through(np.concatenate(xs))
        finally:
            self.lanes = ()
        for own, a, b in lanes:
            own.pos += b - a
        return self.rms(x[[b - 1 for _, _, b in lanes]], self.norm)

    def words_after(self, states):
        """La palabra más probable tras cada estado."""
        if self.output is None:
            return [int(self.scores(x[None]).argmax()) for x in states]
        t = time.perf_counter()
        out = [self.output.best(np.ascontiguousarray(x, np.float32)) for x in states]
        self.times["head"] += time.perf_counter() - t
        return out

    def stretch(self):
        """Tokens de una entrada que se leen de una vez. Con todos juntos, cada experto se lee del disco una sola vez."""
        import psutil

        spare = psutil.virtual_memory().available - self.reserve
        return min(max(4096, spare // (4 * self.h * (6 + self.top)) // 1024 * 1024), self.longest or 32768)

    def note(self, l, memory, start, n):
        """La capa ``l`` ya tiene las claves y los valores de ``n`` tokens desde ``start``."""
        if self.memo is not None and not self.lanes:
            t = time.perf_counter()
            self.memo.note(l, memory, start, n)
            self.detail["guardar"] += time.perf_counter() - t

    def cuts(self, tokens, starts):
        """Dónde empieza cada tanda de una lectura larga."""
        return list(starts)

    def prefill(self, tokens, step, chunk=None):
        """Lee ``tokens`` y devuelve ``step`` de lo último. Lo que ya se leyó otra vez sale del SSD."""
        tokens = list(tokens)
        if len(tokens) > self.context - self.pos:
            raise ValueError("La entrada supera el contexto")
        self.recalled, saving = 0, False
        if self.memo is not None and self.pos == 0 and len(tokens) > STEP:
            self.pos = self.recalled = self.memo.recall(tokens, self.memory)
            tokens, whole = tokens[self.pos :], tokens
            self.memo.begin(whole, self.pos)
            saving = True
        chunk = chunk or self.stretch()
        cuts = self.cuts(tokens, range(0, max(0, len(tokens) - 2) // chunk * chunk + 1, chunk))
        try:
            for a, b in zip(cuts, cuts[1:], strict=False):
                self.run(tokens[a:b])
            out = step(tokens[cuts[-1] :])
        except BaseException:
            if saving:
                self.memo.drop()
            raise
        if saving:
            self.memo.finish()
        self.pool.clear()
        return out

    def generate(self, tokens, count, eos=(), *, chunk=None, temperature=0.0, seed=0):
        if count < 1 or len(tokens) + count - 1 > self.context - self.pos:
            raise ValueError("Entrada y salida superan el contexto")
        rng = np.random.default_rng(seed)
        step = self.forward if temperature > 0 else self.best
        logits = self.prefill(tokens, step, chunk)
        for i in range(count):
            if temperature > 0:
                p = np.exp((logits - logits.max()).astype(np.float64) / temperature)
                token = int(rng.choice(len(p), p=p / p.sum()))
            else:
                token = logits
            yield token
            if token in eos or i == count - 1:
                return
            logits = step([token])

    def forget(self):
        self.pos = 0
        if self.kept:  # una lectura que se interrumpió
            self.cache.busy -= self.kept
            self.kept.clear()
        if self.look is not None:
            self.look.asked.clear()
        self.memory = self.family.memory()

    def memory_bytes(self, tokens):
        """RAM de claves y valores para una conversación de ``tokens``."""
        return sum(min(tokens, w + 2 * Memory.FINE) * 8 * k * d if w else tokens * 8 * k * d for k, d, w in self.family.rooms())

    def reset(self):
        self.forget()
        self.before = None

    def rewind(self, n):
        """Se queda solo con los ``n`` primeros tokens de la conversación. False si ya no los tiene."""
        if not 0 < n <= self.pos or self.kept or not all(isinstance(m, Memory) and m.base <= max(0, n - (m.window or n) + 1) for m in self.memory):
            return False
        memory = self.memory
        self.reset()
        self.memory, self.pos = memory, n
        return True


def open_model(root, **options):
    """El motor que corresponde a la familia del modelo."""
    kind = family(read_config(root)).kind
    if kind == 4:
        from .ternary import Ternary

        return Ternary(root, **options)
    if read_config(root).get("model_type") == "unlimited_ocr":
        from .ocr import Ocr

        return Ocr(root, **options)
    if kind == 5:
        if hasattr(family(read_config(root)), "linear"):
            from .hybrid import Hybrid

            return Hybrid(root, **options)
        from .quant import Quant

        return Quant(root, **options)
    if kind == 2:
        from .gemma import Gemma

        return Gemma(root, **options)
    return Swarm(root, **options)


def chat(root, prompt, effort, before=()):
    """Lo que lee el modelo para responder a ``prompt``. ``before``: mensajes anteriores."""
    return render(root, [*before, {"role": "user", "content": prompt}], effort)


def template(root):
    """La plantilla de conversación del modelo, como texto, y sus demás ajustes."""
    from .papers import papers

    root = papers(root)
    path, extra = root / "tokenizer_config.json", {}
    if path.exists():
        extra = json.loads(path.read_text(encoding="utf-8"))
    path = Path(root) / "chat_template.jinja"
    source = path.read_text(encoding="utf-8") if path.exists() else extra.get("chat_template")
    if isinstance(source, list):  # varias plantillas con nombre
        source = next((x["template"] for x in source if x["name"] == "default"), None)
    if not source:
        raise FileNotFoundError(f"{Path(root).name} no trae plantilla de conversación")
    return source, extra


def render(root, messages, effort, tools=None):
    """Plantilla de conversación del propio modelo, sin transformers. ``tools``: descripciones de herramientas."""
    from datetime import date, datetime, time as clock

    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def fail(message):
        raise ValueError(message)

    class Generation(Extension):
        """{% generation %} solo marca qué parte escribió el modelo: el texto no cambia."""

        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("same"), [], [], body).set_lineno(line)

        def same(self, caller):
            return caller()

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False, indent=k.get("indent"))
    # KIBO_DATE fija la fecha que algunas plantillas escriben: sin ella, la entrada cambia cada día.
    fixed = os.environ.get("KIBO_DATE")
    now = datetime.combine(date.fromisoformat(fixed), clock()) if fixed else datetime.now()
    env.globals.update(raise_exception=fail, strftime_now=now.strftime)
    source, extra = template(root)
    names = {}
    for key in ("bos_token", "eos_token"):
        value = extra.get(key) or ""
        names[key] = value["content"] if isinstance(value, dict) else value
    if effort == "high" and "'xhigh'" in source.replace('"', "'"):  # así llaman algunos modelos a su máximo
        effort = "xhigh"
    return env.from_string(source).render(
        messages=messages,
        add_generation_prompt=True,
        reasoning_effort=effort,
        enable_thinking=effort != "low",
        **names,
        **({"tools": tools} if tools else {}),
    )


def next_turn(root, text, effort):
    """Lo que la plantilla escribe entre una respuesta terminada y la siguiente."""
    mark = "KIBO-RESPUESTA-ANTERIOR"
    before = [{"role": "user", "content": "x"}, {"role": "assistant", "content": mark}]
    whole = chat(root, text, effort, before)
    if whole.count(mark) != 1:
        raise ValueError("La plantilla del modelo no permite encadenar mensajes")
    return whole.split(mark)[1]


def weight_sizes(root):
    """Bytes totales y bytes que se quedan siempre en RAM. La salida se guarda resumida, a la mitad."""
    cfg = read_config(root)
    card, files = family(cfg), Checkpoint(root)
    size = {k: files.size(k) for k in files.info}
    packed = bool(files.facts)
    files.close()
    if packed:
        return sum(size.values()), sum(n for k, n in size.items() if not card.streamed(k))
    table = "" if cfg.get("tie_word_embeddings") else "embed_tokens"
    head = "lm_head.weight" if "lm_head.weight" in size else "model.embed_tokens.weight"
    return sum(size.values()), sum(n // 2 if k == head else n for k, n in size.items() if not card.streamed(k) and not (table and table in k))


def other_running():
    """Otro KiboEngine con un modelo cargado: dos a la vez no caben en la RAM."""
    import psutil

    mine = {os.getpid(), *(q.pid for q in psutil.Process().parents())}
    names = ("kiboengine.swarm", "kiboengine.universal", "kiboengine run", "measure_context.py", "benchmark_vs_llama.py", "llama-server")
    for q in psutil.process_iter(["pid", "name", "cmdline"]):
        line = " ".join(q.info["cmdline"] or [q.info["name"] or ""])
        program = (q.info["name"] or "").lower()
        if q.info["pid"] not in mine and program.startswith(("python", "llama")) and any(n in line for n in names):
            return "el chat" if "swarm_chat" in line else "otra prueba"
    return None


def automatic_threads(gpu_mib=None, root=None):
    """Mitad de los núcleos si una tarjeta NVIDIA ayuda y todos si no. La prioridad baja deja paso a lo demás."""
    import psutil

    if root is not None and family(read_config(root)).kind in (2, 4, 5):
        gpu_mib = 0  # la tarjeta lleva la parte fija, o sus propias capas, y el resto sigue necesitando todos los núcleos

    cores = psutil.cpu_count(logical=False) or 4
    return max(2, cores // 2 if gpu_mib != 0 and present() else cores)


class Pace:
    """Cuánto del equipo usa un modelo de expertos. Solo cambia la velocidad: el cálculo es el mismo."""

    def __init__(self, cores, share, most, reserve, video, gentle, awake):
        self.cores = cores  # fracción de los núcleos. None: según la tarjeta
        self.share, self.most = share, most  # parte de la RAM libre para empezar y máximo al que puede crecer, en MiB
        self.reserve, self.video = reserve, video  # RAM y memoria de vídeo que se dejan libres, en MiB
        self.awake = awake  # no deja dormir a la tarjeta mientras genera, salvo con batería
        self.gentle = gentle  # cede el procesador a las demás aplicaciones


PACES = dict(
    tranquilo=Pace(0.5, 0.35, 3072, 3072, 768, True, False),
    normal=Pace(None, 0.5, 6144, 1536, 512, True, True),
    ultra=Pace(1.0, 0.8, 1 << 20, 768, 256, False, True),
)


def settings(root, pace="normal", gpu_mib=None, gentle=True):
    """Opciones de ``open_model`` para un ritmo. Con ``gentle`` ajusta también la prioridad de este proceso."""
    import psutil

    p, cores = PACES[pace], psutil.cpu_count(logical=False) or 4
    if gpu_mib is None and tuning.manual().get("tarjeta") is False:
        gpu_mib = 0
    most = int(1024 * tuning.most_ram(pace, psutil.virtual_memory().total / 2**30))
    if p.gentle and gentle:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    spare = psutil.virtual_memory().available / MIB - weight_sizes(root)[1] / MIB
    cache = int(max(256, min(most, spare * p.share, max(spare - p.reserve, 256))))
    threads = max(2, int(cores * p.cores)) if p.cores else automatic_threads(gpu_mib, root)
    battery = getattr(psutil, "sensors_battery", lambda: None)()
    awake = p.awake and not (battery and not battery.power_plugged)
    # Con Gemma 4 la tarjeta ya trabaja casi sin pausas: medido, el relleno no gana y gasta más.
    awake = awake and family(read_config(root)).kind != 2
    return tuning.apply(dict(awake=awake, threads=threads, cache_mib=cache, grow_mib=most, reserve_mib=p.reserve, video_mib=p.video, gpu_mib=gpu_mib))


def automatic_cache(shared):
    """Mitad de la RAM que quedaría libre con los pesos compartidos cargados, entre 256 MiB y 6 GiB."""
    import psutil

    spare = psutil.virtual_memory().available - shared
    return int(min(6144, max(256, spare / 2 / MIB)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine.swarm", description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--new-tokens", type=int, default=256)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low", help="Razonamiento previo")
    p.add_argument("--threads", type=int, help="Por defecto, la mitad de los núcleos, o todos sin tarjeta NVIDIA")
    p.add_argument("--cache-mib", type=int, help="Caché de expertos. Por defecto, según la RAM libre")
    p.add_argument("--readers", type=int, help="Lecturas simultáneas. Por defecto, las que miden mejor en este disco")
    p.add_argument("--ahead", type=int, help="Expertos que se adelantan por capa. Por defecto, según la caché")
    p.add_argument("--look", type=int, default=1, choices=range(4), help="Capas siguientes que se consultan para adelantar lecturas")
    p.add_argument("--gpu-mib", type=int, help="Memoria de vídeo para expertos. 0 la desactiva. Por defecto, la libre")
    p.add_argument("--hold", action="store_true", help="Dejar la atención en la tarjeta. Para comparar")
    p.add_argument("--sleepy", action="store_true", help="Dejar que la tarjeta se duerma. Para comparar")
    p.add_argument("--memo", type=Path, help="Carpeta donde guardar lo leído para no volver a calcularlo")
    p.add_argument("--no-second", action="store_true", help="No usar la copia de otro disco. Para comparar")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--pace", choices=list(PACES), help="Cuánto del equipo usar: tranquilo, normal o ultra")
    p.add_argument("--full-speed", action="store_true", help="Mantener la prioridad normal del proceso")
    p.add_argument("--metrics", type=Path)
    a = p.parse_args(argv)
    if a.metrics and a.metrics.exists():
        p.error("El archivo de métricas ya existe")
    import psutil
    from tokenizers import Tokenizer

    from .papers import papers
    from .tokens import stop_ids

    proc = psutil.Process()
    chosen = settings(a.model, a.pace, a.gpu_mib) if a.pace else {}
    if not a.full_speed and not a.pace:
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    threads = a.threads or chosen.get("threads") or automatic_threads(a.gpu_mib, a.model)
    tok = Tokenizer.from_file(str(papers(a.model) / "tokenizer.json"))
    ids = tok.encode(chat(a.model, a.prompt, a.effort), add_special_tokens=False).ids
    total, shared = weight_sizes(a.model)
    grow = chosen.get("grow_mib", 6144) if a.cache_mib is None else 0
    cache = a.cache_mib if a.cache_mib is not None else chosen.get("cache_mib") or automatic_cache(shared)
    room = {k: chosen[k] for k in ("reserve_mib", "video_mib", "awake", "stretch", "bulk") if k in chosen}
    a.readers = a.readers or chosen.get("readers") or 4
    if a.sleepy:
        room["awake"] = False
    if a.hold:
        room["hold"] = True
    print(
        f"Pesos: {total / 1e9:.1f} GB. Compartidos: {shared / 1e9:.1f} GB. "
        f"{'' if total == shared else f'Caché de expertos: {cache} MiB. '}Hilos: {threads}. Entrada: {len(ids)} tokens",
        flush=True,
    )
    peak = [0]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.1):
            peak[0] = max(peak[0], proc.memory_info().rss)

    threading.Thread(target=monitor, daemon=True).start()
    if a.metrics:  # si se atasca, queda escrito dónde
        import faulthandler

        a.metrics.parent.mkdir(parents=True, exist_ok=True)
        trail = a.metrics.with_suffix(".atasco.txt").open("w", encoding="utf-8")
        faulthandler.dump_traceback_later(300, repeat=True, file=trail)
    context = min(a.context, len(ids) + a.new_tokens)
    with open_model(a.model, context=context, cache_mib=cache, threads=threads, ahead=a.ahead, readers=a.readers, gpu_mib=a.gpu_mib, grow_mib=grow, look=a.look, second=not a.no_second, **room, **(dict(memo=a.memo) if a.memo else {})) as m:
        if m.gpu:
            print(f"GPU: {len(m.gpu.slots)} expertos, {len(m.gpu.slots) * m.gpu.slot_bytes // MIB} MiB", flush=True)
        elif getattr(m, "card", None):
            what = f"{m.n - m.first} de {m.n} capas" if m.family.kind == 4 else f"{m.card.slots} expertos" if m.family.kind == 5 else "la parte fija del modelo"
            print(f"GPU: {what}, {m.card.used // MIB} MiB", flush=True)
        elif m.gpu_error:
            print(f"Sin GPU: {m.gpu_error}", flush=True)
        out, shown, marks = [], "", []
        start = time.perf_counter()
        for token in m.generate(ids, a.new_tokens, stop_ids(a.model), temperature=a.temperature):
            out.append(token)
            marks.append(time.perf_counter() - start)
            if len(out) == 1:
                first = m.read_bytes, m.cache.hits, m.cache.misses, m.gpu_hits
                at = dict(m.times), m.read_seconds, m.compute_seconds, m.gpu_seconds
            text = tok.decode(out, skip_special_tokens=False)
            if not text.endswith("\ufffd"):
                sys.stdout.write(text[len(shown) :])
                sys.stdout.flush()
                shown = text
        stop.set()
        later = max(1, len(out) - 1)
        hits, misses = m.cache.hits - first[1], m.cache.misses - first[2]
        report = dict(
            model=str(a.model),
            prompt=a.prompt,
            prompt_tokens=len(ids),
            tokens=out,
            text=shown,
            first_token_s=round(marks[0], 2),
            total_s=round(marks[-1], 2),
            tokens_per_s=round(later / (marks[-1] - marks[0]), 3) if len(out) > 1 else None,
            gb_per_token=round((m.read_bytes - first[0]) / later / 1e9, 3),
            recalled_tokens=getattr(m, "recalled", 0),
            prefill_s=dict({k: round(v, 2) for k, v in at[0].items()}, gpu=round(at[3], 2), thread_read=round(at[1], 2), thread_compute=round(at[2], 2)),
            card_from_tokens=[getattr(m, "few", None), getattr(m, "few_dense", None)],
            weighed=getattr(m, "weighed", None),
            prefill_gb=round(first[0] / 1e9, 2),
            hit_rate=round(hits / max(1, hits + misses), 3),
            cache_mib=cache,
            cache_final_mib=m.cache.made * m.expert_bytes // MIB,
            cache_limit_mib=m.cache.limit * m.expert_bytes // MIB,
            gpu_mib=len(m.gpu.slots) * m.gpu.slot_bytes // MIB if m.gpu else m.card.used // MIB if getattr(m, "card", None) else 0,
            gpu_attention_s=round(m.card.board.ns / 1e9, 2) if hasattr(getattr(m, "card", None), "board") else 0,
            gpu_error=m.gpu_error,
            gpu_hits=m.gpu_hits - first[3] or getattr(getattr(m, "card", None), "hits", 0),
            gpu_shared_mib=sum(2 * r * c for _, r, c in m.gpu.held) // MIB if m.gpu else 0,
            awake=bool(room.get("awake")),
            attention_ms=getattr(m, "duel", None),
            gpu_layers=m.n - m.first if m.family.kind == 4 else None,
            twin_off=bool(m.lib.kibo_twin_off(m.engine[1])),
            twin_gb=round(m.lib.kibo_twin_bytes(m.engine[1]) / 1e9, 2),
            gpu_steps_ms=m.card.profile() if a.metrics and hasattr(getattr(m, "card", None), "profile") else m.gpu.submit(m.gpu.profile).result() if a.metrics and m.gpu and m.gpu.slots else None,
            gpu_slots=getattr(getattr(m, "card", None), "slots", 0),
            layer_s=m.layer_times() if hasattr(m, "layer_times") else None,
            gpu_copies=m.gpu_copies or getattr(getattr(m, "card", None), "copies", 0),
            gpu_s=round(m.gpu_seconds, 2),
            threads=threads,
            ahead=m.ahead,
            readers=a.readers,
            look=a.look,
            look_chance=(m.look.right / m.look.seen).round(2)[1:].tolist() if m.look else None,
            guesses=m.guessed,
            guesses_right=m.guessed_right,
            rss_peak_mib=peak[0] // MIB,
            stage_s={k: round(v, 2) for k, v in m.times.items()},
            # Solo la escritura, sin contar la lectura de la pregunta.
            decode_s=dict(
                {k: round(v - at[0][k], 2) for k, v in m.times.items()},
                thread_read=round(m.read_seconds - at[1], 2),
                thread_compute=round(m.compute_seconds - at[2], 2),
                gpu=round(m.gpu_seconds - at[3], 2),
            ),
            thread_read_s=round(m.read_seconds, 2),
            thread_compute_s=round(m.compute_seconds, 2),
            marks=[round(x, 3) for x in marks],
        )
    if a.metrics:
        faulthandler.cancel_dump_traceback_later()
        trail.close()
        if not a.metrics.with_suffix(".atasco.txt").stat().st_size:
            a.metrics.with_suffix(".atasco.txt").unlink()
    brief = {k: v for k, v in report.items() if k not in ("tokens", "text", "marks", "prompt")}
    print("\n" + json.dumps(brief, indent=2, ensure_ascii=False))
    if a.metrics:
        a.metrics.parent.mkdir(parents=True, exist_ok=True)
        a.metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
