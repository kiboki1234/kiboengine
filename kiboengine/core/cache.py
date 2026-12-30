"""Qué se queda en memoria y qué se lee por adelantado."""

import math
import sys
import threading

import numpy as np

from .store import Slot


class Held(dict):
    """(capa, experto) -> ranura, con una tabla de presencia para elegir en bloque a quién quitar."""

    def __init__(self, shape):
        super().__init__()
        self.here = np.zeros(shape, bool)

    def __setitem__(self, key, slot):
        super().__setitem__(key, slot)
        self.here[key] = True

    def __delitem__(self, key):
        super().__delitem__(key)
        self.here[key] = False

    def pop(self, key):
        self.here[key] = False
        return super().pop(key)

    def clear(self):
        super().clear()
        self.here[:] = False


class ExpertCache:
    """Expertos completos en ranuras reutilizables. Solo el hilo principal cambia el reparto."""

    def __init__(self, sizes, slots, minimum, score, engine):
        self.engine = engine
        self.sizes, self.limit, self.minimum = sizes, max(slots, minimum), minimum
        self.score = score  # frecuencia reciente por capa y experto
        self.items = Held(score.shape)
        n = len(score)
        # Vueltas que faltan para volver a usar cada capa, vistas desde cada una: lo más lejano vale algo menos.
        self.near = 1 / (1 + (np.arange(n)[None] - np.arange(n)[:, None] - 1) % n / n)[:, :, None]
        self.free = []
        self.leaving = []  # pronósticos anulados a medias, hasta que acabe su lectura
        self.busy = set()
        self.moving = {}  # copias a la GPU en curso: no se puede reutilizar su ranura
        self.made = self.hits = self.misses = 0

    def victim(self, layer=0):
        worth = np.where(self.items.here, self.score * self.near[layer], np.inf).ravel()
        if self.busy:  # al leer un texto son cientos: se apartan de una vez
            n = self.score.shape[1]
            worth[[l * n + e for l, e in self.busy]] = np.inf
        while True:
            i = int(worth.argmin())
            if worth[i] == np.inf:
                return None
            key = divmod(i, self.score.shape[1])
            job = self.moving.get(key)
            if key not in self.busy and (job is None or job.done()) and not self.items[key].loading:
                return key
            worth[i] = np.inf

    def place(self, key, guess=False):
        """Ranura para un experto que falta, o None si no conviene o todas están en uso."""
        self.settle()
        if self.free:
            slot = self.free.pop()
        elif self.made < self.limit:
            slot = Slot(self.sizes, self.engine)
            self.made += 1
        else:
            victim = self.victim(key[0])
            if victim is None:
                return None
            slot = self.items.pop(victim)
        slot.guess = guess
        self.items[key] = slot
        return slot

    def drop(self, key):
        self.leaving.append(self.items.pop(key))

    def settle(self):
        if self.leaving:
            self.free += [s for s in self.leaving if not s.loading]
            self.leaving = [s for s in self.leaving if s.loading]

    def shrink(self, slots):
        self.settle()
        self.limit = max(self.minimum, min(self.limit, slots))
        while self.made > self.limit:
            if self.free:
                self.free.pop()
            else:
                victim = self.victim()
                if victim is None:
                    return
                del self.items[victim]
            self.made -= 1


class Forecast:
    """Expertos probables de una capa según los de la anterior. Aprende durante la generación."""

    def __init__(self, layers, experts, limit, threshold):
        self.count = np.zeros((layers, experts, experts), np.float32)
        self.freq = np.full((layers, experts), 0.1, np.float32)
        self.limit, self.threshold = limit, threshold

    def learn(self, layer, before, ids):
        """Filas alineadas: expertos de la capa anterior y de esta, por token."""
        self.freq[layer] *= 0.995 ** len(ids)
        np.add.at(self.freq[layer], ids, 1)
        if before is not None:
            np.add.at(self.count[layer], (before[:, :, None], ids[:, None, :]), 1)

    def guess(self, layer, before):
        prior = self.freq[layer] / self.freq[layer].sum()
        rows = self.count[layer][before]
        p = ((rows + 8 * prior) / (rows.sum(1, keepdims=True) + 8)).sum(0)
        best = np.argsort(-p)[: self.limit]
        return [int(e) for e in best if p[e] > self.threshold]


class Lookahead:
    """Pregunta a los selectores de las capas siguientes con el estado actual de la palabra.

    El estado cambia poco de una capa a otra, así que el selector de la capa ``l + d`` ya acierta
    buena parte de su elección. Solo sirve para adelantar lecturas: nunca decide qué se calcula.
    La confianza se aprende sobre la marcha según la ventaja de cada experto sobre el corte.
    """

    BINS = 16

    def __init__(self, reach, top, lib):
        self.lib = lib
        self.reach, self.top, self.width = reach, top, 2 * top  # candidatos que se miran
        likely = np.arange(self.BINS) >= self.BINS // 2
        self.seen = np.full((reach + 1, self.BINS), 8.0)
        self.right = np.where(likely, 6.0, 2.0) * np.ones((reach + 1, 1))
        self.limit = [1.0, 0.5, 0.6, 0.7]  # probabilidad mínima según la distancia
        self.asked = {}

    def guess(self, layer, distance, logits, here=None):
        """``here``: expertos que ya están. Solo se aprende de los que faltan: aciertan bastante menos que el resto."""
        best, bins, want = np.empty((3, self.width + 1), np.int64)
        logits = np.ascontiguousarray(logits, np.float32)
        here = None if here is None else np.ascontiguousarray(here)
        seen, right = self.seen[distance], self.right[distance]
        n = self.lib.kibo_guess(
            logits.ctypes.data, len(logits), self.top, None if here is None else here.ctypes.data, self.BINS, seen.ctypes.data, right.ctypes.data, self.limit[min(distance, 3)],
            best.ctypes.data, bins.ctypes.data, want.ctypes.data,
        )  # fmt: skip
        if n:
            self.asked.setdefault(layer, []).append((distance, best, bins, n))
        want = want.tolist()
        return want[: want.index(-1)]

    def learn(self, layer, chosen):
        chosen = np.ascontiguousarray(chosen, np.int64)
        for distance, best, bins, n in self.asked.pop(layer, ()):
            self.lib.kibo_learn(best.ctypes.data, bins.ctypes.data, n, chosen.ctypes.data, len(chosen), self.seen[distance].ctypes.data, self.right[distance].ctypes.data)


class Memory:
    """Claves y valores de una capa. Crece según hace falta.

    Con ventana deslizante solo conserva los tokens que aún se pueden ver, así que no crece con
    la conversación.
    """

    STEP, FINE = 1024, 256  # de cuánto en cuánto crece: fino mientras es corta o con ventana

    def __init__(self, heads, size, window):
        self.window = window
        self.base = 0  # posición del texto que ocupa el índice 0
        self.keys, self.values = (np.empty((heads, 0, size), np.float32) for _ in range(2))

    def size(self, n):
        step = self.FINE if self.window or n < 4 * self.STEP else self.STEP
        return -(-n // step) * step + (self.FINE if self.window else 0)

    def room(self, pos, n):
        """Hace sitio para ``n`` tokens desde ``pos``. Devuelve el índice del primero."""
        keep = min(pos, self.window - 1) if self.window else pos
        have = self.keys.shape[1]
        if pos - self.base + n > have or self.base > pos - keep:
            size = self.size(keep + n)
            source = pos - keep - self.base
            if source < 0:
                raise ValueError("La ventana deslizante ya no guarda esos tokens")
            for name in ("keys", "values"):
                old = getattr(self, name)
                new = np.empty((old.shape[0], size, old.shape[2]), np.float32)
                new[:, :keep] = old[:, source : source + keep]
                setattr(self, name, new)
            self.base = pos - keep
        return pos - self.base

    def start(self, base, n):
        """Vacía la memoria y deja sitio para ``n`` tokens recuperados desde la posición ``base``."""
        size, (heads, _, d) = self.size(n + 1), self.keys.shape
        self.base = base
        self.keys, self.values = (np.empty((heads, size, d), np.float32) for _ in range(2))

    def trim(self, pos):
        """Tras una entrada larga, devuelve la RAM que la ventana ya no necesita."""
        if self.window and self.keys.shape[1] > self.window + 3 * self.FINE:
            self.room(pos, self.keys.shape[1])
            keep = pos - self.base
            for name in ("keys", "values"):
                setattr(self, name, getattr(self, name)[:, : keep + self.FINE].copy())


class Pool:
    """Matrices FP32 grandes que se reutilizan. Pedir memoria nueva al sistema en cada paso cuesta más que calcular.

    Un bloque está libre cuando nadie más lo nombra: una vista de numpy sujeta el bloque del que sale.
    """

    LEAST = 2**20  # bytes: por debajo no compensa

    def __init__(self, most=2**29):
        self.most, self.blocks, self.held = most, [], 0
        self.lock = threading.Lock()  # también pide el hilo de la tarjeta
        self.alone = self.names([np.empty(1, np.float32)], 0)  # lo que cuenta Python cuando está libre

    @staticmethod
    def names(blocks, i):
        return sys.getrefcount(blocks[i])

    def take(self, shape):
        size = math.prod(shape)
        if 4 * size < self.LEAST:
            return np.empty(shape, np.float32)
        with self.lock:
            return self.find(size).reshape(shape)

    def find(self, size):
        best = None
        for i in range(len(self.blocks)):
            have = self.blocks[i].size
            if size <= have <= 2 * size and (best is None or have < self.blocks[best].size) and self.names(self.blocks, i) == self.alone:
                best = i
        if best is not None:
            return self.blocks[best][:size]
        block = np.empty(size, np.float32)
        if self.held + block.nbytes <= self.most:
            self.blocks.append(block)
            self.held += block.nbytes
        return block[:]

    def clear(self):
        with self.lock:
            self.blocks, self.held = [], 0
