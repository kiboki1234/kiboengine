"""Pesos leídos en un orden que se repite: el lector nativo adelanta los siguientes.

Sirve a los modelos densos, que recorren todos sus pesos en cada paso siempre en el mismo orden.
La primera pasada sigue el orden de las capas y aprende el real. Un mismo peso puede usarse varias
veces por pasada, así que el orden se recuerda por parejas.
"""

import os
from collections import OrderedDict

import numpy as np
import psutil
import torch

from ..store import DTYPES, Store
from .native import MIB, native
from .store import Slot

SMALL = 64 * 1024  # por debajo no compensa una lectura directa


class AheadStore(Store):
    """``Store`` con lecturas directas y adelantadas. Devuelve los mismos valores."""

    def __init__(self, root, *, ahead_mib=768, ram_bytes=None, readers=4):
        super().__init__(root)
        self.lib = native()
        self.engine = self.lib, self.lib.kibo_open(readers, 1)
        self.numbers, self.after = {}, {}
        self.largest = max((t.nbytes for t in self.info.values()), default=0)
        self.before = self.last = None
        self.waiting = OrderedDict()  # tensor -> memoria en camino
        self.ahead, self.ram = ahead_mib * MIB, ram_bytes
        self.process = psutil.Process()
        self.ready = self.missed = self.wasted = 0

    def start(self, key):
        t = self.info[key]
        if t.path not in self.numbers:
            name = str(t.path) if os.name == "nt" else os.fsencode(t.path)
            number = self.lib.kibo_file(self.engine[1], name)
            if number < 0:
                raise OSError(f"No se pudo abrir {t.path}")
            self.numbers[t.path] = number
        slot = Slot([t.nbytes], self.engine)
        slot.load(self.numbers, [(t.path, t.offset)], 0)
        return slot

    def rows(self, key, start=0, end=None):
        t = self.info[key]
        if start or end not in (None, t.shape[0]) or t.nbytes < SMALL:
            return super().rows(key, start, end)
        self.requests += 1
        if self.last is not None:
            self.after[self.last] = self.after[self.before, self.last] = key
        self.before, self.last = self.last, key
        slot = self.waiting.pop(key, None)
        self.ready += slot is not None
        self.missed += slot is None
        slot = slot or self.start(key)
        self.look(key)
        if slot.finish() != Slot.DONE:
            raise OSError(f"No se pudo leer {key}")
        self.read_bytes += t.nbytes
        kind, _ = DTYPES[t.dtype]
        part = slot.parts[0]  # mantiene viva la memoria de la ranura
        if part.ctypes.data % 4:
            part = np.array(part)
        return torch.frombuffer(part, dtype=kind).view(t.shape)

    def expect(self, names):
        """Orden probable antes de la primera pasada. Si falla, solo se pierde esa lectura."""
        names = [k for k in names if k in self.info and self.info[k].nbytes >= SMALL]
        self.after.update(zip(names, names[1:]))

    def look(self, key):
        """Pide los siguientes, sin pasar del límite de RAM. Si falta sitio, suelta lo que no se espera."""
        wanted, before = [], self.before
        room = self.ahead
        if self.ram:
            held = sum(self.info[k].nbytes for k in self.waiting)
            # Queda sitio para el tensor en uso y el siguiente, como si no hubiera adelanto.
            room = min(room, self.ram - self.process.memory_info().rss + held - 2 * self.largest)
        size = 0
        while True:
            before, key = key, self.after.get((before, key)) or self.after.get(key)
            if key is None or key in wanted or key == self.last:
                break
            size += self.info[key].nbytes
            if size > room:
                size -= self.info[key].nbytes
                break
            wanted.append(key)
        stale = [k for k in self.waiting if k not in wanted]
        size += sum(self.info[k].nbytes for k in stale)
        for k in stale:
            if size <= room:
                break
            size -= self.info[k].nbytes
            slot = self.waiting.pop(k)
            slot.cancel()
            slot.finish()
            self.wasted += 1
        for k in wanted:
            if k not in self.waiting:
                self.waiting[k] = self.start(k)

    def stats(self):
        return dict(ahead_ready=self.ready, ahead_missed=self.missed, ahead_wasted=self.wasted)

    def close(self):
        if self.engine[1]:
            for slot in self.waiting.values():
                slot.cancel()
                slot.finish()
            self.waiting.clear()
            self.lib.kibo_close(self.engine[1])
            self.engine = self.lib, None
        super().close()
