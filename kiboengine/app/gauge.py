"""Uso del equipo en este momento: procesador, RAM, tarjeta y discos.

Solo mide cuando la ventana lo pide, así que con la ventana cerrada u oculta no cuesta nada. La tarjeta se
consulta por la biblioteca del controlador, sin abrir un programa cada vez.
"""

import ctypes
import os
import threading
import time
from pathlib import Path

import psutil

from ..core.disks import facts

GIB = 2**30


class Nvidia:
    """Memoria y uso de la primera tarjeta."""

    def __init__(self):
        folder = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"
        self.lib = ctypes.WinDLL(str(folder / "nvml.dll")) if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
        self.card = ctypes.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.card)):
            raise OSError("El controlador de NVIDIA no responde")

    def read(self):
        memory, load = (ctypes.c_ulonglong * 3)(), (ctypes.c_uint * 2)()  # total, libre y usada; cálculo y memoria
        if self.lib.nvmlDeviceGetMemoryInfo(self.card, memory) or self.lib.nvmlDeviceGetUtilizationRates(self.card, load):
            return None
        return dict(used=round(memory[2] / GIB, 1), total=round(memory[0] / GIB, 1), load=load[0])


def drives(folder):
    """{nombre del contador: letras} de los discos internos."""
    if os.name != "nt":
        found = facts(folder)
        return {found[0]: ""} if found else {}
    out = {}
    for part in psutil.disk_partitions():
        letter = part.device[:2]
        found = facts(letter + "\\") if "fixed" in part.opts else None
        if found and not found[2]:
            out.setdefault(f"PhysicalDrive{found[0]}", []).append(letter)
    return {k: " ".join(sorted(v)) for k, v in sorted(out.items(), key=lambda x: min(x[1]))}


class Gauge:
    def __init__(self, folder, every=0.7):
        self.folder, self.every, self.lock = folder, every, threading.Lock()
        self.last = self.nvidia = self.names = None
        self.when, self.before = 0.0, {}

    def counters(self):
        try:
            return psutil.disk_io_counters(perdisk=True) or {}
        except (OSError, RuntimeError):  # Windows con los contadores desactivados
            return {}

    def read(self):
        with self.lock:  # dos ventanas abiertas comparten la medida
            now = time.perf_counter()
            if self.names is None:
                self.names = drives(self.folder)
                psutil.cpu_percent()
                self.before, self.when = self.counters(), now
                time.sleep(0.15)
                now = time.perf_counter()
                try:
                    self.nvidia = Nvidia()
                except (OSError, AttributeError):
                    self.nvidia = None
            elif now - self.when < self.every:
                return self.last
            spent, after, ram = now - self.when, self.counters(), psutil.virtual_memory()
            disks = []
            for key, name in self.names.items():
                if key in after and key in self.before:
                    a, b = after[key], self.before[key]
                    disks.append(dict(name=name, read=max(0, round((a.read_bytes - b.read_bytes) / spent)), write=max(0, round((a.write_bytes - b.write_bytes) / spent))))
            self.before, self.when = after, now
            self.last = dict(
                cpu=round(psutil.cpu_percent()),
                ram=dict(used=round((ram.total - ram.available) / GIB, 1), total=round(ram.total / GIB, 1)),
                gpu=self.nvidia and self.nvidia.read(),
                disks=disks,
            )
            return self.last
