"""Qué equipo es este y qué puede hacer. Mide el disco de verdad y no supone una GPU concreta."""

import json
import os
import platform
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from .. import tuning
from ..core.disks import forget
from ..core.native import native, supported

GB = 1e9
WINDOWS_GB = 3.5  # RAM que se dejan el sistema y lo que el usuario tenga abierto
PROGRAM_GB = 1.3  # Python, caché mínima y conversación
TYPICAL_DISK = 2.0  # GB/s de un NVMe corriente, hasta que se mida el propio


def processor():
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def nvidia_card():
    """Si el sistema ve una tarjeta gráfica NVIDIA conectada, aunque no tenga su controlador."""
    if os.name != "nt":
        from .linux import nvidia_card

        return nvidia_card()
    import ctypes
    import winreg

    try:
        config, flags, size = ctypes.WinDLL("cfgmgr32"), 0x1 | 0x100, ctypes.c_ulong()  # del bus PCI y presentes
        if config.CM_Get_Device_ID_List_SizeW(ctypes.byref(size), "PCI", flags) or not size.value:
            return False
        text = ctypes.create_unicode_buffer(size.value)
        if config.CM_Get_Device_ID_ListW("PCI", text, size, flags):
            return False
        for name in text[:].split("\0"):
            if "VEN_10DE" not in name.upper():
                continue
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\{name}") as key:
                kinds = winreg.QueryValueEx(key, "CompatibleIDs")[0]
            if any("CC_03" in k.upper() for k in kinds):  # clase PCI 03: pantalla. NVIDIA también fabrica audio y red
                return True
    except (OSError, AttributeError, TypeError):
        pass
    return False


def disk_speed(models, limit=1.5e9):
    """GB/s leyendo pesos reales como los lee el motor, sin la caché del sistema. None si no hay modelos."""
    from ..core.store import Slot

    found = [(p.stat().st_size, p) for p in Path(models).rglob("*.safetensors") if p.is_file()]
    if not found or max(found)[0] < 200e6:
        return None
    size, path = max(found)
    forget(path)
    lib, piece = native(), 16 * 2**20
    engine = lib, lib.kibo_open(4, 1)
    try:
        files = {path: lib.kibo_file(engine[1], str(path) if os.name == "nt" else os.fsencode(path))}
        if files[path] < 0:
            return None
        count = int(min(limit, size * 0.8) // piece)
        places = np.linspace(0, size - piece - 1, count).astype(np.int64).tolist()
        slots, begin, read = [Slot([piece], engine) for _ in range(8)], time.perf_counter(), 0
        for i, at in enumerate(places):
            slot = slots[i % 8]
            if i >= 8 and slot.finish() != Slot.DONE:
                return None
            slot.load(files, [(path, at)], 0)
            read += piece
            if time.perf_counter() - begin > 8:  # un disco lento no debe tener al usuario esperando
                break
        for slot in slots:
            slot.finish()
        return round(read / (time.perf_counter() - begin) / GB, 2)
    finally:
        lib.kibo_close(engine[1])


class Machine:
    """Ficha del equipo. La velocidad del disco se guarda y se puede volver a medir."""

    def __init__(self, home, models):
        self.path, self.models, self.lock = Path(home) / "equipo.json", models, threading.Lock()
        self.fixed = dict(cpu=processor(), cores=psutil.cpu_count(logical=False) or 1, avx2=supported())
        self.fixed["ram_gb"] = round(psutil.virtual_memory().total / GB, 1)
        try:
            self.disk = json.loads(self.path.read_text(encoding="utf-8"))["disk_gb_s"]
        except (OSError, ValueError, KeyError):
            self.disk = None

    def measure(self):
        if not self.fixed["avx2"] or not self.lock.acquire(blocking=False):
            return
        try:
            speed = disk_speed(self.models)
            if speed:
                self.keep(speed)
        finally:
            self.lock.release()

    def keep(self, speed):
        self.disk = round(speed, 2)
        self.path.write_text(json.dumps(dict(disk_gb_s=self.disk, measured=time.strftime("%Y-%m-%d"))), encoding="utf-8")

    def view(self, gpu):
        free = shutil.disk_usage(self.models).free / GB
        return dict(self.fixed, disk_gb_s=self.disk, disk_free_gb=round(free), gpu=gpu and gpu["name"], vram_gb=gpu["total"] if gpu else 0)


def estimate(plan, ram_free, vram, disk=None, calculation=1.0):
    """Segundos por palabra que cabe esperar. Las proporciones salen de las medidas de docs/MOTOR.md."""
    total, each, disk = plan.get("total_gb"), plan.get("per_token_gb"), disk or TYPICAL_DISK
    if not each or not total:
        return None
    if plan["mode"] == "enjambre" and each > 0.9 * total:  # entero en la RAM y la tarjeta: lo limita la memoria, no el disco
        return max(0.05, each / 40)
    if plan["mode"] == "enjambre" or (plan["mode"] == "general" and each < 0.9 * total):
        return tuning.per_word(total, each, min(6.0, max(0.25, ram_free / 2)) + min(4.0, vram * 0.7), disk, calculation)
    outside = max(0.0, total - max(0.0, vram - 1.8) - max(0.0, (ram_free - 2.5) * 0.75))
    return max(0.05, outside / (0.6 * disk) + total / 15)


def verdict(card, pc, seconds=None):
    """(nivel, explicación): 'bien', 'lento' o 'no'. Los mínimos se comprueban antes de descargar o generar."""
    if not pc["avx2"]:
        return "no", "Este procesador no tiene AVX2, que el motor necesita"
    spare = pc["ram_gb"] - WINDOWS_GB
    if card["kind"] in ("video", "imagen"):
        what = "El vídeo" if card["kind"] == "video" else "Este modelo de imágenes"
        if pc["vram_gb"] < 3.5:
            return "no", f"{what} necesita una tarjeta NVIDIA de 4 GB o más"
        if spare < 3:
            return "no", f"{what} necesita al menos 8 GB de RAM"
    elif card["kind"] == "lector":
        if spare < 2:
            return "no", "Necesita al menos 6 GB de RAM"
    elif card["kind"] == "audio":
        need = card["gb"] * 1.1 + 0.3
        if spare < need:
            return "no", f"Necesita unos {need + WINDOWS_GB:.0f} GB de RAM y este PC tiene {pc['ram_gb']:.0f}"
    elif card["kind"] == "3d":
        if spare < 3.5:
            return "no", "El 3D necesita al menos 8 GB de RAM"
        if pc["vram_gb"] < 1.9:
            return "lento", "Sin una tarjeta NVIDIA puede tardar horas"
        if spare < 7:
            return "lento", "Va justo de RAM: cierra otros programas antes de generar"
    elif card["kind"] == "texto":
        need = (card.get("shared_gb") or 0) + PROGRAM_GB
        if spare < need:
            return "no", f"Necesita unos {need + WINDOWS_GB:.0f} GB de RAM y este PC tiene {pc['ram_gb']:.0f}"
        if spare < need + 1.5:
            return "lento", "Va justo de RAM: cierra otros programas antes de usarlo"
        if seconds and seconds > 3:
            return "lento", "Muy lento para conversar en este PC"
    else:
        return "bien", ""
    if pc["disk_gb_s"] and pc["disk_gb_s"] < 0.4 and card["gb"] > spare:
        return "lento", "Este disco es lento para un modelo que no cabe en la RAM. Un SSD NVMe lo cambia todo"
    return "bien", ""


def three(cards, free_gb, here=()):
    """Hasta tres modelos para conversar: [(papel, ficha)]. ``cards`` va de más a menos capaz. ``here``: los ya instalados.

    El más capaz que se puede usar sin desesperar, el mejor de los que van con soltura y el más rápido. Si el mejor ya es el más
    rápido, el tercero es el que menos ocupa.
    """
    good = [c for c in cards if c["level"] != "no" and c.get("seconds_per_word") and (c["id"] in here or c["gb"] + 10 <= free_gb)]
    able = next((c for c in good if c["seconds_per_word"] <= 2), None) or min(good, key=lambda c: c["seconds_per_word"], default=None)
    if not able:
        return []
    rest = [c for c in good if c is not able and c["seconds_per_word"] < able["seconds_per_word"]]
    if not rest:
        return [("equilibrado", able)]
    even = next((c for c in rest if c["seconds_per_word"] <= 0.35), rest[0])
    fast = min(rest, key=lambda c: c["seconds_per_word"])
    if fast is even:
        light = min((c for c in rest if c is not even and c["gb"] < even["gb"]), key=lambda c: c["gb"], default=None)
        return [*([("ligero", light)] if light else []), ("equilibrado", even), ("capaz", able)]
    return [("rapido", fast), ("equilibrado", even), ("capaz", able)]


def recommend(cards):
    """El mejor modelo de texto que aquí va con soltura. ``cards`` va de más a menos capaz."""
    good = [c for c in cards if c["level"] == "bien" and c.get("seconds_per_word")]
    fluent = [c for c in good if c["seconds_per_word"] <= 1]
    return (fluent or sorted(good, key=lambda c: c["seconds_per_word"]) or [dict(id=None)])[0]["id"]
