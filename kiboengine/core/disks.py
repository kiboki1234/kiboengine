"""Qué discos tiene el equipo y a qué velocidad lee cada uno, solos y a la vez. No necesita permisos de administrador."""

import ctypes
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .native import native

PIECE = 8 * 2**20
USB = 7


def windows_facts(letter):
    """(número del disco físico, si es SSD, si es USB) de una unidad como ``C:``."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(rf"\\.\{letter}", 0, 3, None, 3, 0, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        return None
    try:
        got = ctypes.c_ulong()

        def ask(code, question, size):
            answer = ctypes.create_string_buffer(size)
            good = kernel.DeviceIoControl(
                ctypes.c_void_p(handle), code, question, len(question) if question else 0, answer, size, ctypes.byref(got), None
            )
            return answer.raw if good else None

        def number(raw, at):
            return int.from_bytes(raw[at : at + 4], "little")

        place = ask(0x2D1080, None, 12)
        if place is None:  # un volumen repartido en varios discos
            return None
        seek = ask(0x2D1400, (7).to_bytes(4, "little") + bytes(8), 12)
        kind = ask(0x2D1400, bytes(12), 1024)
        return number(place, 4), seek is not None and not seek[8], kind is not None and number(kind, 28) == USB
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def linux_facts(folder):
    dev = os.stat(folder).st_dev
    node = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve(strict=True)
    while under := sorted((node / "slaves").glob("*")):  # cifrado o LVM: el disco de verdad está debajo
        node = under[0].resolve(strict=True)
    if (node / "partition").exists():
        node = node.parent
    return node.name, (node / "queue/rotational").read_text().strip() == "0", "/usb" in str(node)


def facts(folder):
    try:
        return windows_facts(Path(folder).resolve().drive) if os.name == "nt" else linux_facts(folder)
    except (OSError, AttributeError, ValueError):
        return None


def others(folder):
    """Carpetas, una por disco, en discos internos SSD distintos del de ``folder``. Primero la que más sitio tiene."""
    import psutil

    mine = facts(folder)
    if mine is None:
        return []
    out = {}
    for part in psutil.disk_partitions(all=False):
        if os.name == "nt" and "fixed" not in part.opts:
            continue
        found = facts(part.mountpoint)
        if found is None or found[0] == mine[0] or not found[1] or found[2]:
            continue
        home = Path.home()
        same = os.stat(home).st_dev == os.stat(part.mountpoint).st_dev if os.name != "nt" else home.drive == Path(part.mountpoint).drive
        place = (home if same else Path(part.mountpoint)) / "KiboEngine-copia"
        if not os.access(place.parent, os.W_OK):
            continue
        free = shutil.disk_usage(part.mountpoint).free
        if found[0] not in out or free > out[found[0]][1]:
            out[found[0]] = place, free
    return [place for place, _ in sorted(out.values(), key=lambda x: -x[1])]


def forget(path):
    """En Linux el motor lee a través de la caché del sistema. Antes de medir se suelta lo que haya de ese archivo."""
    if hasattr(os, "posix_fadvise"):
        with open(path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def speed(path, seconds=1.5, readers=4):
    """GB/s de un archivo grande, leído a saltos y sin la caché del sistema, como lee el motor."""
    from .store import Slot

    size = Path(path).stat().st_size
    if size < 4 * PIECE:
        return 0.0
    forget(path)
    lib = native()
    engine = lib, lib.kibo_open(readers, 1)
    try:
        file = {path: lib.kibo_file(engine[1], str(path) if os.name == "nt" else os.fsencode(path))}
        if file[path] < 0:
            return 0.0
        rng, slots = np.random.default_rng(0), [Slot([PIECE], engine) for _ in range(max(6, readers + 4))]
        start, read, i = time.perf_counter(), 0, 0
        while time.perf_counter() - start < seconds or i < len(slots):
            slot = slots[i % len(slots)]
            if i >= len(slots) and slot.finish() != Slot.DONE:
                return 0.0
            slot.load(file, [(path, int(rng.integers(0, size - PIECE)) // 4096 * 4096)], 0)
            read, i = read + PIECE, i + 1
        for slot in slots:
            slot.finish()
        return read / (time.perf_counter() - start) / 1e9
    finally:
        lib.kibo_close(engine[1])


def together(first, second, seconds=1.5):
    """GB/s de dos archivos a la vez: dice si de verdad son discos independientes."""
    out = [0.0, 0.0]

    def one(i, path):
        out[i] = speed(path, seconds)

    work = [threading.Thread(target=one, args=x) for x in enumerate((first, second))]
    for t in work:
        t.start()
    for t in work:
        t.join()
    return sum(out)


def sample(folder, size=512 * 2**20):
    """Archivo de prueba con contenido que ningún disco puede comprimir."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path, piece = folder / "prueba.tmp", np.random.default_rng().bytes(16 * 2**20)
    with path.open("wb") as f:
        for _ in range(size // len(piece)):
            f.write(piece)
        f.flush()
        os.fsync(f.fileno())
    return path
