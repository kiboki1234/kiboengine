"""Lecturas guardadas en el SSD: lo que un modelo ya leyó no se vuelve a calcular.

Al leer un texto, el modelo produce unas claves y unos valores por capa. Se guardan por tramos de 256 tokens.
El nombre de cada tramo resume el modelo y todo el texto hasta él, así que dos textos que empiezan igual comparten
tramos. Son las mismas cifras FP32 que se calcularon: la respuesta es idéntica a la de leerlo todo otra vez.
"""

import hashlib
import json
import os
import shutil
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STEP = 256  # múltiplo de 16 y de 64: los repartos de la atención y del selector caen en el mismo sitio
FORMAT = 2  # cambia si el cálculo cambia de resultado
GIB = 2**30


def fingerprint(root):
    """Resume el modelo: su configuración y el nombre, tamaño y fecha de sus pesos."""
    root, h = Path(root), hashlib.sha256(f"kibo {FORMAT} {STEP}".encode())
    h.update((root / "config.json").read_bytes())
    for p in sorted(root.iterdir()):
        if p.suffix in (".safetensors", ".gguf"):
            s = p.stat()
            h.update(f"{p.name} {s.st_size} {s.st_mtime_ns}".encode())
    return h.digest()


class Memo:
    """``rooms``: (grupos, dimensión, ventana) de cada capa."""

    def __init__(self, folder, root, rooms, *, limit_gib=8, spare_gib=20):
        self.folder, self.limit, self.spare = Path(folder), limit_gib * GIB, spare_gib * GIB
        self.folder.mkdir(parents=True, exist_ok=True)
        self.root, self.rooms = fingerprint(root), rooms
        # De una capa con ventana solo hace falta el final de cada tramo.
        self.kept = [min(w - 1, STEP) if w else STEP for _, _, w in rooms]
        self.offsets, at = [], 0
        for (k, d, _), n in zip(rooms, self.kept, strict=True):
            self.offsets.append(at)
            at += 8 * k * d * n
        self.size = at
        self.hands = ThreadPoolExecutor(4, thread_name_prefix="kibo-memo")
        self.parts, self.jobs, self.first, self.ready = {}, [], 0, []
        self.saved = self.reused = 0  # tramos
        for old in self.folder.glob("*.tmp"):
            if time.time() - old.stat().st_mtime > 3600:
                old.unlink(missing_ok=True)

    def names(self, tokens):
        out, last = [], self.root
        for a in range(0, len(tokens) // STEP * STEP, STEP):
            last = hashlib.sha256(last + np.asarray(tokens[a : a + STEP], np.int64).tobytes()).digest()
            out.append(last.hex()[:40])
        return out

    def path(self, name):
        return self.folder / f"{name}.kv"

    # --- Recuperar

    def recall(self, tokens, memory):
        """Llena ``memory`` con el principio ya leído de ``tokens``. Devuelve cuántos tokens cubre."""
        names = self.names(tokens[:-2])  # se calculan al menos dos: la primera palabra sale igual que al leerlo todo
        good = 0
        while good < len(names) and self.there(names[good]):
            good += 1
        while good:
            bad = self.fill(names[:good], memory)
            if bad is None:
                break
            good = bad
        pos = good * STEP
        now = time.time()
        for name in names[:good]:
            try:
                os.utime(self.path(name), (now, now))
            except OSError:
                pass
        self.reused += good
        return pos

    def fill(self, names, memory):
        """Copia los tramos a la memoria de cada capa. Devuelve el primero que no sirva, o None."""
        pos, firsts = len(names) * STEP, []
        for m, (_, _, w) in zip(memory, self.rooms, strict=True):
            keep = min(pos, w - 1) if w else pos
            firsts.append(pos - keep)
            m.start(pos - keep, keep)
        for some in range(0, len(names), 8):  # de ocho en ocho: no hace falta tenerlos todos en RAM a la vez
            for i, block in enumerate(self.hands.map(self.load, names[some : some + 8]), some):
                if block is None:
                    return i
                for l, ((k, d, _), n, first, m) in enumerate(zip(self.rooms, self.kept, firsts, memory, strict=True)):
                    a = (i + 1) * STEP - n  # primer token que guarda el tramo
                    if a + n <= first:
                        continue
                    part = block[self.offsets[l] :][: 8 * k * d * n].view(np.float32).reshape(2, k, n, d)
                    cut = max(0, first - a)
                    at = a + cut - first
                    m.keys[:, at : at + n - cut], m.values[:, at : at + n - cut] = part[0, :, cut:], part[1, :, cut:]

    def there(self, name):
        try:
            return self.path(name).stat().st_size == self.size + 4
        except OSError:
            return False

    def load(self, name):
        try:
            data = np.fromfile(self.path(name), np.uint8)
        except OSError:
            return None
        body = data[: self.size]
        if len(data) != self.size + 4 or zlib.crc32(body) != int(data[self.size :].view(np.uint32)[0]):
            self.path(name).unlink(missing_ok=True)
            return None
        return body

    # --- Guardar

    def begin(self, tokens, pos):
        """Se van a leer ``tokens`` desde ``pos``. Prepara los tramos completos que falten."""
        self.drop()
        try:
            self.prepare(tokens, pos)
        except OSError:  # sin permiso o sin sitio: se lee igual, sin guardar
            self.drop()

    def prepare(self, tokens, pos):
        self.began = time.time()
        names = self.names(tokens)
        wanted = [i for i in range(pos // STEP, len(names)) if not self.there(names[i])]
        if not wanted or not self.make_room(len(wanted) * (self.size + 4)):
            return
        self.ready = names
        for i in wanted:
            path = self.folder / f"{names[i]}.{os.getpid()}.tmp"
            path.write_bytes(b"")
            self.parts[i] = path

    def note(self, l, memory, start, n):
        """La capa ``l`` acaba de calcular ``n`` tokens desde ``start``, que cae al principio de un tramo."""
        if not self.parts:
            return
        k, d, _ = self.rooms[l]
        kept = self.kept[l]
        for i in range(start // STEP, (start + n) // STEP):
            if i in self.parts:
                a = (i + 1) * STEP - kept - memory.base
                part = np.stack((memory.keys[:, a : a + kept], memory.values[:, a : a + kept]))
                self.jobs.append(self.hands.submit(self.write, self.parts[i], self.offsets[l], part))
        while len(self.jobs) > 64:
            if self.jobs.pop(0).exception():
                self.drop()

    @staticmethod
    def write(path, offset, part):
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(part)

    def finish(self):
        """Todo leído: los tramos ya se pueden usar. En segundo plano: la respuesta no espera."""
        jobs, parts, names, self.jobs, self.parts = self.jobs, self.parts, self.ready, [], {}
        if parts:
            threading.Thread(target=self.settle, args=(jobs, parts, names, self.began), daemon=True).start()

    def erased(self, since):
        try:
            return float((self.folder / "borrado").read_text()) >= since
        except (OSError, ValueError):
            return False

    def settle(self, jobs, parts, names, began):
        try:
            for job in jobs:
                job.result()
            for i, path in parts.items():
                with open(path, "r+b") as f:
                    total = 0
                    while block := f.read(2**22):
                        total = zlib.crc32(block, total)
                    f.write(total.to_bytes(4, "little"))
                    f.flush()
                if self.erased(began):
                    raise OSError("Lecturas borradas entretanto")
                path.replace(self.path(names[i]))
                self.saved += 1
        except OSError:
            for path in parts.values():
                path.unlink(missing_ok=True)

    def drop(self):
        """Olvida una lectura a medias."""
        jobs, parts, self.jobs, self.parts = self.jobs, self.parts, [], {}
        for job in jobs:
            job.exception()
        for path in parts.values():
            path.unlink(missing_ok=True)

    def make_room(self, need):
        """Borra lo que hace más tiempo que no se usa. False si no hay sitio."""
        have = []
        for p in self.folder.glob("*.kv"):
            try:
                s = p.stat()
                have.append((s.st_mtime, s.st_size, p))
            except OSError:
                pass
        total, free = sum(s for _, s, _ in have), shutil.disk_usage(self.folder).free
        if need > self.limit:
            return False
        have.sort()
        for _, size, p in have:
            if total + need <= self.limit and free - need >= self.spare:
                break
            try:
                p.unlink()
                total, free = total - size, free + size
            except OSError:
                pass
        return total + need <= self.limit and free - need >= self.spare

    def close(self):
        self.drop()
        self.hands.shutdown()


def usage(folder):
    """Bytes y tramos guardados."""
    sizes = []
    for p in Path(folder).glob("*.kv"):
        try:
            sizes.append(p.stat().st_size)
        except OSError:
            pass
    return sum(sizes), len(sizes)


def clear(folder):
    """Borra lo guardado. La marca hace que tampoco quede lo que se esté guardando ahora."""
    if Path(folder).is_dir():
        (Path(folder) / "borrado").write_text(str(time.time()))
    for p in Path(folder).glob("*.kv"):
        p.unlink(missing_ok=True)


def allowed(folder):
    try:
        return json.loads((Path(folder) / "ajustes.json").read_text(encoding="utf-8")).get("guardar", True)
    except (OSError, ValueError):
        return True


def allow(folder, yes):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "ajustes.json").write_text(json.dumps(dict(guardar=bool(yes))), encoding="utf-8")
