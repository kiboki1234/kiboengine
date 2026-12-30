"""Archivos SafeTensors y lecturas directas del SSD en trozos."""

import json
import math
import mmap
import os
import re
import struct
import threading
from pathlib import Path

import numpy as np

from .gguf import header as gguf_header
from .gguf import packed
from .native import MIB, SECTOR, native

LINK = "origen.json"  # apunta a un GGUF que está fuera de la biblioteca
CHUNK = 2 * MIB  # Trozo de lectura: mantiene varias peticiones en el SSD hasta el final.


def gguf_file(root):
    """El archivo GGUF con el modelo de texto de una carpeta, si lo hay. Los de imagen (mmproj) no cuentan."""
    root = Path(root)
    if root.is_file():
        return root if root.suffix == ".gguf" else None
    if (link := root / LINK).is_file():  # el archivo está en otra carpeta del usuario
        where = json.loads(link.read_text(encoding="utf-8"))
        if "carpeta" in where:  # el modelo entero está en otra carpeta
            return gguf_file(where["carpeta"]) if Path(where["carpeta"]).is_dir() else None
        path = Path(where["archivo"])
        if not path.is_file():
            raise ValueError(f"Ya no está el archivo {path}")
        return path
    found = [p for p in sorted(root.glob("*.gguf")) or sorted(root.glob("*/*.gguf")) if "mmproj" not in p.name.lower()]
    if len(found) > 1 and len(found) == len({p.name for p in found if re.search(r"-\d{5}-of-\d{5}\.gguf$", p.name)}):
        first = [p for p in found if "-00001-of-" in p.name]
        found = first if len(first) == 1 else found
    if len(found) > 1:
        raise ValueError("Hay varios archivos GGUF en la carpeta: deja solo uno")
    return found[0] if found else None


class Checkpoint:
    """Cabeceras SafeTensors y lecturas directas de fragmentos."""

    # Lo que numpy no sabe representar (BF16) se lee como entero del mismo tamaño.
    TYPES = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "U8": np.uint8}
    TYPES |= {"I8": np.int8, "I32": np.int32, "I64": np.int64, "BOOL": np.bool_}

    def __init__(self, root):
        self.root = Path(root)
        self.local, self.handles, self.facts = threading.local(), [], {}
        weights = gguf_file(self.root)
        if weights:
            self.root = weights.parent
            self.facts, found = gguf_header(weights)
            self.info = {k: (weights.resolve(), at, shape, kind) for k, (at, shape, kind) in found.items()}
            return
        single = self.root if self.root.is_file() else None
        if single:
            self.root = single.parent
        index = self.root / "model.safetensors.index.json"
        names = [single.name] if single else (
            sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
            if index.exists()
            else ["model.safetensors"]
        )
        self.info = {}
        for name in names:
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError("Ruta de pesos inválida")
            size = path.stat().st_size
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                if not 0 < n <= min(10**8, size - 8):
                    raise ValueError(f"Cabecera inválida en {name}")
                header = json.loads(f.read(n))
            for key, t in header.items():
                if key == "__metadata__":
                    continue
                a, b = t["data_offsets"]
                kind = self.TYPES.get(t["dtype"])
                if kind is None or not 0 <= a <= b <= size - 8 - n:
                    raise ValueError(f"Tensor no admitido: {key}")
                if b - a != math.prod(t["shape"]) * np.dtype(kind).itemsize:
                    raise ValueError(f"Descarga incompleta o tensor dañado: {key}")
                self.info[key] = path, 8 + n + a, tuple(t["shape"]), t["dtype"]

    def size(self, key):
        """Bytes que ocupa un tensor."""
        _, _, shape, kind = self.info[key]
        return math.prod(shape) * np.dtype(self.TYPES[kind]).itemsize if kind in self.TYPES else packed(shape, kind)

    def reader(self, path):
        table = self.local.__dict__.setdefault("files", {})
        if path not in table:
            if os.name == "nt":
                from ..direct_read import DirectRead

                table[path] = DirectRead(path)
            else:
                table[path] = path.open("rb", buffering=0)
            self.handles.append(table[path])
        return table[path]

    def read(self, path, offset, size, buf):
        """Lee en ``buf``, alineado. Los datos quedan en ``buf[offset % SECTOR:]``."""
        start = offset // SECTOR * SECTOR
        skip = offset - start
        n = (skip + size + SECTOR - 1) // SECTOR * SECTOR
        f = self.reader(path)
        if os.name == "nt" and start + n <= f.limit:
            f.read_into(start, n, buf[:n])
            return
        if os.name == "nt":  # último sector incompleto del archivo
            with path.open("rb", buffering=0) as plain:
                return self.fill(plain, offset, size, buf[skip:])
        self.fill(f, offset, size, buf[skip:])

    @staticmethod
    def fill(f, offset, size, buf):
        f.seek(offset)
        done = 0
        while done < size:
            got = f.readinto(buf[done:size])
            if not got:
                raise IOError("Lectura incompleta de un experto")
            done += got

    def close(self):
        for h in self.handles:
            h.close()
        self.handles.clear()


class Slot:
    """Memoria de un experto y sus lecturas en curso."""

    LOADING, DONE, FAILED, CANCELLED = range(4)

    def __init__(self, sizes, engine):
        self.sizes, self.engine = sizes, engine
        room = [(n + SECTOR - 1) // SECTOR * SECTOR + SECTOR for n in sizes]
        self.memory = mmap.mmap(-1, sum(room))
        self.data = np.frombuffer(self.memory, np.uint8)
        self.starts = [sum(room[:j]) for j in range(len(room))]
        self.base = self.data.ctypes.data
        self.places = np.array([self.base + a for a in self.starts], np.int64)
        self.parts = [None] * len(sizes)
        self.ticket, self.state = None, self.DONE
        self.guess = False

    def load(self, files, places, priority):
        """``places``: (archivo, posición) o (archivo, posición, bytes). Pide el experto en trozos: el disco atiende varios a la vez hasta el final."""
        n = len(places)
        sizes = [p[2] if len(p) > 2 else self.sizes[j] for j, p in enumerate(places)]  # pueden ocupar menos que la ranura
        for j, (_, offset, *_) in enumerate(places):
            start = self.starts[j] + offset % SECTOR
            self.parts[j] = self.data[start : start + sizes[j]]
        file = np.array([files[p[0]] for p in places], np.int32)
        offset = np.array([p[1] for p in places], np.int64)
        size = np.array(sizes, np.int64)
        self.address = [self.base + self.starts[j] + p[1] % SECTOR for j, p in enumerate(places)]
        lib, handle = self.engine
        self.ticket = lib.kibo_load(handle, n, file.ctypes.data, offset.ctypes.data, size.ctypes.data, self.places.ctypes.data, CHUNK, priority)
        self.state = self.LOADING

    @property
    def loading(self):
        """No debe consultarse mientras un cálculo use la ranura."""
        if self.ticket is not None:
            self.settle(self.engine[0].kibo_state(self.engine[1], self.ticket))
        return self.state == self.LOADING

    def settle(self, state):
        self.state = state
        if state != self.LOADING:
            self.engine[0].kibo_forget(self.engine[1], self.ticket)
            self.ticket = None

    def finish(self):
        if self.ticket is not None:
            self.settle(self.engine[0].kibo_wait(self.engine[1], self.ticket))
        return self.state

    def cancel(self):
        return self.ticket is not None and bool(self.engine[0].kibo_cancel(self.engine[1], self.ticket))


class Packed:
    """Matriz empaquetada tal como está en el archivo."""

    CODES = {"Q4_0": 2, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "TQ1_0": 34}

    def __init__(self, data, shape, kind):
        if kind not in self.CODES:
            raise ValueError(f"Formato no admitido por el motor nativo: {kind}")
        self.data, self.shape, self.kind = data, shape, kind
        self.code, self.address, self.nbytes = self.CODES[kind], data.ctypes.data, data.nbytes


class Reader:
    """Archivos de un modelo y el motor nativo que los lee."""

    def __init__(self, root, readers=4, threads=4):
        self.lib = native()
        self.engine = self.lib, self.lib.kibo_open(readers, threads)
        self.files = Checkpoint(root)
        self.numbers = {}  # archivo -> número en el motor nativo

    def stats(self):
        out = np.zeros(3, np.int64)
        self.lib.kibo_stats(self.engine[1], out.ctypes.data)
        return out

    @property
    def read_bytes(self):
        return int(self.stats()[0])

    @property
    def read_seconds(self):
        return self.stats()[1] / 1e9

    @property
    def compute_seconds(self):
        return self.stats()[2] / 1e9

    def pull(self, places):
        """Lee (archivo, posición, tamaño) sin caché del sistema. Devuelve bytes por trozo."""
        slot = Slot([n for _, _, n in places], self.engine)
        slot.load({p: self.number(p) for p, _, _ in places}, [(p, a) for p, a, _ in places], 0)
        if slot.finish() != Slot.DONE:
            raise IOError("No se pudieron leer los pesos compartidos")
        return slot.parts

    def view(self, key):
        """Tensor completo en RAM. BF16 se devuelve como uint16."""
        path, offset, shape, dtype = self.files.info[key]
        if dtype not in self.files.TYPES:
            raise ValueError(f"{key} está en {dtype}: usa packed")
        kind = self.files.TYPES[dtype]
        (data,) = self.pull([(path, offset, math.prod(shape) * np.dtype(kind).itemsize)])
        if data.ctypes.data % np.dtype(kind).alignment:
            data = data.copy()
        return data.view(kind).reshape(shape)

    def packed(self, key):
        """Tensor en RAM con su formato empaquetado, sin convertir."""
        path, offset, shape, kind = self.files.info[key]
        (data,) = self.pull([(path, offset, self.files.size(key))])
        return Packed(data, shape, kind)

    def linked(self, key):
        """Como ``packed``, pero sin ocupar RAM: los bytes se traen del archivo cuando se tocan."""
        path, offset, shape, kind = self.files.info[key]
        return Packed(np.memmap(path, np.uint8, "r", offset, (self.files.size(key),)), shape, kind)

    def floats(self, key):
        x = self.view(key)
        return self.widen(x) if x.dtype == np.uint16 else x.astype(np.float32)

    @staticmethod
    def widen(x):
        return (x.astype(np.uint32) << 16).view(np.float32)

    def number(self, path):
        if path not in self.numbers:
            name = str(path) if os.name == "nt" else os.fsencode(path)
            self.numbers[path] = self.lib.kibo_file(self.engine[1], name)
            if self.numbers[path] < 0:
                raise OSError(f"No se pudo abrir {path}")
        return self.numbers[path]

    def close(self):
        if self.engine[1]:
            self.lib.kibo_close(self.engine[1])
            self.engine = self.lib, None
        self.files.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
