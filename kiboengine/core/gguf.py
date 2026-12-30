"""Cabecera de archivos GGUF: dónde está cada tensor. No interpreta ni ejecuta nada del archivo."""

import math
import struct
from contextlib import nullcontext
from pathlib import Path

SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
KINDS = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54)}
LIMIT = 2 * 10**8


def packed(shape, kind):
    """Bytes de un tensor de esa forma."""
    group, size = next((g, s) for name, g, s in KINDS.values() if name == kind)
    if shape and shape[-1] % group:
        raise ValueError(f"Forma no admitida en {kind}: {shape}")
    return math.prod(shape) // group * size


def known(shape, kind):
    """Lo que ocupa un tensor, o cero si su formato no está en la lista."""
    try:
        return 0 if kind.startswith("tipo") else packed(shape, kind)
    except ValueError:
        return 0


def layout(path, source=None, total=None):
    """(datos, bytes de cada tensor). Sirve para cualquier formato de pesos, también los que ``header`` no conoce.

    ``source`` y ``total``: un archivo ya abierto y su tamaño, por ejemplo uno que se lee por internet.
    """
    data, found = header(path, source, total, strict=False)
    total = Path(path).stat().st_size if total is None else total
    order = sorted((at, name) for name, (at, _, _) in found.items())
    ends = [at for at, _ in order[1:]] + [total]
    if any(at + known(shape, kind) > total for at, shape, kind in found.values()):
        raise ValueError(f"Descarga incompleta: {Path(path).name}")
    return data, {name: end - at for (at, name), end in zip(order, ends)}


def header(path, source=None, total=None, strict=True, whole=False):
    """(datos, tensores): tensores es nombre -> (posición, forma, tipo), con la forma en el orden de numpy.

    ``whole``: también las listas largas, como el vocabulario.
    """
    path = Path(path)
    total = path.stat().st_size if total is None else total
    with nullcontext(source) if source else path.open("rb") as f:

        def read(n):
            if n > LIMIT:
                raise ValueError(f"Cabecera inválida en {path.name}")
            data = f.read(n)
            if len(data) != n:
                raise ValueError(f"Archivo incompleto: {path.name}")
            return data

        def number(code):
            return struct.unpack("<" + code, read(struct.calcsize("<" + code)))[0]

        def value(kind, keep=True):
            if kind == 8:
                return read(number("Q")).decode("utf-8", "replace")
            if kind == 9:
                inner, count = number("I"), number("Q")
                if count > 10**7:
                    raise ValueError(f"Cabecera inválida en {path.name}")
                if inner in SIMPLE:
                    code = SIMPLE[inner]
                    return struct.unpack(f"<{count}{code}", read(count * struct.calcsize("<" + code)))
                if whole or count < 10000:
                    return [value(inner) for _ in range(count)]
                for _ in range(count):
                    value(inner)
                return None  # el vocabulario se toma de tokenizer.json
            if kind not in SIMPLE:
                raise ValueError(f"Dato desconocido en {path.name}")
            return number(SIMPLE[kind])

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError(f"{path.name} no es un archivo GGUF admitido")
        tensors, facts = number("Q"), number("Q")
        if tensors > 10**6 or facts > 10**5:
            raise ValueError(f"Cabecera inválida en {path.name}")
        data = {}
        for _ in range(facts):
            name = value(8)
            data[name] = value(number("I"))
        out = {}
        for _ in range(tensors):
            name, dims = value(8), number("I")
            if dims > 8:
                raise ValueError(f"Cabecera inválida en {path.name}")
            shape = tuple(number("Q") for _ in range(dims))[::-1]
            kind, at = number("I"), number("Q")
            out[name] = at, shape, KINDS[kind][0] if kind in KINDS else f"tipo {kind}"
        align = data.get("general.alignment", 32)
        start = -(-f.tell() // align) * align
    for name, (at, shape, kind) in out.items():
        if strict and not kind.startswith("tipo") and start + at + packed(shape, kind) > total:
            raise ValueError(f"Descarga incompleta: {path.name}")
        out[name] = start + at, shape, kind
    return data, out
