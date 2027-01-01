"""La biblioteca de Windows ofrece todo lo que Python le pide. En Linux se exporta sin pedirlo, así que ahí no se nota si falta."""

import ast
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "kiboengine"


def exports(path):
    b = path.read_bytes()
    word = lambda at: struct.unpack_from("<I", b, at)[0]  # noqa: E731
    pe = word(60)
    count, size = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    parts = [struct.unpack_from("<4I", b, pe + 24 + size + 40 * i + 8) for i in range(count)]
    place = lambda a: next(a - v + p for s, v, n, p in parts if v <= a < v + max(s, n))  # noqa: E731
    table = place(word(pe + 24 + 112))
    names = place(word(table + 32))
    starts = [place(word(names + 4 * i)) for i in range(word(table + 24))]
    return {b[a : b.index(b"\0", a)].decode() for a in starts}


def test_the_windows_library_offers_everything():
    tree = ast.parse((HERE / "core" / "native.py").read_text(encoding="utf-8"))
    native = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "native")
    asked = {"kibo_" + row.elts[0].value for loop in ast.walk(native) if isinstance(loop, ast.For) and isinstance(loop.iter, ast.Tuple) for row in loop.iter.elts}
    assert len(asked) > 60 and "kibo_whole" in asked
    assert not asked - exports(HERE / "_swarm.dll")
