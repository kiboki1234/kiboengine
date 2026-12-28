"""Leer documentos: fotos, capturas y páginas escaneadas a texto, con Unlimited-OCR de Baidu.

El texto lo escribe el mismo motor de expertos que los demás modelos. Lo propio de este es la vista
(``vision.py``), una parte fija en cada capa además de los expertos y una memoria que conserva la
página entera pero solo los últimos 128 tokens escritos: no crece con la longitud del documento.

    python -m kiboengine.ocr models/Unlimited-OCR factura.jpg
"""

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from .core.cache import Memory
from .swarm import Swarm
from .vision import Vision, prepare

IMAGE, STOP = 128815, 1  # el hueco que ocupa cada casilla de la imagen, y el final
REPEAT, BACK = 35, 128  # no repite 35 tokens seguidos que ya estén entre los últimos 128
MARK = re.compile(r"<\|det\|>\s*([^<\s]+)(?:\s*\[([^\]]*)\])?\s*<\|/det\|>")


class Recent(Memory):
    """Guarda siempre lo leído, y de lo escrito solo los últimos ``last`` tokens."""

    def __init__(self, heads, size, last):
        super().__init__(heads, size, None)
        self.last, self.fixed = last, None

    def room(self, pos, n):
        if self.fixed is None or pos - self.fixed < self.last:
            return super().room(pos, n)
        if n != 1:
            raise ValueError("Mientras escribe, los tokens van de uno en uno")
        a, b = self.fixed, self.fixed + self.last
        for x in (self.keys, self.values):
            x[:, a : b - 1] = x[:, a + 1 : b].copy()
        return b - 1


class Ocr(Swarm):
    def __init__(self, root, **options):
        options["memo"] = None
        self.seen = None  # (lo que se vio, posición de cada casilla)
        super().__init__(root, **options)
        self.vision = Vision(self)

    def close(self):
        if hasattr(self, "vision"):
            self.vision.close()
        super().close()

    # ----- La parte de texto -----

    def load_layer(self, l):
        w = super().load_layer(l)
        base = f"model.layers.{l}.mlp." + ("" if l < self.family.first else "shared_experts.")
        w["own"] = [self.view(f"{base}{n}_proj.weight") for n in ("gate", "up", "down")]
        return w

    def shared_shapes(self):
        return super().shared_shapes() + [m.shape for w in self.layers for m in w["own"]]

    def own(self, l, x):
        """La parte de la capa que se usa siempre: toda la primera, y los expertos comunes de las demás."""
        gate, up, down = self.layers[l]["own"]
        a, b = self.linears(x, (gate, None), (up, None))
        mid = np.empty_like(a)
        for row, other, out in zip(a, b, mid, strict=True):
            self.lib.kibo_silu(row.ctypes.data, other.ctypes.data, len(row), out.ctypes.data)
        return self.linear(mid, down)

    def mixture(self, l, x):
        if l < self.family.first:
            if self.look is not None and len(x) == 1:
                self.look_ahead(l)
            return self.own(l, x)
        return super().mixture(l, x) + self.own(l, x)

    def foresee(self, l, x):
        if l >= self.family.first:
            super().foresee(l, x)

    def embedding(self, tokens):
        x = super().embedding(tokens)
        if self.seen is not None:
            cells, order = self.seen
            place = order[self.pos : self.pos + len(tokens)]
            x[place >= 0] = cells[place[place >= 0]]
        return x

    # ----- Leer una página -----

    def tokens(self, text):
        if not hasattr(self, "tokenizer"):
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def read(self, image, *, detail=False, prompt="document parsing.", limit=8192, progress=None):
        """Los tokens que escribe el modelo al mirar ``image``. ``progress(parte, hecho, total)``."""
        self.reset()
        self.vision.progress = progress and (lambda a, b: progress("mirar", a, b))
        cells = self.vision.page(*prepare(image, detail))
        ids = [self.cfg.get("bos_token_id", 0), *[IMAGE] * len(cells), *self.tokens(prompt)]
        order = np.full(len(ids), -1)
        order[1 : 1 + len(cells)] = np.arange(len(cells))
        limit = min(limit, self.context - len(ids))
        if limit < 1:
            raise ValueError("La página no cabe en el contexto")
        self.seen, self.progress = (cells, order), progress and (lambda a, b: progress("leer", a, b))
        try:
            x = self.prefill(ids, self.run)
        finally:
            self.seen = self.progress = None
        for m in self.memory:
            m.fixed = self.pos
        for i in range(limit):
            token = self.pick(x, barred(ids))
            if token == STOP:
                return
            ids.append(token)
            yield token
            if i < limit - 1:
                x = self.run([token])

    def pick(self, x, out):
        """La palabra más probable que no esté en ``out``."""
        if not out and self.output is not None:
            t = time.perf_counter()
            token = self.output.best(np.ascontiguousarray(x[0], np.float32))
            self.times["head"] += time.perf_counter() - t
            return token
        if self.head is None:
            self.head = self.view(self.head_key)
        score = self.linear(x, self.head)[0]
        score[list(out)] = -np.inf
        return int(score.argmax())

    def text(self, image, **options):
        return clean(self.tokenizer_decode(list(self.read(image, **options))))

    def tokenizer_decode(self, ids):
        self.tokens("")
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def barred(ids, size=REPEAT, back=BACK):
    """Tokens que completarían una repetición de ``size`` dentro de los últimos ``back``."""
    if len(ids) < size:
        return set()
    recent = ids[-back:]
    end = recent[1 - size :]
    last = end[-1]
    return {recent[i + size - 1] for i in range(len(recent) - size + 1) if recent[i + size - 2] == last and recent[i : i + size - 1] == end}


def blocks(raw):
    """Las partes de la página: (tipo, posición, texto). La posición va de 0 a 999."""
    out, marks = [], list(MARK.finditer(raw))
    if not marks:
        return [("text", None, raw.strip())] if raw.strip() else []
    if raw[: marks[0].start()].strip():
        out.append(("text", None, raw[: marks[0].start()].strip()))
    for i, m in enumerate(marks):
        box = [int(n) for n in re.findall(r"\d+", m[2] or "")]
        out.append((m[1], box or None, raw[m.end() : marks[i + 1].start() if i + 1 < len(marks) else len(raw)].strip()))
    return out


def grid(found):
    """Una tabla sencilla en Markdown. Si une celdas, se queda como estaba."""
    whole = found[0]
    if re.search(r"(?:col|row)span", whole):
        return whole
    rows = [[" ".join(html.unescape(re.sub(r"<[^>]+>", " ", c)).split()).replace("|", "\\|") for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] for r in re.findall(r"<tr[^>]*>(.*?)</tr>", whole, re.S)]
    if not rows or not rows[0]:
        return whole
    wide = max(map(len, rows))
    lines = ["| " + " | ".join(r + [""] * (wide - len(r))) + " |" for r in rows]
    return "\n".join([lines[0], "|" + " --- |" * wide, *lines[1:]])


def clean(raw):
    """El texto en Markdown, sin las marcas de posición."""
    text = "\n\n".join(("## " if kind == "title" and not text.startswith("#") else "") + text for kind, _, text in blocks(raw) if text and kind != "image")
    return re.sub(r"<table[^>]*>.*?</table>", grid, text, flags=re.S)


def picture(path, page=1):
    """(imagen, páginas) de una imagen o de un PDF."""
    from PIL import Image

    path = Path(path)
    if path.suffix.lower() != ".pdf":
        try:
            image = Image.open(path)
            count = getattr(image, "n_frames", 1) if path.suffix.lower() in (".tif", ".tiff") else 1
            if not 1 <= page <= count:
                raise ValueError(f"Tiene {count} {'página' if count == 1 else 'páginas'}")
            image.seek(page - 1)
            image.load()
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"No se pudo abrir la imagen: {exc}") from None
        return image, count
    try:
        import pypdfium2
    except ImportError:
        raise ValueError('Para leer PDF escaneados hace falta: pip install "kiboengine[agentes]"') from None
    try:
        book = pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as exc:
        raise ValueError(f"No se pudo abrir el PDF: {exc}") from None
    try:
        if not 1 <= page <= len(book):
            raise ValueError(f"Tiene {len(book)} {'página' if len(book) == 1 else 'páginas'}")
        sheet = book[page - 1]
        return sheet.render(scale=2048 / max(*sheet.get_size(), 1)).to_pil().convert("RGB"), len(book)
    finally:
        book.close()


def start(a):
    from .families import read_config
    from .swarm import settings

    options = settings(a.modelo, a.ritmo, gpu_mib=0 if a.cpu else None)
    return Ocr(a.modelo, context=min(16384, read_config(a.modelo)["max_position_embeddings"]), **options)


def answer(a):
    """Para otros programas: una línea JSON con el texto."""
    try:
        image, pages = picture(a.imagen, a.pagina)
        with start(a) as m:
            ids, end, cut = [], time.monotonic() + a.segundos, True
            source = m.read(image, detail=a.detalle, limit=a.limite)
            for token in source:
                ids.append(token)
                if time.monotonic() > end:
                    break
            else:
                cut = len(ids) >= a.limite
            out = dict(text=clean(m.tokenizer_decode(ids)), pages=pages, cut=cut, tokens=len(ids))
    except (ValueError, OSError, MemoryError, RuntimeError) as exc:
        out = dict(error=str(exc) or type(exc).__name__)
    sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description="Lee una imagen con Unlimited-OCR")
    p.add_argument("modelo", type=Path)
    p.add_argument("imagen", type=Path, help="imagen o PDF")
    p.add_argument("--detalle", action="store_true", help="mira también la página por partes: mejor con letra pequeña, más lento")
    p.add_argument("--crudo", action="store_true", help="con las marcas de posición")
    p.add_argument("--ritmo", default="normal", choices=("tranquilo", "normal", "ultra"))
    p.add_argument("--limite", type=int, default=8192)
    p.add_argument("--cpu", action="store_true", help="sin tarjeta")
    p.add_argument("--pagina", type=int, default=1, help="página del PDF")
    p.add_argument("--segundos", type=float, default=3600, help="tiempo máximo de escritura")
    p.add_argument("--json", action="store_true", help="una línea para otros programas")
    a = p.parse_args(argv)
    if a.json:
        return answer(a)
    with start(a) as m:
        t, marks = time.perf_counter(), {}

        def progress(part, done, total):
            marks[part] = time.perf_counter() - t
            print(f"\r{part} {100 * done // total} %   ", end="", file=sys.stderr, flush=True)

        ids, first = [], None
        for token in m.read(picture(a.imagen, a.pagina)[0], detail=a.detalle, limit=a.limite, progress=progress):
            first = first or time.perf_counter()
            ids.append(token)
        end = time.perf_counter()
        raw = m.tokenizer_decode(ids)
        print(file=sys.stderr)
        print(raw if a.crudo else clean(raw))
        speed = (len(ids) - 1) / (end - first) if first and len(ids) > 1 else 0
        print(f"\nMirar {marks.get('mirar', 0):.1f} s, leer {marks.get('leer', 0) - marks.get('mirar', 0):.1f} s, escribir {len(ids)} tokens a {speed:.1f}/s. Total {end - t:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
