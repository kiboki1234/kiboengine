"""Texto de documentos: Word, PowerPoint, Excel, PDF y texto normal."""

import zipfile
from xml.etree import ElementTree

MOST = 40_000_000
PLAIN = set(".txt .md .csv .tsv .json .jsonl .py .js .ts .jsx .tsx .html .htm .css .xml .log .ini .toml .yaml .yml .cfg .conf .sql .sh .bat .cmd .ps1 .c .h .cpp .hpp .cs .java .kt .go .rs .rb .php .r .tex .srt .rst .ipynb .env .gitignore .jinja".split())  # fmt: skip
OFFICE = {".docx", ".pptx", ".xlsx", ".xlsm", ".pdf"}


def readable(path):
    return path.suffix.lower() in PLAIN | OFFICE or path.name.lower() in ("readme", "license", "makefile", "dockerfile", ".gitignore", ".env")


def plain(path):
    return readable(path) and path.suffix.lower() not in OFFICE


def _parts(path, prefix, tag, breaks):
    """Texto de los XML de un documento de Office, un párrafo por línea."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.startswith(prefix) and n.endswith(".xml") and "/" not in n[len(prefix) :]]
        names.sort(key=lambda n: (len(n), n))
        for name in names:
            if z.getinfo(name).file_size > MOST:
                raise ValueError("El documento es demasiado grande")
            out, line = [], []
            for e in ElementTree.fromstring(z.read(name)).iter():
                kind = e.tag.rsplit("}", 1)[-1]
                if kind in breaks:
                    out.append("".join(line))
                    line = []
                elif kind == tag and e.text:
                    line.append(e.text)
                elif kind == "tab":
                    line.append("\t")
            yield "\n".join(filter(str.strip, [*out, "".join(line)]))


def cell(value):
    if value is None:
        return ""
    return str(value).removesuffix(" 00:00:00").replace("\t", " ").replace("\n", " ")


def sheets(path):
    """(nombre, filas) de cada hoja de un Excel."""
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ValueError('Para leer Excel hace falta: pip install "kiboengine[agentes]"') from None
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book.worksheets:
            yield sheet.title, sheet.iter_rows(values_only=True)
    finally:
        book.close()


def pdf(source):
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise ValueError('Para leer PDF hace falta: pip install "kiboengine[agentes]"') from None
    try:
        pages = [f"[Página {i}]\n{(p.extract_text() or '').strip()}" for i, p in enumerate(PdfReader(source).pages, 1)]
    except PyPdfError as exc:
        raise ValueError(f"No se pudo leer el PDF: {exc}") from None
    if not any(p.split("\n", 1)[1] for p in pages):
        raise ValueError("El PDF no tiene texto: puede ser un escaneo. Si tienes leer_imagen, úsala con este archivo")
    return "\n".join(pages)


def text_of(path):
    """El texto de un archivo, sea cual sea su formato."""
    kind = path.suffix.lower()
    if path.stat().st_size > MOST:
        raise ValueError("El archivo pasa de 40 MB")
    try:
        if kind == ".docx":
            return "\n".join(_parts(path, "word/document", "t", {"p"}))
        if kind == ".pptx":
            return "\n".join(f"[Diapositiva {i}]\n{x}" for i, x in enumerate(_parts(path, "ppt/slides/slide", "t", {"p"}), 1))
        if kind in (".xlsx", ".xlsm"):
            return "\n".join(f"[Hoja {n}]\n" + "\n".join("\t".join(map(cell, r)).rstrip() for r in rows if any(v is not None for v in r)) for n, rows in sheets(path))
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError) as exc:
        raise ValueError(f"El documento está dañado o tiene contraseña: {exc}") from None
    if kind == ".pdf":
        return pdf(path)
    raw = path.read_bytes()
    if b"\0" in raw[:4096] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ValueError("No es un archivo de texto")
    for name in ("utf-16",) if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(name)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")
