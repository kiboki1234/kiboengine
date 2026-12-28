"""Archivos de una carpeta, y solo de ella. Lo que se cambia o se borra deja copia en ``.kiboengine/copias``."""

import csv
import io
import os
import re
import shutil
import sqlite3
import time
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path

from ..tools import tool
from .documento import OFFICE, cell, plain, readable, sheets, text_of

SKIP = {".git", ".kiboengine", "node_modules", "__pycache__", ".venv", "venv", ".ruff_cache", ".pytest_cache", ".mypy_cache", ".cache"}
LINES = 150
ALL, HERE, TOP, HEAD = 200, 120, 60, 900  # archivos que se listan uno a uno, nombres de un nivel, subcarpetas y letras del principio


class Folder:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"No existe la carpeta {root}")

    def path(self, name, exists=True):
        """La ruta de ``name``. Se niega a salir de la carpeta, también por un enlace."""
        name = name.strip().strip('"').replace("\\", "/")
        relative = Path(name)
        if not relative.is_absolute() and ":" in name:
            raise ValueError("El nombre no puede llevar dos puntos")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Esa ruta está fuera de la carpeta permitida")
        if set(p.lower() for p in path.relative_to(self.root).parts) & {".git", ".kiboengine"}:
            raise ValueError("Esa carpeta es interna y no se puede usar")
        if exists and not path.exists():
            raise ValueError(f"No existe {name}. {self.near(path)}")
        return path

    def near(self, path):
        """Lo que sí hay donde se buscaba, para que el modelo no tenga que volver a adivinar."""
        place = path.parent
        while not place.is_dir():
            place = place.parent
        names = sorted(p.name + "/" * p.is_dir() for p in place.iterdir() if p.name not in SKIP)
        where = "la carpeta principal" if place == self.root else self.name(place)
        return f"En {where} hay: {', '.join(names[:40])}{f' y {len(names) - 40} más' if len(names) > 40 else ''}" if names else "Usa ver_carpeta para ver los nombres"

    def name(self, path):
        return path.relative_to(self.root).as_posix()

    def walk(self, start=None):
        for place, folders, files in os.walk(start or self.root):
            folders[:] = sorted(f for f in folders if f not in SKIP)
            yield from (p for n in sorted(files) if (p := Path(place) / n).resolve().is_relative_to(self.root))

    def keep(self, path, move=False):
        """Copia de seguridad antes de cambiar o borrar."""
        to = self.root / ".kiboengine" / "copias" / f"{datetime.now():%Y%m%d-%H%M%S-%f}" / self.name(path)
        to.parent.mkdir(parents=True)
        if move:
            shutil.move(path, to)
        elif path.is_file():
            shutil.copy2(path, to)
        return self.name(to)


def _amount(files):
    """Cuántos archivos, cuánto ocupan y de qué tipos son sobre todo."""
    kinds = Counter(p.suffix.lower() or "sin extensión" for p, _ in files).most_common(3)
    size = sum(s for _, s in files)
    text = f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{max(1, size // 1000)} KB"
    return f"{len(files)} {'archivo' if len(files) == 1 else 'archivos'}, {text} ({', '.join(f'{k} {n}' for k, n in kinds)})"


def _overview(folder, start, found):
    """Una carpeta con demasiados archivos para listarlos: primero sus subcarpetas y después lo que hay suelto."""
    inside, loose = {}, []
    for p, size in found:
        first, *deeper = p.relative_to(start).parts
        if deeper:
            inside.setdefault(first, []).append((p, size))
        else:
            loose.append(p.name)
    out = [f"Hay {len(found)} archivos. Este es el primer nivel."]
    if inside:
        out.append("\nSubcarpetas. Para entrar en una, usa ver_carpeta con su nombre:")
        out += [f"{folder.name(start / name)}/ {_amount(files)}" for name, files in sorted(inside.items(), key=lambda x: (x[0].startswith("."), x[0].lower()))[:TOP]]
        if len(inside) > TOP:
            out.append(f"Y {len(inside) - TOP} subcarpetas más")
    if loose:
        loose.sort(key=lambda n: not n.lower().startswith(("readme", "leeme", "léeme")))
        out.append(f"\nArchivos sueltos, {len(loose)}:\n" + ", ".join(loose[:HERE]) + (f" y {len(loose) - HERE} más" if len(loose) > HERE else ""))
    return "\n".join(out)


def archivos(carpeta, cambiar=False):
    """Leer los archivos de ``carpeta``. Con ``cambiar``, también crear, editar, mover y borrar, siempre con permiso."""
    folder = Folder(carpeta)

    def ver_carpeta(patron: str = "*", carpeta: str = "") -> str:
        """Lista los archivos, con su tamaño. Incluye las subcarpetas; si hay muchos, las resume y luego se entra en cada una.

        patron: filtra por nombre, por ejemplo *.pdf o *factura*
        carpeta: solo los de esta subcarpeta
        """
        start, wanted = folder.path(carpeta or "."), patron.lower().split("/")[-1] or "*"
        if start.is_file():
            raise ValueError("Es un archivo. Usa leer_archivo")
        found = []
        for p in folder.walk(start):
            if Path(p.name.lower()).match(wanted):
                try:
                    found.append((p, p.stat().st_size))
                except OSError:
                    continue
        if not found:
            return "No hay archivos"
        if len(found) > ALL:
            text = _overview(folder, start, found)
        else:
            text = "\n".join(f"{folder.name(p)} ({size:,} bytes)".replace(",", ".") for p, size in found)
        return text + ("\n\nEsto son solo nombres. Para saber qué contienen, abre los importantes con mirar_archivos o leer_archivo" if len(found) > 3 else "")

    def leer_archivo(archivo: str, desde_linea: int = 1) -> str:
        """Lee un archivo de texto, código, Word, Excel, PowerPoint o PDF.

        archivo: el nombre tal como lo da ver_carpeta
        desde_linea: primera línea, para seguir con uno largo
        """
        path = folder.path(archivo)
        if path.is_dir():
            raise ValueError("Es una carpeta. Usa ver_carpeta")
        lines = text_of(path).splitlines()
        start, size, part = max(1, desde_linea), 0, []
        for line in lines[start - 1 : start - 1 + LINES]:
            size += len(line) + 1
            if size > 7000 and part:
                break
            part.append(line)
        rest = len(lines) - start + 1 - len(part)
        return "\n".join(part) + (f"\n[Quedan {rest} líneas. Sigue con desde_linea={start + len(part)}]" if rest > 0 else "") or "(vacío)"

    def mirar_archivos(archivos: list[str]) -> str:
        """Lee el principio de varios archivos a la vez. Úsala para saber de qué trata una carpeta o elegir cuál leer entero.

        archivos: hasta 8 nombres, con su subcarpeta
        """
        if not archivos:
            raise ValueError("Falta decir qué archivos")
        out = []
        for name in archivos[:8]:
            try:
                path = folder.path(name)
                if path.is_dir():
                    raise ValueError("Es una carpeta. Usa ver_carpeta")
                text = text_of(path).strip()
                part = text if len(text) <= HEAD else text[:HEAD].rsplit("\n" if "\n" in text[HEAD // 2 : HEAD] else " ", 1)[0] + f"\n[Sigue: {len(text)} letras en total]"
                out.append(f"=== {folder.name(path)}\n{part or '(vacío)'}")
            except (ValueError, OSError) as exc:
                out.append(f"=== {name}\nNo se pudo leer: {exc}")
        if len(archivos) > 8:
            out.append(f"[Faltan {len(archivos) - 8}: pídelos en otra llamada]")
        return "\n\n".join(out)

    def buscar_texto(texto: str, patron: str = "*") -> str:
        """Busca un texto dentro de los archivos y da las líneas donde aparece.

        texto: lo que se busca, sin distinguir mayúsculas
        patron: filtra los archivos por nombre, por ejemplo *.md
        """
        out, end, failed = [], time.monotonic() + 30, 0
        for path in folder.walk():
            if not readable(path) or not Path(path.name.lower()).match(patron.lower()) or path.stat().st_size > 20_000_000:
                continue
            if time.monotonic() > end:
                out.append("[Se paró a los 30 segundos. Usa un patrón]")
                break
            try:
                lines = text_of(path).splitlines()
            except (ValueError, OSError):
                failed += 1
                continue
            for i, line in enumerate(lines, 1):
                if (at := line.lower().find(texto.lower())) >= 0:
                    out.append(f"{folder.name(path)}, línea {i}: {line[max(0, at - 120) : at + 180].strip()}")
                    if len(out) == 40:
                        return "\n".join([*out, "Hay más. Busca algo más concreto"])
        note = f"\n[{failed} archivos no se pudieron leer]" if failed else ""
        return ("\n".join(out) or f"No aparece «{texto}»") + note

    reading = [tool(ver_carpeta, ask=False), tool(leer_archivo, ask=False), tool(mirar_archivos, ask=False), tool(buscar_texto, ask=False)]
    if not cambiar:
        return reading

    def escribir_archivo(archivo: str, contenido: str) -> str:
        """Crea un archivo de texto o reemplaza todo su contenido. Para cambiar una parte usa editar_archivo.

        archivo: nombre, con su subcarpeta si hace falta
        contenido: el texto completo
        """
        path = folder.path(archivo, exists=False)
        if path.suffix.lower() in OFFICE:
            raise ValueError("Solo se pueden escribir archivos de texto. Para Office usa ejecutar_python")
        old = path.exists()
        if old:
            folder.keep(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contenido, encoding="utf-8")
        return f"{'Reemplazado' if old else 'Creado'} {folder.name(path)}, {len(contenido)} letras"

    def editar_archivo(archivo: str, buscar: str, reemplazar: str, todas: bool = False) -> str:
        """Cambia una parte de un archivo de texto. Léelo antes para copiar el texto exacto.

        archivo: el nombre
        buscar: el texto exacto que hay ahora, con sus espacios. Debe aparecer una sola vez
        reemplazar: el texto nuevo
        todas: cambia todas las veces que aparezca
        """
        path = folder.path(archivo)
        if not plain(path):
            raise ValueError("Solo se pueden editar archivos de texto")
        raw = path.read_bytes()
        name = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
        try:
            text = raw.decode(name)
        except UnicodeDecodeError:
            name, text = "cp1252", raw.decode("cp1252")
        lines = "\r\n" if "\r\n" in text else "\n"
        text, buscar, reemplazar = (x.replace("\r\n", "\n") for x in (text, buscar, reemplazar))
        count = text.count(buscar) if buscar else 0
        if not count:
            raise ValueError("Ese texto no está en el archivo. Léelo y copia la parte exacta")
        if count > 1 and not todas:
            raise ValueError(f"Ese texto aparece {count} veces. Incluye más líneas alrededor, o usa todas=true")
        new = text.replace(buscar, reemplazar).replace("\n", lines).encode(name)
        folder.keep(path)
        path.write_bytes(new)
        return f"Cambiado {folder.name(path)}, {count} {'vez' if count == 1 else 'veces'}"

    def mover_archivo(archivo: str, destino: str) -> str:
        """Mueve o cambia el nombre de un archivo o una carpeta. No reemplaza lo que ya exista.

        archivo: el nombre actual
        destino: el nombre nuevo completo
        """
        path, to = folder.path(archivo), folder.path(destino, exists=False)
        if path == folder.root:
            raise ValueError("No se puede mover la carpeta principal")
        if to.is_dir() and path.is_file():
            to = to / path.name
        if to.exists():
            raise ValueError(f"Ya existe {folder.name(to)}")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, to)
        return f"Ahora es {folder.name(to)}"

    def borrar_archivo(archivo: str) -> str:
        """Quita un archivo o una carpeta. Queda una copia que el usuario puede recuperar.

        archivo: el nombre
        """
        path = folder.path(archivo)
        if path == folder.root:
            raise ValueError("No se puede borrar la carpeta principal")
        return f"Borrado. La copia está en {folder.keep(path, move=True)}"

    return [*reading, *(tool(f, ask=True) for f in (escribir_archivo, editar_archivo, mover_archivo, borrar_archivo))]


def _column(names):
    out = []
    for i, n in enumerate(names):
        n = re.sub(r"\W+", "_", str(n if n is not None else "").strip()).strip("_") or f"columna_{i + 1}"
        while n.lower() in (x.lower() for x in out):
            n += "_"
        out.append(n)
    return out


def _guess(value):
    if not isinstance(value, str):
        return value if value is None or isinstance(value, (int, float)) else cell(value)
    if re.fullmatch(r"-?(0|[1-9]\d{0,14})", value.strip()):
        return int(value)
    return float(value) if re.fullmatch(r"-?\d{1,15}\.\d+", value.strip()) else value


def _load(db, name, rows):
    rows = iter(rows)
    head = next((r for r in rows if any(v not in (None, "") for v in r)), None)
    if head is None:
        return
    names = _column(head)
    db.execute(f'CREATE TABLE "{name}" ({", ".join(f"{chr(34)}{n}{chr(34)}" for n in names)})')
    filled = ([_guess(v) for v in (*r, *[None] * len(names))[: len(names)]] for r in rows if any(v not in (None, "") for v in r))
    db.executemany(f'INSERT INTO "{name}" VALUES ({",".join("?" * len(names))})', islice(filled, 1_000_000))


def datos(carpeta):
    """Consultar tablas con SQL: bases SQLite, CSV y Excel. Nunca las cambia."""
    folder = Folder(carpeta)
    fine = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}

    def consultar_datos(archivo: str, sql: str = "") -> str:
        """Consulta con SQL un CSV, un Excel o una base SQLite. Úsala para sumar, contar, filtrar u ordenar tablas.

        archivo: el nombre
        sql: una consulta SELECT de SQLite. Sin ella da las tablas, las columnas y un ejemplo: empieza así. La tabla de un CSV se llama como el archivo
        """
        path = folder.path(archivo)
        kind = path.suffix.lower()
        if kind in (".csv", ".tsv", ".xlsx", ".xlsm"):
            db = sqlite3.connect(":memory:")
            if kind.startswith(".x"):
                for title, rows in sheets(path):
                    _load(db, _column([title])[0], rows)
            else:
                text = text_of(path)
                first = text.split("\n", 1)[0]
                mark = "\t" if kind == ".tsv" else max(",;\t|", key=first.count)
                _load(db, _column([path.stem])[0], csv.reader(io.StringIO(text, newline=""), delimiter=mark))
        elif path.read_bytes()[:15] == b"SQLite format 3" if path.is_file() else False:
            db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        else:
            raise ValueError("Solo CSV, Excel y bases SQLite")
        try:
            if not sql.strip():
                out = []
                for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' LIMIT 50").fetchall():
                    quoted = '"' + name.replace('"', '""') + '"'
                    rows = db.execute(f"SELECT * FROM {quoted} LIMIT 1")
                    names = [c[0] for c in rows.description]
                    count = db.execute(f"SELECT count(*) FROM {quoted}").fetchone()[0]
                    out.append(f"Tabla {name}, {count} filas. Columnas: {', '.join(names)}. Ejemplo: {rows.fetchone()}")
                return "\n".join(out) or "No hay tablas"
            end = time.monotonic() + 20
            db.set_authorizer(lambda what, *_: sqlite3.SQLITE_OK if what in fine else sqlite3.SQLITE_DENY)
            db.set_progress_handler(lambda: time.monotonic() > end, 10_000)
            rows = db.execute(sql)
            names, found = [c[0] for c in rows.description or ()], rows.fetchmany(101)
            lines = [" | ".join(names), *(" | ".join(cell(v)[:200] for v in r) for r in found[:100])]
            return "\n".join(lines) + ("\n[Hay más filas. Usa LIMIT, o agrupa]" if len(found) > 100 else "" if found else "\n(sin filas)")
        except (sqlite3.Error, sqlite3.Warning) as exc:
            said = "solo se permiten consultas SELECT" if "not authorized" in str(exc) else exc
            if "no such" in str(exc):
                db.set_authorizer(lambda *_: sqlite3.SQLITE_OK)  # quitarlo con None no vale en Python 3.10
                known = [f"{n} ({', '.join(c[1] for c in db.execute(f'PRAGMA table_info({chr(34)}{n}{chr(34)})'))})" for (n,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 20").fetchall() if '"' not in n]
                said = f"{exc}. Tablas y columnas que hay: {'; '.join(known)}"
            raise ValueError(f"La consulta falló: {said}") from None
        finally:
            db.close()

    return [tool(consultar_datos, ask=False)]
