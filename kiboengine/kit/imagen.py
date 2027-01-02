"""Leer fotos, capturas y PDF escaneados con Unlimited-OCR. Trabaja en un proceso aparte: al acabar devuelve toda su memoria."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..mirar import Picture
from ..tools import tool
from .carpeta import Folder

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
SECONDS = 600  # lo más que puede tardar una página
SHOWN = 7000  # letras por respuesta, como en leer_archivo


def _python():
    exe = Path(sys.executable)
    plain = exe.with_stem("python")
    return str(plain if exe.stem.lower() == "pythonw" and plain.exists() else exe)


def _read(model, path, page, detail, stopped):
    """Lanza el lector y espera. ``stopped()``: si el usuario detuvo la tarea."""
    args = [_python(), *(["-P"] if getattr(sys.flags, "safe_path", False) else []), "-X", "utf8", "-m", "kiboengine.ocr", str(model), str(path), "--json", "--pagina", str(page), "--segundos", str(SECONDS - 60)]
    hidden = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}
    package = str(Path(__file__).parents[2])  # el mismo KiboEngine, esté donde esté
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))}
    process = subprocess.Popen(args + ["--detalle"] * detail, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, **hidden)
    end = time.monotonic() + SECONDS
    try:
        while True:
            if stopped and stopped():
                raise ValueError("La lectura se detuvo")
            try:
                out, _ = process.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() > end:
                    raise ValueError("La página tardó demasiado") from None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    try:
        data = json.loads(out.decode("utf-8").strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError("El lector se cerró. Puede faltar memoria: cierra otros programas") from None
    if data.get("error"):
        raise ValueError(data["error"])
    return data


def vista(carpeta):
    """Ver las imágenes de ``carpeta``, con un modelo que las admita (``engine.accepts_images``)."""
    folder = Folder(carpeta)

    def ver_imagen(archivo: str) -> str:
        """Mira una foto, un dibujo o una captura: qué aparece, colores, gráficos o texto corto.

        archivo: el nombre tal como lo da ver_carpeta
        """
        path = folder.path(archivo)
        if path.suffix.lower() not in IMAGES or not path.is_file():
            raise ValueError("Solo mira imágenes. Para otros archivos usa leer_archivo")
        return Picture(path, f"La imagen {folder.name(path)} está en el mensaje siguiente")

    return [tool(ver_imagen, ask=False)]


def lector(carpeta, modelo, detenida=None):
    """Leer el texto de imágenes y PDF escaneados de ``carpeta``. ``modelo``: la carpeta de Unlimited-OCR."""
    folder, known = Folder(carpeta), {}

    def leer_imagen(archivo: str, pagina: int = 1, detalle: bool = False, desde_letra: int = 0) -> str:
        """Lee el texto de una foto, una captura o un PDF escaneado, una página cada vez. Tarda cerca de un minuto.

        archivo: el nombre tal como lo da ver_carpeta
        pagina: qué página del PDF
        detalle: solo si la letra es muy pequeña y no se leyó bien. Tarda el doble
        desde_letra: para seguir con una página muy larga
        """
        path = folder.path(archivo)
        if path.suffix.lower() not in IMAGES | {".pdf"} or not path.is_file():
            raise ValueError("Solo lee imágenes y PDF. Para otros usa leer_archivo")
        facts = path.stat()
        key = path, facts.st_mtime_ns, facts.st_size, pagina, detalle
        if key not in known:
            known[key] = _read(modelo, path, pagina, detalle, detenida)
        data = known[key]
        text, start = data["text"], max(0, desde_letra)
        part = text[start : start + SHOWN]
        notes = []
        if data["pages"] > 1:
            notes.append(f"Página {pagina} de {data['pages']}")
        if start + len(part) < len(text):
            notes.append(f"Sigue con desde_letra={start + len(part)}")
        elif data["cut"]:
            notes.append("La página era muy larga y se cortó aquí")
        notes.append("Texto leído de una imagen: puede tener errores. Comprueba las cifras importantes")
        return (part or "(no se vio texto)") + f"\n[{'. '.join(notes)}]"

    return [tool(leer_imagen, ask=False)]
