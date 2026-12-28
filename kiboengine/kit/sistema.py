"""Órdenes de la terminal y programas en Python. Siempre piden permiso: pueden hacer cualquier cosa en el equipo."""

import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from ..tools import tool

# La aplicación se ejecuta con pythonw, que no tiene salida de texto.
PYTHON = str(p) if (p := Path(sys.executable).with_name("python.exe")).is_file() else sys.executable
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|CLAVE", re.I)


def _finish(process):
    """Termina el proceso y los que haya abierto."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()


def _run(command, folder, seconds, shell):
    env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    how = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else dict(start_new_session=True)
    with tempfile.TemporaryFile() as out:  # un archivo, y no una tubería: un proceso que quede abierto no bloquea la lectura
        process = subprocess.Popen(command, shell=shell, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **how)
        try:
            code = process.wait(seconds)
            end = f"Terminó con el código {code}"
        except subprocess.TimeoutExpired:
            end = f"Se detuvo: pasó de {seconds} segundos"
        except BaseException:
            _finish(process)
            raise
        if process.poll() is None:
            _finish(process)
            process.wait(10)
        out.seek(0, 2)
        size = out.tell()
        out.seek(0)
        raw = out.read(200_000)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("oem" if os.name == "nt" else "latin-1", errors="replace")
    if len(text) > 7000:  # el error suele estar al final
        text = f"{text[:2500]}\n[…]\n{text[-4000:]}"
    return f"{end}\n{text.strip() or '(sin salida)'}" + ("\n[Había más salida]" if size > 200_000 else "")


def terminal(carpeta):
    """Ejecutar órdenes y código, con ``carpeta`` como lugar de partida. No están encerradas en ella."""
    root = Path(carpeta).resolve()
    kind = "la consola de Windows (cmd)" if os.name == "nt" else "la terminal de Linux (sh)"

    def ejecutar_comando(orden: str, segundos: int = 60) -> str:
        """Ejecuta una orden y da su salida.

        orden: la orden completa
        segundos: tiempo máximo, hasta 600
        """
        return _run(orden, root, max(1, min(segundos, 600)), True)

    def ejecutar_python(codigo: str, segundos: int = 60) -> str:
        """Ejecuta un programa de Python y da lo que escribe con print. Sirve para analizar datos o hacer cálculos largos.

        codigo: el programa completo
        segundos: tiempo máximo, hasta 600
        """
        with tempfile.TemporaryDirectory() as place:
            path = Path(place) / "programa.py"
            path.write_text(codigo, encoding="utf-8")
            return _run([PYTHON, "-u", str(path)], root, max(1, min(segundos, 600)), False)

    first = tool(ejecutar_comando, ask=True)
    first.card["function"]["description"] = f"Ejecuta una orden en {kind} y da su salida."
    return [first, tool(ejecutar_python, ask=True)]
