"""PyTorch, solo si hace falta y en la versión de cada tarjeta.

Conversar con modelos de expertos no lo necesita. Las imágenes, el vídeo, el 3D y los modelos densos sí. Ocupa varios
GB y depende de la tarjeta, así que no viaja en el instalador: se descarga de su página oficial.
"""

import importlib.metadata
import os
import re
import shutil
import site
import subprocess
import threading
from pathlib import Path

from .jobs import finish, python
from .library import folder_bytes

OFFICIAL = "https://download.pytorch.org/whl/"
DRIVERS = "https://www.nvidia.com/es-la/drivers/"
NEEDED = ("universal", "video-grande", "video-imagen", "imagen", "3d")


def choose(gpu):
    """(versión, origen, GB que se descargan, GB que ocupa) para esta tarjeta."""
    if gpu is None or gpu["total"] < 1.9:
        if os.name != "nt":  # en Linux, el de PyPI trae CUDA aunque no haya tarjeta
            return "2.6.0+cpu", OFFICIAL + "cpu", 0.2, 0.8
        return "2.6.0", None, 0.2, 0.8  # solo procesador, de PyPI
    if re.search(r"\b50\d0\b", gpu["name"]):  # arquitectura Blackwell
        return "2.7.1+cu128", OFFICIAL + "cu128", 3.3, 6.0
    return "2.6.0+cu124", OFFICIAL + "cu124", 2.5, 4.7


def driver(gpu, card=None):
    """Aviso si hay una tarjeta NVIDIA y su controlador falta o es más antiguo que el que acompaña a su CUDA."""
    if gpu is None:
        if not card:
            return None
        return dict(level="falta", title="Tienes una tarjeta NVIDIA, pero no se puede usar", link=DRIVERS,
                    text="Falta su controlador o no responde. Instálalo desde la página de NVIDIA y reinicia el PC. Hasta entonces se usará el procesador y no se podrán crear imágenes ni vídeos.")  # fmt: skip
    have = tuple(int(n) for n in re.findall(r"\d+", gpu.get("driver") or "")[:2])
    new = "+cu128" in choose(gpu)[0]
    least = ((572, 61) if new else (551, 61)) if os.name == "nt" else ((570, 26) if new else (550, 54))
    if not have or have >= least or gpu["total"] < 1.9:
        return None
    return dict(level="antiguo", title="El controlador de tu tarjeta NVIDIA es antiguo", link=DRIVERS,
                text=f"Tienes la versión {gpu['driver']} y se recomienda la {least[0]}.{least[1]} o posterior. Actualízalo si el vídeo o el 3D fallan.")  # fmt: skip


def installed():
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def target():
    """Carpeta donde pip instala. El AppImage es de solo lectura: ahí se usa la del usuario, que prepara al arrancar."""
    own = Path(os.__file__).parent / "site-packages"
    return own if os.access(own, os.W_OK) else Path(site.getusersitepackages())


class Graphics:
    def __init__(self, home, log):
        self.temp, self.log = Path(home) / ".componente", log
        self.process, self.error, self.halt = None, None, False
        self.version = installed()

    def view(self, gpu):
        wanted, _, download, room = choose(gpu)
        fits = self.version and ("+cu" in self.version or "+cu" not in wanted)
        busy = self.process is not None
        return dict(
            version=self.version, ready=bool(self.version), better=bool(self.version and not fits), installing=busy, error=self.error,
            download_gb=download, room_gb=room, got_gb=round(folder_bytes(self.temp) / 1e9, 1) if busy and self.temp.exists() else 0,
        )  # fmt: skip

    def install(self, gpu):
        if self.process:
            raise ValueError("El componente ya se está instalando")
        wanted, source, download, room = choose(gpu)
        need, free = download + room + 2, shutil.disk_usage(target()).free / 1e9
        if free < need:
            raise ValueError(f"Hacen falta {need:.0f} GB libres en el disco donde está instalado KiboEngine, y quedan {free:.0f}")
        shutil.rmtree(self.temp, ignore_errors=True)
        self.temp.mkdir()
        args = ["pip", "install", "--no-input", "--disable-pip-version-check", "--no-cache-dir", "--upgrade", f"torch=={wanted}"]
        args += ["--index-url", source] if source else []
        env = {**os.environ, "TMP": str(self.temp), "TEMP": str(self.temp), "TMPDIR": str(self.temp)}
        self.error, self.halt = None, False
        self.process = python(*args, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        threading.Thread(target=self.follow, args=(self.process,), daemon=True).start()

    def follow(self, process):
        code = process.wait()
        importlib.invalidate_caches()
        self.version = installed()
        shutil.rmtree(self.temp, ignore_errors=True)
        if not self.halt and (code or not self.version):
            self.error = "No se pudo instalar el componente. Comprueba la conexión y vuelve a intentarlo"
        self.process = None

    def stop(self):
        self.halt = True
        finish(self.process)

    def demand(self, mode):
        if mode in NEEDED and not self.version:
            raise ValueError("Falta el componente de vídeo y 3D. Instálalo en Este PC")
