"""Construye KiboEngine-VERSION-x86_64.AppImage: un solo archivo para Linux, sin instalar nada.

Requiere mksquashfs y uv (pip install uv). Lleva Python 3.12, las mismas librerías que el instalador de Windows, el motor de
audio y llama.cpp. PyTorch no: la aplicación lo descarga según la tarjeta, en la carpeta del usuario.

    python scripts/build_appimage.py --work /tmp/appimage --llama llama-…-bin-ubuntu-vulkan-x64.tar.gz --runtime runtime-x86_64 --gomp libgomp.so.1

``runtime`` es el arranque oficial de AppImage: https://github.com/AppImage/type2-runtime/releases
"""

import argparse
import email
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from build_installer import ALONE, ROOT, VERSION, WHEELS

LIB = "python/lib/python3.12"
EXTRA = ["sherpa-onnx==2.0.4", "certifi"]
SYSTEMS = ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64"]
USELESS = ["include", "share", "BUILD", "lib/pkgconfig", "lib/python3.12/test", "lib/python3.12/idlelib", "lib/python3.12/tkinter", "lib/python3.12/turtledemo", "lib/python3.12/EXTERNALLY-MANAGED"]  # fmt: skip
START = """#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
unset PYTHONHOME PYTHONPATH PYTHONNOUSERSITE
# Lo que se descarga después, como PyTorch, va a la carpeta del usuario: este archivo es de solo lectura.
export PYTHONUSERBASE="${XDG_DATA_HOME:-$HOME/.local/share}/KiboEngine/python"
mkdir -p "$PYTHONUSERBASE/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1 KIBO_INSTALL="$here"
[ -n "$SSL_CERT_FILE" ] || export SSL_CERT_FILE="$here/python/lib/python3.12/site-packages/certifi/cacert.pem"
case "$1" in
  ""|-h|--help|--home*|--port*|--servidor) set -- app "$@" ;;
esac
# -P: que no cargue nada de la carpeta desde la que se abre
exec "$here/python/bin/python3.12" -P -X utf8 -m kiboengine "$@"
"""
ENTRY = "[Desktop Entry]\nType=Application\nName=KiboEngine\nComment=Modelos de IA en tu propio PC\nExec=AppRun\nIcon=kiboengine\nTerminal=false\nCategories=Utility;Science;\nStartupWMClass=KiboEngine\n"


def run(*args, check=True, **kw):
    subprocess.run([str(a) for a in args], check=check, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--llama", type=Path, required=True, help="El paquete oficial de llama.cpp que indica kiboengine/general.py")
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--gomp", type=Path, required=True, help="libgomp.so.1 de Ubuntu 22.04, para que funcione también en sistemas de ese año")
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    stage, wheels, pythons = work / "AppDir", work / "wheels", work / "python"
    if not pythons.exists():
        run("uv", "python", "install", "3.12", env={**os.environ, "UV_PYTHON_INSTALL_DIR": str(pythons)})
    done, wanted = wheels / "lista.txt", "\n".join([*WHEELS, *EXTRA, *ALONE])
    if not done.exists() or done.read_text(encoding="utf-8") != wanted:
        shutil.rmtree(wheels, ignore_errors=True)
        get = [sys.executable, "-m", "pip", "download", "-q", "--only-binary", ":all:", "--python-version", "3.12", "--implementation", "cp", "-d", wheels, *(x for s in SYSTEMS for x in ("--platform", s))]
        run(*get, *WHEELS, *EXTRA)
        run(*get, "--no-deps", *ALONE)
        done.write_text(wanted, encoding="utf-8")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(next(p for p in pythons.glob("cpython-3.12*") if p.is_dir() and not p.is_symlink()), stage / "python", symlinks=True)
    for name in USELESS:
        path = stage / "python" / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    for pattern in ("lib/libpython*", "lib/libtcl*", "lib/tcl*", "lib/tk*", "lib/itcl*", "lib/thread*", "lib/python3.12/lib-dynload/_tkinter*", "lib/python3.12/config-*"):
        for path in (stage / "python").glob(pattern):
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    site, notices = stage / LIB / "site-packages", ["KiboEngine: licencia Apache 2.0, en LICENSE.txt y NOTICE.txt. Código: https://github.com/kiboki1234/kiboengine\n\nIncluye estos componentes. Sus licencias completas están en la carpeta python.\n"]
    for wheel in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(wheel) as z:
            z.extractall(site)
            for item in z.infolist():  # zipfile no conserva el permiso de ejecución, y ffmpeg lo necesita
                if item.external_attr >> 16 & 0o111 and not item.is_dir():
                    (site / item.filename).chmod(0o755)
            meta = email.message_from_bytes(z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))))
        for data in site.glob("*.data"):
            for part in ("purelib", "platlib"):
                if (data / part).is_dir():
                    shutil.copytree(data / part, site, dirs_exist_ok=True)
            shutil.rmtree(data)
        kind = meta["License-Expression"] or next((c.split(" :: ")[-1] for c in meta.get_all("Classifier", []) if c.startswith("License")), None)
        links = [meta["Home-page"], *(u.split(",", 1)[1].strip() for u in meta.get_all("Project-URL", []))]
        notices.append(f"{meta['Name']} {meta['Version']}: {kind or (meta['License'] or 'ver su carpeta').splitlines()[0]}. {next(filter(None, links), '')}")
    notices += ["llama.cpp: MIT. https://github.com/ggml-org/llama.cpp", "GNU OpenMP (libgomp): GPL 3 con la excepción de las bibliotecas de GCC. https://gcc.gnu.org", "Python 3.12: PSF License. https://www.python.org",
                "FFmpeg, dentro de imageio-ffmpeg, es un programa aparte con licencia GPL. Código: https://ffmpeg.org y https://johnvansickle.com/ffmpeg"]  # fmt: skip
    shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE.txt")
    shutil.copyfile(ROOT / "NOTICE", stage / "NOTICE.txt")
    (stage / "AVISOS.txt").write_text("\n".join(notices), encoding="utf-8")
    shutil.copytree(ROOT / "kiboengine", site / "kiboengine", ignore=shutil.ignore_patterns("__pycache__", "*.dll", "*.exe", "*.lib", "*.pdb", "*-arm64.so", "_llama"))
    (site / "kiboengine/_micro").chmod(0o755)
    sys.path.insert(0, str(ROOT))
    from PIL import Image

    from kiboengine import general

    general.unpack(a.llama, site / "kiboengine/_llama")
    shutil.copyfile(a.gomp, site / "kiboengine/_llama/libgomp.so.1")  # no está en todos los sistemas
    for path in stage.rglob("__pycache__"):
        shutil.rmtree(path)
    run(stage / "python/bin/python3.12", "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash", "-s", stage, stage / LIB, stdout=subprocess.DEVNULL, check=False)
    icon = Image.open(ROOT / "kiboengine/app/web/icono.ico").convert("RGBA").resize((256, 256), Image.LANCZOS)
    icon.save(stage / "kiboengine.png")
    shutil.copyfile(stage / "kiboengine.png", stage / ".DirIcon")
    (stage / "kiboengine.desktop").write_text(ENTRY, encoding="utf-8")
    (stage / "AppRun").write_text(START, encoding="utf-8")
    (stage / "AppRun").chmod(0o755)
    body, out = work / "cuerpo.squashfs", work / f"KiboEngine-{VERSION}-x86_64.AppImage"
    body.unlink(missing_ok=True)
    run("mksquashfs", stage, body, "-root-owned", "-noappend", "-quiet", "-no-progress", "-comp", "zstd", "-Xcompression-level", "19", "-b", "256K", "-mkfs-time", "0")
    with out.open("wb") as f:
        for part in (a.runtime, body):
            with part.open("rb") as source:
                shutil.copyfileobj(source, f)
    out.chmod(0o755)
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
