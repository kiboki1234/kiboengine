"""Construye KiboEngine-Instalador.exe desde Linux.

Requiere makensis, micromamba y pip install ziglang. Incluye Python 3.12 para Windows y todas las
librerías menos PyTorch, que la aplicación descarga según la tarjeta de cada PC.

    python scripts/build_installer.py --work /tmp/instalador --micromamba ./micromamba
"""

import argparse
import email
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
HERE = ROOT / "scripts" / "instalador"
VERSION = "0.36.1"
WHEELS = [
    "numpy==2.2.6", "psutil==7.2.2", "tokenizers==0.22.2", "jinja2", "huggingface_hub==1.9.0", "hf_xet", "pillow",
    "safetensors", "transformers==5.5.0", "diffusers==0.37.1", "ftfy", "imageio==2.37.3", "imageio-ffmpeg==0.6.0",
    "pip", "zstandard==0.25.0", "sentencepiece==0.2.1", "protobuf", "colorama", "pypdf", "pypdfium2", "openpyxl",
    "sympy==1.13.1", "networkx", "setuptools", "fsspec", "filelock", "typing_extensions",  # las que pide PyTorch
]  # fmt: skip
ALONE = ["accelerate==1.13.0"]  # sin dependencias: pediría PyTorch
USELESS = ["lib", "conda-meta", "include", "libs", "Tools", "Library/include", "Library/share", "Library/lib", "Library/cmake", "tcl", "Lib/test", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "share", "man"]  # fmt: skip


def run(*args, **kw):
    subprocess.run([str(a) for a in args], check=True, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--micromamba", required=True)
    p.add_argument("--llama", type=Path, required=True, help="El paquete oficial de llama.cpp que indica kiboengine/general.py")
    a = p.parse_args()
    work, stage = a.work.resolve(), a.work.resolve() / "stage"
    base, wheels = work / "python", work / "wheels"
    env = {**os.environ, "MAMBA_ROOT_PREFIX": str(work / "mm")}
    if not base.exists():
        run(a.micromamba, "create", "-y", "-q", "-p", base, "--platform", "win-64", "-c", "conda-forge", "--override-channels", "python=3.12", "pip", env=env)
    get = [sys.executable, "-m", "pip", "download", "-q", "--only-binary", ":all:", "--platform", "win_amd64", "--python-version", "3.12", "--implementation", "cp", "-d", wheels]
    done = wheels / "lista.txt"  # si cambia la lista de paquetes, se descargan otra vez
    wanted = "\n".join([*WHEELS, *ALONE])
    if not done.exists() or done.read_text(encoding="utf-8") != wanted:
        run(*get, *WHEELS)
        run(*get, "--no-deps", *ALONE)
        done.write_text(wanted, encoding="utf-8")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(base, stage / "python")
    for name in USELESS:
        shutil.rmtree(stage / "python" / name, ignore_errors=True)
    for path in [*(stage / "python").rglob("*.pdb"), *(stage / "python").rglob("__pycache__")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    site = stage / "python" / "Lib" / "site-packages"
    notices = ["KiboEngine: licencia Apache 2.0, en LICENSE.txt y NOTICE.txt. Código: https://github.com/kiboki1234/kiboengine\n\nKiboEngine incluye estos componentes. Sus licencias completas están en la carpeta python.\n"]
    for wheel in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(wheel) as z:
            z.extractall(site)
            meta = email.message_from_bytes(z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))))
        for data in site.glob("*.data"):  # carpetas especiales de los paquetes
            for part in ("purelib", "platlib"):
                if (data / part).is_dir():
                    shutil.copytree(data / part, site, dirs_exist_ok=True)
            shutil.rmtree(data)
        kind = meta["License-Expression"] or next((c.split(" :: ")[-1] for c in meta.get_all("Classifier", []) if c.startswith("License")), None)
        links = [meta["Home-page"], *(u.split(",", 1)[1].strip() for u in meta.get_all("Project-URL", []))]
        notices.append(f"{meta['Name']} {meta['Version']}: {kind or (meta['License'] or 'ver su carpeta').splitlines()[0]}. {next(filter(None, links), '')}")
    notices.append("llama.cpp: MIT. https://github.com/ggml-org/llama.cpp. Su licencia, en python/Lib/site-packages/kiboengine/_llama")
    notices.append("\nPython 3.12: PSF License. https://www.python.org")
    notices.append("FFmpeg, dentro de imageio-ffmpeg, es un programa aparte con licencia GPL. Código: https://ffmpeg.org y https://www.gyan.dev/ffmpeg/builds")
    shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE.txt")
    shutil.copyfile(ROOT / "NOTICE", stage / "NOTICE.txt")
    # No se incluyen modelos: cada uno se descarga con su propia licencia.
    (stage / "AVISOS.txt").write_text("\n".join(notices), encoding="utf-8-sig")
    shutil.copytree(ROOT / "kiboengine", site / "kiboengine", ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.lib", "_micro", "*.pdb", "_llama"))
    sys.path.insert(0, str(ROOT))
    from kiboengine import general

    linux, (package, digest, _) = general.PACKAGE, general.SYSTEMS["nt"]  # se construye en Linux para Windows
    general.PROGRAM, general.DIGEST, general.OFFICIAL = "llama-server.exe", digest, general.OFFICIAL.replace(linux, package)
    general.unpack(a.llama, site / "kiboengine" / "_llama")
    icon = ROOT / "kiboengine" / "app" / "web" / "icono.ico"
    shutil.copyfile(icon, stage / f"icono-{VERSION}.ico")
    build = work / "exe"
    shutil.rmtree(build, ignore_errors=True)
    shutil.copytree(HERE, build)
    shutil.copyfile(icon, build / "icono.ico")
    run(sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-Os", "-municode", "-Wl,--subsystem,windows", "lanzador.c", "lanzador.rc", "-lgdi32", "-o", stage / "KiboEngine.exe", cwd=build)
    for extra in stage.glob("*.pdb"):
        extra.unlink()
    size = sum(f.stat().st_size for f in stage.rglob("*") if f.is_file()) // 1024
    out = work / f"KiboEngine-Instalador-{VERSION}.exe"
    run("makensis", "-V2", "-INPUTCHARSET", "UTF8", f"-DSTAGE={stage}", f"-DOUT={out}", f"-DVERSION={VERSION}", f"-DKB={size}", HERE / "kiboengine.nsi")
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB, instalado {size / 1e3:.0f} MB")


if __name__ == "__main__":
    main()
