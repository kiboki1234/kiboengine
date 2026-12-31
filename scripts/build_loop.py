"""Compila el bucle de escritura (rust/) para Windows, Linux y Linux ARM.

Necesita Rust 1.80 o posterior con las tres bibliotecas estándar, y ``pip install ziglang cargo-zigbuild``. Sin rustup, conda-forge
tiene los paquetes ``rust``, ``rust-std-x86_64-pc-windows-gnu`` y ``rust-std-aarch64-unknown-linux-gnu``.
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for target, made, name in (
    ("x86_64-pc-windows-gnu", "kibo_bucle.dll", "_bucle.dll"),
    ("x86_64-unknown-linux-gnu.2.17", "libkibo_bucle.so", "_bucle.so"),
    ("aarch64-unknown-linux-gnu.2.17", "libkibo_bucle.so", "_bucle-arm64.so"),
):
    subprocess.run(["cargo", "zigbuild", "--release", "--locked", "--target", target], cwd=ROOT / "rust", check=True)
    shutil.copyfile(ROOT / "rust/target" / target.split(".")[0] / "release" / made, ROOT / "kiboengine" / name)
    print(name, (ROOT / "kiboengine" / name).stat().st_size)
