"""Compila kiboengine/swarm.cpp para Windows y Linux x86-64 con AVX2, y para Linux ARM de 64 bits.

Requiere: pip install ziglang. Para ARM (Raspberry Pi, teléfonos con Linux) hace falta además SIMDe:
    git clone --depth 1 https://github.com/simd-everywhere/simde-no-tests simde
    python scripts/build_swarm.py --simde CARPETA_QUE_CONTIENE_simde
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "kiboengine"

for target, name in (("x86_64-windows-gnu", "_swarm.dll"), ("x86_64-linux-gnu.2.17", "_swarm.so")):
    cmd = [sys.executable, "-m", "ziglang", "c++", "-target", target, "-O3", "-mcpu=haswell"]
    cmd += ["-shared", "-fno-exceptions", "-fno-rtti", "-s", "-o", str(HERE / name), str(HERE / "swarm.cpp")]
    subprocess.run(cmd, check=True)
    print(name, (HERE / name).stat().st_size)

for target, name, more in (("x86_64-windows-gnu", "_micro.exe", ["-lpsapi"]), ("x86_64-linux-musl", "_micro", ["-static"])):
    cmd = [sys.executable, "-m", "ziglang", "cc", "-target", target, "-std=gnu11", "-O3", "-mcpu=haswell", "-ffp-contract=off", "-s"]
    cmd += ["-o", str(HERE / name), *(str(HERE.parent / "micro" / f) for f in ("main.c", "kibo_micro.c")), "-lm", *more]
    subprocess.run(cmd, check=True)
    print(name, (HERE / name).stat().st_size)

p = argparse.ArgumentParser()
p.add_argument("--simde", type=Path)
simde = p.parse_args().simde
if simde:
    name = "_swarm-arm64.so"
    cmd = [sys.executable, "-m", "ziglang", "c++", "-target", "aarch64-linux-gnu.2.17", "-O3", "-ffp-contract=off", f"-I{simde}"]
    cmd += ["-shared", "-fno-exceptions", "-fno-rtti", "-s", "-o", str(HERE / name), str(HERE / "swarm.cpp")]
    subprocess.run(cmd, check=True)
    print(name, (HERE / name).stat().st_size)
