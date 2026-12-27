"""Compila kiboengine/swarm_gpu.c a PTX. Requiere clang con destino NVPTX. No requiere CUDA."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "kiboengine"
cmd = ["clang", "--target=nvptx64-nvidia-cuda", "-march=sm_60", "-Xclang", "-target-feature", "-Xclang", "+ptx63"]
cmd += ["-O3", "-ffp-contract=off", "-nogpulib", "-nostdinc", "-S"]
subprocess.run([*cmd, "-o", str(HERE / "_swarm.ptx"), str(HERE / "swarm_gpu.c")], check=True)
