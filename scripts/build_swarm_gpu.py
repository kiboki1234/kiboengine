"""Compila kiboengine/swarm_gpu.c a PTX. Requiere clang con destino NVPTX. No requiere CUDA."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "kiboengine"
cmd = ["clang", "--target=nvptx64-nvidia-cuda", "-march=sm_60", "-Xclang", "-target-feature", "-Xclang", "+ptx63"]
cmd += ["-O3", "-ffp-contract=off", "-nogpulib", "-nostdinc", "-S"]
subprocess.run([*cmd, "-o", str(HERE / "_swarm.ptx"), str(HERE / "swarm_gpu.c")], check=True)

# Núcleos tensoriales (sm_80+, serie RTX 20 en adelante): van en su propio módulo, que solo se carga en esas tarjetas.
cmd2 = ["clang", "--target=nvptx64-nvidia-cuda", "-march=sm_80", "-Xclang", "-target-feature", "-Xclang", "+ptx70"]
cmd2 += ["-O3", "-ffp-contract=off", "-nogpulib", "-nostdinc", "-S"]
subprocess.run([*cmd2, "-o", str(HERE / "_tensor.ptx"), str(HERE / "tensor_gpu.c")], check=True)
