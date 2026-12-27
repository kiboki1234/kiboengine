"""Prepara el índice de KiboMicro para un modelo gpt-oss. No copia ni cambia pesos.

    python scripts/micro_index.py models/gpt-oss-20b salida.kibo [--context 1024]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kiboengine.micro_index import build  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path)
    p.add_argument("out")
    p.add_argument("--context", type=int, default=1024)
    a = p.parse_args()
    print(build(a.model, a.out, a.context), "bytes")
