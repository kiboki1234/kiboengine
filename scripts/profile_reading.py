"""Qué frena la lectura en esta tarjeta: mide por separado los envíos y cada cálculo. Tarda menos de un minuto.

    python scripts/profile_reading.py --output artifacts/lectura/tarjeta.json
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kiboengine import reading  # noqa: E402
from kiboengine.swarm_gpu import Gpu  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path)
    p.add_argument("--library")
    a = p.parse_args()
    h = i = 2880
    sizes = [i * h, i * h // 16, h * i // 2, h * i // 32]
    g = Gpu(sizes, h, i, 4, None, extras=(8 * i, 4 * h), dense=2 * 4096 * h, dense_rows=4096, limit_mib=64, desk=reading.DESK, library=a.library, native=None)
    out, r = {}, np.random.default_rng(0)

    def timed(name, work, amount, unit, sync=True, times=12):
        def run():
            small = np.empty(1, np.float32)
            work()
            g.download(small, g.outs)
            marks = []
            for _ in range(times):
                start = time.perf_counter()
                work()
                if sync:
                    g.download(small, g.outs)
                marks.append(time.perf_counter() - start)
            return float(np.median(marks))

        seconds = g.submit(run).result()
        out[name] = dict(ms=round(1000 * seconds, 3), ritmo=round(amount / seconds / 1e9, 2), unidad=unit)
        print(f"{name:28} {out[name]['ms']:9.3f} ms  {out[name]['ritmo']:9.1f} {unit}", flush=True)

    try:
        flat = np.zeros(8 * 2**20, np.uint8)
        x = r.standard_normal((256, h)).astype(np.float32)
        timed("enviar 8 MB", lambda: g.upload(g.staging, flat), flat.nbytes, "GB/s")
        back = np.empty(4 * 256 * h, np.uint8)
        timed("traer 3 MB", lambda: g.download(back, g.outs), back.nbytes, "GB/s", False)
        g.submit(g.upload, g.xs, x).result()
        for n in (32, 128, 256):
            for kind, name in ((0, "MXFP4"), (1, "BF16"), (2, "Q4_0")):
                timed(f"{name}, {n} tokens", lambda k=kind, n=n: g.tile(k, g.xs, g.staging if k != 1 else g.matrix, g.outs, h, h, n, g.staging + h * i // 2), 2 * h * h * n, "GFLOP/s")
        each, d = 8, 64
        for seen in (1024, 4096):
            queries, desk = 128 * each, g.desk
            keys, scores = desk + 4 * queries * d, desk + 2 * 4 * queries * d + 4 * seen * d
            spare = keys + 4 * seen * d
            numbers = lambda q=queries, s=seen: (q, s, s, d, each)  # noqa: E731
            timed(f"comparar con {seen}", lambda: g.block("match", 256 * -(-queries // 32) * -(-seen // 64), (desk, keys, scores), (*numbers(), seen - 128, 0, 128, 0)), 2 * queries * seen * d, "GFLOP/s")
            timed(f"exponenciales de {seen}", lambda: g.block("weigh", 256 * -(-queries // 32), (scores, desk, spare), (queries, seen, each, seen - 128, 0, 0, __import__("ctypes").c_float(0.125))), queries * seen, "G/s")
            timed(f"mezclar {seen}", lambda: g.block("mingle", 256 * -(-queries // 128), (scores, spare, keys, desk), (*numbers(), seen - 128, 0, 0)), 2 * queries * seen * d, "GFLOP/s")
        g.submit(lambda: [g.tile(1, g.xs, g.matrix, g.outs, h, h, 256) for _ in range(300)])
        try:  # a qué velocidad trabaja con carga
            time.sleep(0.5)
            query = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu", "--format=csv,noheader"]
            out["reloj"] = subprocess.run(query, capture_output=True, text=True, timeout=8).stdout.strip()
            print("Reloj, máximo, consumo y temperatura:", out["reloj"], flush=True)
        except (OSError, subprocess.SubprocessError):
            pass
    finally:
        g.close()
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
