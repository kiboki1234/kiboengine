"""GB/s del producto MXFP4 del motor frente a la lectura pura de la memoria, en Linux y con un token.

    python scripts/benchmark_core.py [biblioteca.so] [--out medida.json]

Sirve para comparar dos versiones de ``_swarm.so``. Si las dos cifras se acercan, el límite es la memoria.
"""

import argparse
import ctypes
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

P, N = ctypes.c_void_p, ctypes.c_ssize_t
HIDDEN = 2880  # dimensiones de un experto de gpt-oss
ROWS, GROUPS = 2 * HIDDEN, HIDDEN // 32
SIZE = ROWS * GROUPS * 17
READ = """#include <immintrin.h>
#include <stddef.h>
float all(const float* p, ptrdiff_t n) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (ptrdiff_t i = 0; i + 32 <= n; i += 32) {
        a = _mm256_xor_si256(a, _mm256_load_si256((void*)(p + i)));
        b = _mm256_xor_si256(b, _mm256_load_si256((void*)(p + i + 8)));
        c = _mm256_xor_si256(c, _mm256_load_si256((void*)(p + i + 16)));
        d = _mm256_xor_si256(d, _mm256_load_si256((void*)(p + i + 24)));
    }
    return (float)_mm256_extract_epi32(_mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d)), 0);
}
"""


def aligned(count, kind=np.uint8):
    raw = np.empty(count * np.dtype(kind).itemsize + 64, np.uint8)
    at = -raw.ctypes.data % 64
    return raw[at : at + count * np.dtype(kind).itemsize].view(kind)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("library", nargs="?", default=str(Path(__file__).resolve().parents[1] / "kiboengine/_swarm.so"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    core = ctypes.CDLL(str(Path(a.library).resolve()))
    core.kibo_mxfp4.argtypes, core.kibo_mxfp4.restype = (P, N, P, P, P, N, N, P), None
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "r.c").write_text(READ)
        subprocess.run(["gcc", "-O3", "-mavx2", "-shared", "-fPIC", f"{tmp}/r.c", "-o", f"{tmp}/r.so"], check=True)
        memory = ctypes.CDLL(f"{tmp}/r.so")
    memory.all.argtypes, memory.all.restype = (P, N), ctypes.c_float
    rng, experts = np.random.default_rng(0), []
    for _ in range(int(1e9 / SIZE)):  # 1 GB: no cabe en la caché del procesador
        blocks, scales = aligned(SIZE // 17 * 16), aligned(SIZE // 17)
        blocks[:], scales[:] = rng.integers(0, 256, blocks.size), rng.integers(120, 130, scales.size)
        experts.append((blocks, scales))

    def run(threads, work, seconds=2.0):
        over, done, gate = threading.Event(), [0] * threads, threading.Barrier(threads + 1)

        def go(t):
            x, bias, y, i = np.full(HIDDEN, 0.5, np.float32), np.zeros(ROWS, np.float32), np.zeros(ROWS, np.float32), t * len(experts) // threads
            gate.wait()
            while not over.is_set():
                b, s = experts[i % len(experts)]
                i += 1
                if work == "nucleo":
                    core.kibo_mxfp4(x.ctypes.data, 1, b.ctypes.data, s.ctypes.data, bias.ctypes.data, ROWS, GROUPS, y.ctypes.data)
                else:
                    memory.all(b.ctypes.data, b.size // 4)
                done[t] += SIZE

        pool = [threading.Thread(target=go, args=(t,)) for t in range(threads)]
        for t in pool:
            t.start()
        gate.wait()
        begin = time.perf_counter()
        time.sleep(seconds)
        over.set()
        for t in pool:
            t.join()
        return sum(done) / (time.perf_counter() - begin) / 1e9

    out = [dict(rep=rep, threads=t, work=w, gb_s=round(run(t, w), 2)) for rep in range(3) for t in (1, 2, 3, 4) for w in ("nucleo", "memoria")]
    for t in (1, 2, 3, 4):
        print(t, "hilos:", ", ".join(f"{w} {np.median([o['gb_s'] for o in out if (o['threads'], o['work']) == (t, w)]):.1f} GB/s" for w in ("nucleo", "memoria")))
    if a.out:
        a.out.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
