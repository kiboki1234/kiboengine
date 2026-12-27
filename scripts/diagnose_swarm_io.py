"""Velocidad real del SSD y de la GPU con el patrón de Enjambre, para saber qué limita."""

import argparse
import json
import mmap
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kiboengine.core.native import MIB, native  # noqa: E402
from kiboengine.core.store import Checkpoint  # noqa: E402
from kiboengine.swarm_gpu import Gpu, GpuError  # noqa: E402


def rate(root, *, threads, chunk, seconds, order="random", fresh=False, every=None):
    """GB/s leyendo trozos alineados de los archivos del modelo."""
    files = Checkpoint(root)
    paths = sorted({v[0] for v in files.info.values()})
    room = {p: p.stat().st_size // chunk - 1 for p in paths}
    paths = [p for p in paths if room[p] > 0]
    done, stop, lock = [0], time.perf_counter() + seconds, threading.Lock()
    turn = [0]

    def work(seed):
        rng = random.Random(seed)
        buf = memoryview(mmap.mmap(-1, chunk + 4096))
        while time.perf_counter() < stop:
            if fresh:
                buf = memoryview(mmap.mmap(-1, chunk + 4096))
            if order == "random":
                path = rng.choice(paths)
                index = rng.randrange(room[path])
            else:
                with lock:
                    path, index = paths[-1], turn[0] % room[paths[-1]]
                    turn[0] += 1
            files.read(path, index * chunk, chunk, buf)
            with lock:
                done[0] += chunk

    start = time.perf_counter()
    pool = [threading.Thread(target=work, args=(j,)) for j in range(threads)]
    for t in pool:
        t.start()
    parts, last = [], 0
    while every and time.perf_counter() < stop:
        time.sleep(every)
        parts.append(round((done[0] - last) / every / 1e9, 2))
        last = done[0]
    for t in pool:
        t.join()
    speed = round(done[0] / (time.perf_counter() - start) / 1e9, 2)
    files.close()
    return (speed, parts) if every else speed


class Busy:
    """Hilos que calculan expertos sin parar, como durante la generación."""

    def __init__(self, threads):
        lib, self.stop = native(), False
        rng = np.random.default_rng(0)
        blocks = rng.integers(0, 256, 5760 * 1440, np.uint8)
        scales = np.full(5760 * 90, 120, np.uint8)
        x, bias = rng.standard_normal(2880).astype(np.float32), np.zeros(5760, np.float32)
        self.count = 0

        def work():
            y = np.empty(5760, np.float32)
            while not self.stop:
                lib.kibo_mxfp4(
                    x.ctypes.data, 1, blocks.ctypes.data, scales.ctypes.data, bias.ctypes.data, 5760, 90, y.ctypes.data
                )
                self.count += 1

        self.pool = [threading.Thread(target=work) for _ in range(threads)]

    def __enter__(self):
        self.start = time.perf_counter()
        for t in self.pool:
            t.start()
        return self

    def __exit__(self, *exc):
        self.stop = True
        for t in self.pool:
            t.join()
        self.rate = round(self.count * 5760 * 1530 / (time.perf_counter() - self.start) / 1e9, 1)


def gpu_speed():
    h = i = 2880
    sizes = [2 * i * h // 2, 2 * i * h // 32, h * i // 2, h * i // 32]
    try:
        gpu = Gpu(sizes, h, i, 4, lambda wide: wide[:, ::2].copy(), extras=(8 * i, 4 * h), limit_mib=128)
    except GpuError as exc:
        return str(exc)
    parts = [np.ones(n, np.uint8) for n in sizes] + [np.zeros(n, np.float32) for n in (2 * i, h)]
    x, out = np.ones((1, h), np.float32), {}

    def timed(times, f, *a):
        f(*a)
        t = time.perf_counter()
        for _ in range(times):
            f(*a)
        return round((time.perf_counter() - t) / times * 1000, 2)

    try:
        slots = [gpu.slots[j % len(gpu.slots)] for j in range(4)]
        out["copiar_experto_ms"] = gpu.submit(timed, 20, gpu.store, slots[0], parts).result()
        for n in (1, 2, 4):
            out[f"calcular_{n}_ms"] = gpu.submit(timed, 50, gpu.compute, slots[:n], x).result()
    finally:
        gpu.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--other", type=Path, help="Otro modelo, para comparar archivos")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=4)
    p.add_argument("--quick", action="store_true", help="Solo el efecto de asignar los archivos")
    p.add_argument("--long", type=float, default=40)
    a = p.parse_args()
    result, s = {}, a.seconds

    def show(name, value):
        result[name] = value
        print(f"{name}: {value}", flush=True)
        a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")

    show("gpu", gpu_speed())
    for threads in (1, 4) if a.quick else (1, 2, 4, 8, 16):
        show(f"azar 2 MiB, {threads} hilos", rate(a.model, threads=threads, chunk=2 * MIB, seconds=s))
    maps = []
    for path in {v[0] for v in Checkpoint(a.model).info.values()}:
        with path.open("rb") as f:
            maps.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            maps[-1][:: 64 * MIB]
    show("azar 2 MiB, 4 hilos, archivos asignados (mmap)", rate(a.model, threads=4, chunk=2 * MIB, seconds=s))
    for m in maps:
        m.close()
    show("azar 2 MiB, 4 hilos, tras cerrarlos", rate(a.model, threads=4, chunk=2 * MIB, seconds=s))
    if a.quick:
        return
    for chunk in (MIB // 2, MIB, 4 * MIB, 8 * MIB):
        show(f"azar {chunk / MIB:g} MiB, 4 hilos", rate(a.model, threads=4, chunk=chunk, seconds=s))
    show("seguido 2 MiB, 4 hilos", rate(a.model, threads=4, chunk=2 * MIB, seconds=s, order="line"))
    show("memoria nueva, 4 hilos", rate(a.model, threads=4, chunk=2 * MIB, seconds=s, fresh=True))
    if a.other and a.other.is_dir():
        show("otro modelo, 4 hilos", rate(a.other, threads=4, chunk=2 * MIB, seconds=s))
    for cores in (4, 8):
        with Busy(cores) as busy:
            speed = rate(a.model, threads=4, chunk=2 * MIB, seconds=s)
        show(f"con {cores} hilos calculando", dict(disco=speed, calculo_gb_s=busy.rate))
    with Busy(8) as busy:
        time.sleep(s)
    show("calculo sin disco, 8 hilos", busy.rate)
    show("sostenido, 8 hilos", rate(a.model, threads=8, chunk=2 * MIB, seconds=a.long, every=5))
    show("al terminar, 4 hilos", rate(a.model, threads=4, chunk=2 * MIB, seconds=s))


if __name__ == "__main__":
    main()
