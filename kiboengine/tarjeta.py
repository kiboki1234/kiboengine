"""Mide la tarjeta NVIDIA: a qué velocidad recibe y devuelve datos, y cuánto multiplica. Se ejecuta aparte, por si el controlador falla.

    python -m kiboengine.tarjeta      escribe una línea de JSON, o {"error": "..."}
"""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MIB = 2**20
ROWS, COLS, TOKENS = 1024, 2048, 128


class Silent(Exception):
    """La tarjeta no está o no respondió."""


def check(library=None, seconds=0.35):
    name = library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    try:
        lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
    except OSError as exc:
        raise Silent("No hay controlador de NVIDIA") from exc

    def call(what, *args):
        if code := getattr(lib, what)(*args):
            raise Silent(f"La tarjeta respondió con el error {code}")

    context, device, module, kernel = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    call("cuInit", 0)
    call("cuDeviceGet", ctypes.byref(device), 0)
    call("cuCtxCreate_v2", ctypes.byref(context), 4, device)  # 4: espera sin ocupar el procesador
    try:
        call("cuModuleLoadData", ctypes.byref(module), Path(__file__).with_name("_swarm.ptx").read_bytes() + b"\0")
        call("cuModuleGetFunction", ctypes.byref(kernel), module, b"kibo_tile1")

        def alloc(size):
            place = ctypes.c_uint64()
            call("cuMemAlloc_v2", ctypes.byref(place), ctypes.c_size_t(size))
            return place

        size, pin = 32 * MIB, ctypes.c_void_p()
        x, w, y = alloc(size), alloc(2 * ROWS * COLS), alloc(4 * TOKENS * ROWS)
        call("cuMemHostAlloc", ctypes.byref(pin), ctypes.c_size_t(size), 0)
        ctypes.memset(pin, 0, size)

        def rate(work, amount):
            """Lo mejor de varias tandas: lo demás del equipo solo puede frenarla."""
            best, end = 0.0, time.perf_counter() + seconds
            while time.perf_counter() < end:
                start = time.perf_counter()
                work()
                call("cuCtxSynchronize")
                best = max(best, amount / (time.perf_counter() - start))
            return best

        up = rate(lambda: call("cuMemcpyHtoD_v2", x, pin, ctypes.c_size_t(size)), size / 1e9)
        down = rate(lambda: call("cuMemcpyDtoH_v2", pin, x, ctypes.c_size_t(size)), size / 1e9)
        part = np.random.default_rng(0).standard_normal((TOKENS, COLS)).astype(np.float32)
        call("cuMemcpyHtoD_v2", x, ctypes.c_void_p(part.ctypes.data), ctypes.c_size_t(part.nbytes))
        raw = (np.random.default_rng(1).standard_normal((ROWS, COLS)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        call("cuMemcpyHtoD_v2", w, ctypes.c_void_p(raw.ctypes.data), ctypes.c_size_t(raw.nbytes))
        none = ctypes.c_uint64(0)
        values = [x, w, none, none, y, ctypes.c_int(ROWS), ctypes.c_int(COLS), ctypes.c_int(TOKENS)]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        blocks = ROWS // 64 * (TOKENS // 32)

        def multiply():
            for _ in range(8):
                call("cuLaunchKernel", kernel, blocks, 1, 1, 256, 1, 1, 0, None, pointers, None)

        multiply()
        work = rate(multiply, 8 * 2 * ROWS * COLS * TOKENS / 1e9)
        return dict(subir=round(up, 1), bajar=round(down, 1), calculo=round(work))
    finally:
        lib.cuCtxDestroy_v2(context)


if __name__ == "__main__":
    try:
        print(json.dumps(check(*sys.argv[1:2])))
    except (Silent, AttributeError, OSError) as exc:
        print(json.dumps(dict(error=str(exc))))
