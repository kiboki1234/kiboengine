"""Atención de textos largos en la tarjeta. Los mismos bits que ``kibo_attend`` en la CPU.

Las claves y los valores viven en la RAM. Aquí pasan de grupo en grupo por una mesa de tamaño fijo.
"""

import ctypes

import numpy as np

DESK = 64 * 2**20  # bytes de la mesa en la memoria de vídeo
KERNELS = "match", "weigh", "mingle"
FEWEST = 64 * 512  # comparaciones por cabeza a partir de las cuales compensa el viaje


def fits(n, at, window, each, d, desk=DESK):
    """Tokens por tanda, o 0 si le toca a la CPU."""
    if n * min(at + n, window or at + n) < FEWEST or d % 8:
        return 0
    return batches(n, at, window, each, d, desk)


def batches(n, at, window, each, d, desk):
    """Tokens por tanda que caben en la mesa."""
    seen = at + n
    wide = -(-(min(seen, window + 264) if window else seen) // 8) * 8
    return max(0, min((desk - 8 * (seen + 64) * d - 4096) // (each * (4 * wide + 8 * d + 4)), 256) // 16 * 16)


def attend(gpu, desk, q, keys, values, sinks, at, window, scale, out, size=DESK):
    """``gpu``: objeto con upload, download y block(nombre, hilos, direcciones, números)."""
    n, heads, d = q.shape
    groups = len(keys)
    each, seen = heads // groups, at + n
    batch = batches(n, at, window, each, d, size)
    up = lambda x: -(-x // 256) * 256
    k = desk
    v = k + up(4 * seen * d)
    s = v + up(4 * seen * d)
    ask = s + 256
    inverse = ask + up(4 * batch * each * d)
    answer = inverse + up(4 * batch * each)
    scores = answer + up(4 * batch * each * d)
    for g in range(groups):
        gpu.upload(k, np.ascontiguousarray(keys[g, :seen]))
        gpu.upload(v, np.ascontiguousarray(values[g, :seen]))
        gpu.upload(s, np.ascontiguousarray(sinks[g * each : (g + 1) * each], np.float32))
        for first in range(0, n, batch):
            part = np.ascontiguousarray(q[first : first + batch, g * each : (g + 1) * each])
            # Con ventana, la tanda solo mira desde la primera clave que ve alguno de sus tokens.
            base = max(0, at + first + 1 - window) // 8 * 8 if window else 0
            queries, top, near = len(part) * each, at + min(first + len(part), n) - base, at - base
            wide, blocks, jump = -(-top // 8) * 8, -(-queries // 32), 4 * base * d
            gpu.upload(ask, part)
            gpu.block("match", 256 * blocks * -(-top // 64), (ask, k + jump, scores), (queries, top, wide, d, each, near, first, n, window))
            gpu.block("weigh", 256 * blocks, (scores, s, inverse), (queries, wide, each, near, first, window, ctypes.c_float(scale)))
            gpu.block("mingle", 256 * -(-queries // 128) * -(-d // 64), (scores, inverse, v + jump, answer), (queries, top, wide, d, each, near, first, window))
            got = np.empty_like(part)
            gpu.download(got, answer)
            out[first : first + batch, g * each : (g + 1) * each] = got


def exact(gpu, lib, engine, d=64):
    """Una atención pequeña debe dar en esta tarjeta los mismos bits que en la CPU."""
    from .core.native import Attend

    r, n, heads, groups, at, room = np.random.default_rng(1), 45, 16, 2, 5, 64
    q, keys, values = (r.standard_normal(s).astype(np.float32) for s in ((n, heads, d), (groups, room, d), (groups, room, d)))
    sinks = r.choice([-1e30, 0.5], heads).astype(np.float32)
    want, got = np.empty_like(q), np.empty_like(q)
    if not batches(n, at, 0, heads // groups, d, gpu.desk_bytes):
        return False
    for window in (0, 24):
        order = Attend(*(a.ctypes.data for a in (q, keys, values, sinks, want)), n, heads, groups, d, room, at, window, d**-0.5)
        lib.kibo_attend(engine, ctypes.byref(order))
        gpu.submit(gpu.attend, q, keys, values, sinks, at, window, d**-0.5, got).result()
        if want.tobytes() != got.tobytes():
            return False
    return True
