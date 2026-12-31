"""En qué se va cada milisegundo de Qwen 3.6 en el núcleo propio: la tarjeta por pasos, el procesador y Python.

    python scripts/medir_dentro.py models/Qwen_Qwen3.6-35B-A3B-Q4_K_M
"""

import cProfile
import ctypes
import io
import json
import pstats
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiboengine.swarm import open_model, settings  # noqa: E402

root, out, more = Path(sys.argv[1]), {}, dict(zip(sys.argv[2::2], sys.argv[3::2], strict=True))
folder = ROOT / "artifacts" / "dentro"
folder.mkdir(parents=True, exist_ok=True)
file = folder / time.strftime("%Y%m%d-%H%M%S.json")
options = settings(root, "ultra")
if "library" in more:  # en las pruebas: un controlador simulado
    options.update(library=more["library"], cache_mib=20, gpu_mib=None, awake=False)


def say(name, value):
    out[name] = value
    file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: {value}" if not isinstance(value, dict) or len(str(value)) < 300 else f"{name}: guardado", flush=True)


def loop(work, seconds=0.25):
    marks, end = [], time.perf_counter() + seconds
    while len(marks) < 5 or time.perf_counter() < end:
        t = time.perf_counter()
        work()
        marks.append(time.perf_counter() - t)
    return round(1000 * float(np.median(marks[len(marks) // 3 :])), 4)


class Timed:
    """La biblioteca nativa, con el tiempo de cada función."""

    def __init__(self, lib):
        self.real, self.sums, self.done = lib, defaultdict(lambda: [0, 0.0]), {}

    def __getattr__(self, name):
        real = getattr(self.real, name)

        def call(*args):
            t = time.perf_counter()
            result = real(*args)
            row = self.sums[name]
            row[0] += 1
            row[1] += time.perf_counter() - t
            return result

        self.__dict__[name] = call
        return call

    def table(self, words):
        rows = sorted(self.sums.items(), key=lambda kv: -kv[1][1])
        text = {k: dict(veces=round(n / words, 1), ms=round(1000 * s / words, 3)) for k, (n, s) in rows if 1000 * s / words > 0.02}
        self.sums.clear()
        return text


say("ajustes", {k: v for k, v in options.items() if isinstance(v, (int, float, bool, type(None)))})
rng = np.random.default_rng(1)
with open_model(root, context=int(more.get("context", 4096)), look=1, **options) as m:
    card, f = m.card, m.family
    say("tarjeta", dict(error=m.gpu_error, atencion=bool(card and card.spots), nota=getattr(card, "note", ""), sitios=card.slots if card else 0))
    vocab, long = m.files.info["token_embd.weight"][2][0], int(more.get("long", 1000))
    ids = rng.integers(0, min(vocab, 50000), long + 80).tolist()
    if card and card.spots:
        card.ready()
        say("viajes_expertos", card.profile())
        back, x = np.empty(4, np.float32), rng.standard_normal(m.h).astype(np.float32)
        sizes = {n: rng.standard_normal(n * 256).astype(np.float32) for n in (4, 64, 1024, 4096)}
        up, down = {}, {}
        for n, a in sizes.items():
            if a.nbytes <= 4 * 128 * card.both:
                up[f"{n}_KiB"], down[f"{n}_KiB"] = loop(lambda a=a: (card.upload(card.raw, a), card.call("cuCtxSynchronize"))), loop(lambda a=a: card.call("cuMemcpyDtoH_v2", ctypes.c_void_p(a.ctypes.data), ctypes.c_uint64(card.raw), ctypes.c_size_t(a.nbytes)))
        say("copias_ms", dict(subir=up, bajar=down))
        seen, rows = set(), {}
        for l in range(m.n):
            kind = (f.linear[l], *(p[2] for p in (*card.spots[l][0], card.spots[l][1])))
            if kind in seen:
                continue
            seen.add(kind)
            small = np.full((1, 2 * f.state_heads), 0.5, np.float32) if f.linear[l] else None
            row = dict(vacio=loop(lambda: card.model.lib.kibo_errand(ctypes.byref(card.board), card.sent, x.ctypes.data, 3 * m.h, None, 0, back.ctypes.data, card.reply, 4)))
            names = {v.value: k for k, v in card.kernels.items()}
            for i, steps in enumerate(card.plans[l]):
                vector = x if i == 0 else rng.standard_normal(m.layers[l]["mixer"].wide).astype(np.float32)
                row[f"viaje_{i}"] = loop(lambda s=steps, v=vector, i=i: card.errand(s, v, 4, card.reply, small if i == 0 else None))
                row[f"viaje_{i}_entero"] = loop(lambda s=steps, v=vector, i=i: card.errand(s, v, m.h, card.reply, small if i == 0 else None))
                for j, step in enumerate(steps):
                    one = (type(step) * 1)(step)
                    row[f"{i}.{j} {names.get(step.kernel)} {step.threads}"] = loop(lambda o=one: m.lib.kibo_errand(ctypes.byref(card.board), 0, None, 0, o, 1, back.ctypes.data, card.reply, 4), 0.15)
            rows[f"capa {l} {kind}"] = row
        card.clear()
        say("atencion_una_palabra_ms", rows)

        crew, marks = card.crew, defaultdict(lambda: [0, 0.0])

        def timed(name, real, code=lambda *a: ""):
            def call(*args, **kw):
                card.call("cuCtxSynchronize")
                t = time.perf_counter()
                result = real(*args, **kw)
                card.call("cuCtxSynchronize")
                row = marks[f"{name} {code(*args)}"]
                row[0] += 1
                row[1] += time.perf_counter() - t
                return result

            return call

    # Un texto, con el tiempo de cada función nativa.
    lib = Timed(m.lib)
    m.lib, m.engine = lib, (lib, m.engine[1])

    def read(name, part):
        m.times = dict.fromkeys(m.times, 0.0)
        t = time.perf_counter()
        profile = cProfile.Profile()
        profile.enable()
        m.forward(part)
        profile.disable()
        text = io.StringIO()
        pstats.Stats(profile, stream=text).sort_stats("tottime").print_stats(25)
        say(name, dict(segundos=round(time.perf_counter() - t, 2), partes={k: round(v, 2) for k, v in m.times.items()}, nucleo=lib.table(1), python=text.getvalue().splitlines()))

    read("leer", ids[:long])
    if card and card.spots:  # otra vez, parando tras cada paso: dice cuánto cuesta cada uno, aunque el total sube
        usual = {k: getattr(crew, k) for k in ("block", "upload", "download")}
        crew.block = timed("paso", crew.block, lambda n, threads, a, v, *g: f"{n} {[x for x in v if isinstance(x, int)][:4] if n.startswith('tile') else ''}")
        crew.upload, crew.download = timed("subir", crew.upload, lambda p, d, *_: f"{d.nbytes >> 10} KiB"), timed("bajar", crew.download, lambda d, p: f"{d.nbytes >> 10} KiB")
        m.reset()
        m.forward(ids[:long])
        for k in usual:
            delattr(crew, k)
        rows = sorted(marks.items(), key=lambda kv: -kv[1][1])[:40]
        say("leer_por_pasos", {k: dict(veces=n, s=round(s, 3)) for k, (n, s) in rows})
    lib.sums.clear()

    def write(name, count, profile=None):
        m.times = dict.fromkeys(m.times, 0.0)
        hits, misses, there = m.cache.hits, m.cache.misses, card.hits if m.card else 0
        t = time.perf_counter()
        if profile:
            profile.enable()
        for i in ids[long : long + count]:
            m.forward([i])
        if profile:
            profile.disable()
        s = time.perf_counter() - t
        row = dict(ms_por_palabra=round(1000 * s / count, 1), partes={k: round(1000 * v / count, 1) for k, v in m.times.items()}, fallos=round((m.cache.misses - misses) / count, 1))
        row.update(en_tarjeta=round(((card.hits if m.card else 0) - there) / count, 1), aciertos=round((m.cache.hits - hits) / count, 1), nucleo=lib.table(count))
        if profile:
            text = io.StringIO()
            pstats.Stats(profile, stream=text).sort_stats("tottime").print_stats(40)
            row["python"] = text.getvalue().splitlines()
        say(name, row)

    write("calentar", 40)
    write("escribir", 40)
    write("escribir_con_perfil", 40, cProfile.Profile())
print("\nListo. Resultados en", file)
