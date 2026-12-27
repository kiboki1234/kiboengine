"""¿Cuánto se puede adivinar de los expertos que harán falta? Compara tres pronósticos.

1. Capa anterior: qué expertos suelen seguir a los de la capa previa.
2. Índice por palabra: qué expertos usó antes esa misma palabra en cada capa.
3. Selector adelantado: lo que ya elegiría el selector de una capa posterior.

Guarda las rutas para poder probar otras ideas sin volver a ejecutar el modelo.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kiboengine.swarm import Swarm, automatic_cache, chat, other_running, weight_sizes  # noqa: E402
from kiboengine.tokens import stop_ids  # noqa: E402

PROMPTS = [
    "¿Qué ventajas tiene el cultivo de cacao en Ecuador? Explícalo en dos párrafos.",
    "Escribe una función en Python que ordene una lista de fechas y explica cómo funciona.",
    "Un tren sale a las 8:15 a 90 km/h y otro a las 9:00 a 120 km/h por la misma vía. ¿Cuándo lo alcanza?",
    "Write a short email asking my landlord to fix the kitchen sink.",
    "Resume en cinco puntos las causas de la Revolución Industrial.",
]
REACH, WIDTH = 3, 8


def record(m, ids, limit, stops):
    routes, look = [], []

    def trace(l, chosen):
        if l == 0:
            routes.append(np.zeros((len(chosen), m.n, m.top), np.uint8))
            look.append(np.zeros((REACH, m.n, WIDTH, 2), np.float32) if len(chosen) == 1 else None)
        routes[-1][:, l] = chosen
        if len(chosen) == 1:
            for d in range(1, min(REACH, m.n - 1 - l) + 1):
                logits = m.preview(l + d)
                best = np.argsort(-logits)[:WIDTH]
                value = logits[best]
                look[-1][d - 1, l + d, :, 0] = best
                look[-1][d - 1, l + d, :, 1] = value - (value[m.top - 1] + value[m.top]) / 2

    m.reset()
    m.trace = trace
    out = list(m.generate(ids, limit, stops))
    m.trace = None
    return ids + out[:-1], np.concatenate(routes), np.stack([x for x in look if x is not None])


class Score:
    def __init__(self):
        self.need = self.lack = 0
        self.got = {}

    def add(self, name, k, ranked, wanted, cached):
        top = [e for e in ranked[:k] if e not in cached]
        good, asked = self.got.get((name, k), (0, 0))
        self.got[name, k] = good + len(set(top) & (wanted - cached)), asked + len(top)


def evaluate(runs, layers, experts, slots, decay=0.87):
    """Cobertura de las lecturas que faltan y acierto de lo que se adelantaría."""
    s = Score()
    freq = np.full((layers, experts), 0.1)
    pair = np.zeros((layers, experts, experts), np.float32)
    word = {}
    for tokens, routes, look in runs:
        score, cache = np.zeros((layers, experts)), set()
        start = len(routes) - len(look)
        for i in range(len(routes)):
            for l in range(layers):
                chosen = routes[i, l].astype(int)
                wanted, cached = set(chosen.tolist()), {e for e in range(experts) if (l, e) in cache}
                prior = freq[l] / freq[l].sum()
                if i >= start:
                    s.need += len(wanted)
                    s.lack += len(wanted - cached)
                    before = prior.copy()
                    if l:
                        rows = pair[l][routes[i, l - 1].astype(int)]
                        before = ((rows + 8 * prior) / (rows.sum(1, keepdims=True) + 8)).sum(0)
                    known = word.get((tokens[i], l))
                    index = 4 * prior if known is None else (known + 8 * prior) / (known.sum() / 4 + 2)
                    for k in (4, 6):
                        s.add("capa anterior", k, np.argsort(-before).tolist(), wanted, cached)
                        s.add("índice por palabra", k, np.argsort(-index).tolist(), wanted, cached)
                        for d in range(REACH):
                            if l > d:
                                s.add(f"selector a {d + 1}", k, look[i - start, d, l, :, 0].astype(int).tolist(), wanted, cached)
                freq[l] *= 0.999
                freq[l, chosen] += 1
                if l:
                    pair[l][np.ix_(routes[i, l - 1].astype(int), chosen)] += 1
                word.setdefault((tokens[i], l), np.zeros(experts, np.float32))[chosen] += 1
                score[l] *= decay
                score[l, chosen] += 1
                for e in wanted - cached:
                    while len(cache) >= slots:
                        cache.remove(min(cache, key=lambda q: score[q]))
                    cache.add((l, e))
    return s


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--new-tokens", type=int, default=100)
    p.add_argument("--prompts", type=int, default=len(PROMPTS))
    a = p.parse_args()
    if other := other_running():
        raise SystemExit(f"KiboEngine sigue abierto en {other}. Ciérralo y repite.")
    a.output.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    _, shared = weight_sizes(a.model)
    runs = []
    threads = psutil.cpu_count(logical=False) or 4
    with Swarm(a.model, context=600, cache_mib=automatic_cache(shared), threads=threads, gpu_mib=None, grow_mib=6144) as m:
        for i, prompt in enumerate(PROMPTS[: a.prompts]):
            ids = tok.encode(chat(a.model, prompt, "low"), add_special_tokens=False).ids
            t = time.perf_counter()
            runs.append(record(m, ids, a.new_tokens, stop_ids(a.model)))
            tokens, routes, look = runs[-1]
            np.savez_compressed(a.output / f"ruta-{i}.npz", tokens=tokens, routes=routes, look=look.astype(np.float16))
            print(f"Respuesta {i + 1}: {len(look)} tokens grabados en {time.perf_counter() - t:.0f} s", flush=True)
        slots = m.cache.made + (len(m.gpu.slots) if m.gpu else 0)
        layers, experts = m.n, m.experts
    print("Analizando...", flush=True)
    s = evaluate(runs, layers, experts, slots)
    table = [
        dict(forecast=name, k=k, covers=round(good / max(1, s.lack), 3), right=round(good / max(1, asked), 3))
        for (name, k), (good, asked) in s.got.items()
    ]
    result = dict(slots=slots, hit_rate=round(1 - s.lack / s.need, 3), forecasts=table)
    (a.output / "pronosticos.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    print(f"\nExpertos en memoria: {slots}. Aciertos de la caché: {result['hit_rate']:.0%}")
    print(f"{'pronóstico':22}{'pide':>6}{'cubre':>8}{'acierta':>9}")
    for r in table:
        print(f"{r['forecast']:22}{r['k']:>6}{r['covers']:>8.0%}{r['right']:>9.0%}")


if __name__ == "__main__":
    main()
