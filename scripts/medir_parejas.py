"""Cuánto cuesta comprobar dos palabras de una vez frente a escribir una. Decide si la cabeza de predicción (MTP) compensa.

    python scripts/medir_parejas.py models/Qwen_Qwen3.6-35B-A3B-Q4_K_M

Sigue un texto real, tramo a tramo, sin volver atrás: de una en una como hoy, de una en una por el camino de Python,
y de dos en dos, que también va por Python. La diferencia entre las dos últimas es el coste de la segunda palabra.
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPAN = 48
ORDER = ("hoy", "python", "parejas", "parejas", "python", "hoy") * int(os.environ.get("VUELTAS", 4))


def main():
    import numpy as np

    from kiboengine.dialog import load_tokenizer
    from kiboengine.swarm import open_model, settings

    root, library = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    options, need = settings(root, "ultra"), 300 + SPAN * (len(ORDER) + 2)
    if library:
        options.update(library=library, cache_mib=200, gpu_mib=None, awake=False, threads=2)
        ids = np.random.default_rng(4).integers(0, 300, need).tolist()
    else:
        text = "\n\n".join((ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "docs/MOTOR.md"))
        ids = load_tokenizer(root).encode(text).ids
        ids = ids[: need // 2] + ids[len(ids) // 2 : len(ids) // 2 + need - need // 2]  # dos partes, para variar de tema
    assert len(ids) == need
    folder = Path(os.environ.get("SALIDA", ROOT / "artifacts" / "mtp"))
    folder.mkdir(parents=True, exist_ok=True)
    out, rows = folder / time.strftime("parejas-%Y%m%d-%H%M%S.json"), []
    with open_model(root, context=need + 64, look=1, **options) as m:
        m.forward(ids[:300])
        at, real, asked = 300, m.share_out, []
        m.share_out = lambda l, wanted, *a: asked.append(len(wanted)) or real(l, wanted, *a)
        for _ in range(2 * SPAN):  # la memoria se acomoda a escribir: no cuenta
            m.forward([ids[at]])
            at += 1
        for how in ORDER:
            m.native = how == "hoy"
            step = 2 if how == "parejas" else 1
            before, parts, marks = m.stats().copy(), dict(m.times), []
            for a in range(at, at + SPAN, step):
                t = time.perf_counter()
                m.forward(ids[a : a + step])
                marks.append(1000 * (time.perf_counter() - t))
            at += SPAN
            disk = (m.stats()[0] - before[0]) / 1e6 / len(marks)
            rows.append(dict(modo=how, ms=round(statistics.mean(marks), 2), mediana=round(statistics.median(marks), 2), disco_MB=round(float(disk), 1),
                             partes={k: round(1000 * (v - parts.get(k, 0)) / len(marks), 2) for k, v in m.times.items() if isinstance(v, (int, float))}))
            print("  ", rows[-1], flush=True)
        error, slots, top = m.gpu_error, m.card.slots if m.card else 0, m.top
    mean = {how: statistics.mean(r["ms"] for r in rows if r["modo"] == how) for how in ("hoy", "python", "parejas")}
    disk = {how: statistics.mean(r["disco_MB"] for r in rows if r["modo"] == how) for how in mean}
    second = mean["parejas"] - mean["python"]
    ratio = (mean["hoy"] + second) / mean["hoy"]
    union = statistics.mean(asked) / top  # expertos distintos de dos palabras seguidas, frente a los de una
    part = {k: statistics.mean(r["partes"][k] for r in rows if r["modo"] == "hoy") for k in ("attention", "experts", "head")}
    low = 1 + (part["experts"] * (union - 1) + part["head"]) / mean["hoy"]
    out.write_text(json.dumps(dict(tramos=rows, media_ms=mean, disco_MB=disk, coste_de_dos=ratio, coste_minimo=low, expertos_de_dos=union, error=error, sitios=slots), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nMedia por paso, ms:", {k: round(v, 1) for k, v in mean.items()}, "| disco por paso, MB:", {k: round(v, 1) for k, v in disk.items()}, "| error:", error)
    print(f"Dos palabras seguidas piden {union:.2f} veces los expertos de una.")
    for name, cost in (("medido, por el camino de Python", ratio), ("mínimo, si solo costaran los expertos de más", low)):
        gains = ", ".join(f"acertando el {hit:.0%}, {(1 + hit) / (cost + 0.07):.2f}" for hit in (0.75, 0.85))  # adivinar: cerca de un 7 % de un paso
        print(f"Coste de comprobar dos, {name}: {cost:.2f} veces. Velocidad frente a hoy: {gains}")
    print("Listo. Resultados en", out)


if __name__ == "__main__":
    main()
