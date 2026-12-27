"""Qué ocurre al crecer el contexto: tiempo, RAM y si el modelo encuentra un dato escondido.

    python scripts/measure_context.py models/gpt-oss-120b --output artifacts/enjambre/contexto --sizes 1000 10000 1000000
"""

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kiboengine.swarm import MIB, Swarm, automatic_cache, chat, other_running, weight_sizes  # noqa: E402
from kiboengine.tokens import stop_ids  # noqa: E402

SECRET = "girasol-4827"
NEEDLE = f"Nota importante: la clave del laboratorio de Quito es {SECRET}."
ASK = "\n\nSegún el diario anterior, ¿cuál es la clave del laboratorio de Quito? Responde en una sola frase."


def diary(rng):
    who = "Ana Luis Marta Pedro Sofía Diego Elena Javier Carmen Andrés".split()
    what = "revisó compró pintó reparó encontró vendió prestó limpió dibujó guardó".split()
    thing = "una bicicleta;tres libros;la ventana;un reloj antiguo;dos sillas;el jardín;una guitarra;la lámpara;un mapa;las llaves".split(";")
    where = "Loja Cuenca Ambato Manta Ibarra Riobamba Guayaquil Tena Puyo Machala".split()
    day = 0
    while True:
        day += 1
        a, b = rng.sample(who, 2)
        yield f"Día {day}. {a} {rng.choice(what)} {rng.choice(thing)} en {rng.choice(where)} y {b} llegó {rng.randrange(2, 60)} minutos tarde."


def build(tok, size):
    """Diario de unos ``size`` tokens con la nota al 40 % del texto."""
    source, lines, total = diary(random.Random(size)), [], 0
    while total < size - 160:  # la plantilla y la pregunta ocupan el resto
        block = [next(source) for _ in range(200 if size > 5000 else 5)]
        lines += block
        total += len(tok.encode("\n".join(block), add_special_tokens=False).ids) + 1
    while total > size - 160 and len(lines) > 1:
        total -= len(tok.encode(lines.pop(), add_special_tokens=False).ids) + 1
    lines.insert(int(len(lines) * 0.4), NEEDLE)
    return "Este es un diario:\n" + "\n".join(lines) + ASK


def speed(m):
    """Miles de millones de multiplicaciones por segundo leyendo textos, en CPU y en GPU."""
    n, rng = 1024, np.random.default_rng(0)
    x = rng.standard_normal((n, m.h)).astype(np.float32)
    weight = m.layers[0]["q"][0]
    work = n * weight.size / 1e9
    gpu, m.gpu = m.gpu, None
    t = time.perf_counter()
    m.linear(x, weight)
    out = dict(cpu_dense=round(work / (time.perf_counter() - t)))
    m.gpu = gpu
    if gpu:
        gpu.submit(gpu.dense, weight, x[:64]).result()
        t = time.perf_counter()
        gpu.submit(gpu.dense, weight, x).result()
        out["gpu_dense"] = round(work / (time.perf_counter() - t))
        t = time.perf_counter()
        gpu.submit(gpu.expert, gpu.staging, x).result()  # el contenido del experto no cambia el tiempo
        out["gpu_expert"] = round(n * 3 * m.h * m.i / 1e9 / (time.perf_counter() - t))
    return out


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 1000000])
    p.add_argument("--new-tokens", type=int, default=80)
    p.add_argument("--threads", type=int)
    a = p.parse_args()
    if other := other_running():
        raise SystemExit(f"KiboEngine sigue abierto en {other}. Ciérralo y repite: dos modelos no caben en la RAM.")
    free = psutil.virtual_memory().available
    print(f"RAM libre antes de empezar: {free / 1e9:.1f} GB", flush=True)
    if free < 5e9:
        print("Es poca: cierra el navegador u otros programas si puedes.", flush=True)
    a.output.mkdir(parents=True)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    cfg = json.loads((a.model / "config.json").read_text(encoding="utf-8"))
    most = cfg["max_position_embeddings"]
    possible = [n for n in a.sizes if n + a.new_tokens <= most]
    _, shared = weight_sizes(a.model)
    threads = a.threads or psutil.cpu_count(logical=False) or 4
    context = min(most, max(possible, default=1000) + a.new_tokens + 200)
    results, proc = [], psutil.Process()

    def save(row):
        results.append(row)
        (a.output / "contexto.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), "utf-8")

    with Swarm(a.model, context=context, cache_mib=automatic_cache(shared), threads=threads, gpu_mib=None, grow_mib=6144, look=1) as m:
        rates = speed(m)
        print(f"Rendimiento leyendo (GMAC/s): {rates}", flush=True)
        for size in a.sizes:
            print(f"\n=== {size:,} tokens ===".replace(",", "."), flush=True)
            need = m.memory_bytes(size)
            row = dict(size=size, memory_gb=round(need / 1e9, 2))
            if size not in possible:
                row["result"] = f"Imposible: el modelo admite {most} tokens como máximo"
                print(f"{row['result']}. Solo su memoria de conversación ocuparía {row['memory_gb']} GB de RAM.")
                save(row)
                continue
            free = psutil.virtual_memory().available + m.cache.made * m.expert_bytes
            if need + 2048 * MIB > free:
                row["result"] = f"No cabe: necesita {row['memory_gb']} GB para la conversación y hay {free / 1e9:.1f} GB"
                print(row["result"])
                save(row)
                continue
            m.reset()
            ids = tok.encode(chat(a.model, build(tok, size), "low"), add_special_tokens=False).ids[: context - a.new_tokens]
            print(f"Leyendo {len(ids)} tokens...", flush=True)
            peak, low, stop = [0], [2**63], threading.Event()

            def watch(peak=peak, low=low, stop=stop):
                while not stop.wait(0.25):
                    peak[0] = max(peak[0], proc.memory_info().rss)
                    low[0] = min(low[0], psutil.virtual_memory().available)

            threading.Thread(target=watch, daemon=True).start()
            step = [0]

            def progress(done, total, step=step, start=time.perf_counter()):
                if done == total or done * 10 // total > step[0]:
                    step[0] = done * 10 // total % 10
                    print(f"  bloque al {100 * done // total} %, {time.perf_counter() - start:.0f} s", flush=True)

            m.progress = progress
            before, read, card = dict(m.times), m.read_bytes, m.gpu_seconds
            start, marks, out = time.perf_counter(), [], []
            for token in m.generate(ids, a.new_tokens, stop_ids(a.model)):
                out.append(token)
                marks.append(time.perf_counter() - start)
                if len(out) == 1:
                    first = dict(m.times), m.read_bytes, m.gpu_seconds
            stop.set()
            text = tok.decode(out, skip_special_tokens=False)
            row.update(
                prompt_tokens=len(ids),
                prompt_s=round(marks[0], 1),
                prompt_tokens_per_s=round(len(ids) / marks[0], 1),
                prompt_gb=round((first[1] - read) / 1e9, 1),
                prompt_stage_s={k: round(first[0][k] - before[k], 1) for k in before},
                prompt_gpu_s=round(first[2] - card, 1),
                gpu_error=m.gpu_error,
                rates=rates,
                tokens=len(out),
                tokens_per_s=round((len(out) - 1) / (marks[-1] - marks[0]), 3) if len(out) > 1 else None,
                found=SECRET in text,
                text=text,
                rss_peak_mib=peak[0] // MIB,
                ram_free_min_mib=low[0] // MIB,
                result="Completado",
            )
            save(row)
            print(json.dumps({k: v for k, v in row.items() if k != "text"}, indent=2, ensure_ascii=False))
            print("Respuesta:", text.split("<|message|>")[-1], flush=True)
    print(f"\n{'contexto':>10}{'leer':>10}{'escribir':>14}{'RAM':>12}  dato encontrado")
    for r in results:
        if "tokens" in r:
            print(f"{r['size']:>10}{r['prompt_s']:>8} s{r['tokens_per_s'] or 0:>10} t/s{r['rss_peak_mib']:>8} MiB  {'sí' if r['found'] else 'no'}")
        else:
            print(f"{r['size']:>10}  {r['result']}")


if __name__ == "__main__":
    main()
