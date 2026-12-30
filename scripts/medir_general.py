"""El mismo GGUF de tres formas: motor propio, modo general y llama.cpp con sus valores de fábrica.

    python scripts/medir_general.py models/Qwen3-30B-A3B-Instruct-2507-GGUF
"""

import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiboengine import Engine, general  # noqa: E402
from kiboengine.core.store import gguf_file  # noqa: E402
from kiboengine.run import inspect  # noqa: E402
from kiboengine.tuning import read_gpu  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("--solo", nargs="*", default=["propio", "general", "general-ultra", "propio-ultra", "fabrica"])
p.add_argument("--afinar", action="store_true", help="Prueba repartos distintos de llama.cpp para elegir el mejor")
p.add_argument("--fuera", type=Path, default=ROOT / "artifacts" / "general")
a = p.parse_args()
cores = str(psutil.cpu_count(logical=False) or 4)
BATCH = ["--ubatch-size", "2048", "--batch-size", "2048"]
OTHERS = {  # todos con una conversación, los pesos leídos con mmap y el margen de fábrica en la tarjeta
    "lote-grande": ["--threads", cores, *BATCH],
    "expertos-cpu": ["--threads", cores, *BATCH, "--cpu-moe", "--no-repack"],
    "expertos-cpu-mitad": ["--threads", str(max(1, int(cores) // 2)), *BATCH, "--cpu-moe", "--no-repack"],
    "cache-cpu-95": ["--threads", cores, "--moe-cache-fit", "--moe-cache-cpu-share", "0.95", "--no-repack", "--load-mode", "mmap"],
    "cache-cpu-50": ["--threads", cores, "--moe-cache-fit", "--moe-cache-cpu-share", "0.5", "--no-repack", "--load-mode", "mmap"],
}
MORE = {  # se añade al reparto de KiboEngine en modo ultra
    "conversacion-8bits": ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
    "repeticiones": ["--spec-type", "ngram-mod"],
}


def helper(name):
    """borrador-gpu-6: un modelo pequeño propone 6 tokens y el grande los comprueba juntos. Tiene que estar en ``borrador``, junto al grande."""
    if name in MORE:
        return MORE[name]
    _, place, many = name.split("-")
    draft = next((a.model / "borrador").glob("*.gguf"))
    where = ["--spec-draft-ngl", "all"] if place == "gpu" else ["--spec-draft-device", "none", "--spec-draft-ngl", "0"]
    return ["--spec-type", "draft-simple", "--model-draft", str(draft), "--spec-draft-n-max", many, *where]


def state(m):
    """Contadores del motor propio en este momento."""
    ns, card = (ctypes.c_int64 * 6)(), m.card
    m.lib.kibo_layer_times(m.engine[1], ns)
    out = dict(t=time.perf_counter(), atencion=m.times["attention"], expertos=m.times["experts"], salida=m.times["head"], **{f"nucleo_{k}": v / 1e9 for k, v in zip(("atencion", "eleccion", "disco", "calculo", "tarjeta", "suma"), ns, strict=True)})
    return out | dict(palabras=m.pos, aciertos=m.cache.hits, fallos=m.cache.misses, en_tarjeta=card.hits if card else 0, copias=card.copies if card else 0)


def watch(m):
    """Apunta los contadores al empezar y al terminar de leer."""
    marks, usual = [state(m)], type(m).prefill
    m.prefill = lambda *x, **k: (usual(m, *x, **k), marks.append(state(m)))[0]
    return marks


def inside(m, marks):
    """Qué hizo el motor al leer y al escribir."""
    marks, card = [*marks, state(m)], m.card
    del m.prefill
    parts = {k: {n: round(b[n] - a[n], 3) for n in a} for k, a, b in zip(("leer", "escribir"), marks, marks[1:], strict=False)}
    return parts | dict(sitios=card.slots if card else 0, atencion_en_tarjeta=bool(getattr(card, "spots", None)), nota=getattr(card, "note", ""), aviso=m.gpu_error, ranuras=m.cache.made)


if a.afinar:
    a.solo = [*OTHERS, "propio-ultra"]
file = gguf_file(a.model)
out = a.fuera / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
question = "¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres oraciones."
long = (ROOT / "README.md").read_text(encoding="utf-8")[:8000] + "\n\nResume este texto en tres oraciones."
ours, cap, rows = general.arrange, general.ceiling, []
if any(n.startswith("propio") for n in a.solo) and inspect(a.model)["mode"] == "general":
    a.solo = [n for n in a.solo if not n.startswith("propio")]
log = (out / "registro.txt").open("w", encoding="utf-8")
sys.stderr = log

battery = getattr(psutil, "sensors_battery", lambda: None)()
if battery and not battery.power_plugged:
    print("\n*** EL PC ESTÁ CON BATERÍA: conecta el cargador. Así todo va más lento y la medida no sirve. ***", flush=True)
    while (now := psutil.sensors_battery()) and not now.power_plugged:
        time.sleep(1)
    print("Cargador conectado. Sigo.", flush=True)

for name in a.solo:
    extra = name in MORE or name.startswith("borrador-")
    pace = "ultra" if name.endswith("ultra") or name in OTHERS or extra else "normal"
    general.arrange = ours
    general.ceiling = (lambda *a: None) if name == "sin-tope" else cap
    if name.startswith("tope-"):  # tope-6: como mucho 6 GiB ocupados
        general.ceiling = lambda process, most, gib=float(name[5:]): cap(process, int(gib * 2**30))
    if name == "fabrica":
        general.arrange = lambda path, s, pc, pace, context: (["--model", str(path), "--ctx-size", str(context)], dict(context=context, where="", fits=True))
    if extra:

        def added(*x, more=helper(name), **k):
            args, setup = ours(*x, **k)
            if name.startswith("borrador-gpu"):  # deja sitio en la tarjeta para el pequeño
                args[args.index("--fit-target") + 1] = str(int(args[args.index("--fit-target") + 1]) + 800)
            return [*args, *more], setup

        general.arrange = added
    if name in OTHERS:
        general.arrange = lambda path, s, pc, pace, context, more=OTHERS[name]: (["--model", str(path), "--ctx-size", str(context), "--parallel", "1", "--cache-ram", "0", *more], dict(context=context, where="", fits=True))
    ram, card = psutil.virtual_memory().available, read_gpu()
    print(f"\n=== {name} === RAM libre: {ram / 2**30:.1f} GiB", flush=True)
    print(f"\n=== {name} ===", file=log, flush=True)
    low, over = [ram], threading.Event()

    def sample():
        while not over.wait(0.5):
            low[0] = min(low[0], psutil.virtual_memory().available)

    threading.Thread(target=sample, daemon=True).start()
    row = dict(name=name, free_gib=round(ram / 2**30, 2))
    try:
        begin = time.perf_counter()
        with Engine(a.model if name.startswith("propio") else file, context=6000, pace=pace) as e:
            row["load_s"] = round(time.perf_counter() - begin, 1)
            for kind, text, count in (("corta", question, 200), ("larga", long, 120)):
                start = watch(e._chat.model) if name.startswith("propio") else None
                reply = e.chat(text, max_tokens=count)
                said = reply.text
                row[kind] = dict(reply.stats, read=e.info["used"], text=said)
                if name.startswith("propio"):
                    row[kind]["dentro"] = inside(e._chat.model, start)
                print(f"{kind}: {reply.stats['speed']} tokens/s, primera palabra en {reply.stats['first_s']} s", flush=True)
            now = read_gpu()
            row.update(where=e.info["where"], used_gib=round((ram - low[0]) / 2**30, 2), left_gib=round(low[0] / 2**30, 2), video_gb=round(now["used"] - card["used"], 1) if now and card else None)
            print(f"RAM {row['used_gib']} GiB, quedaron libres {row['left_gib']} GiB, tarjeta {row['video_gb']} GB. {row['where']}", flush=True)
    except Exception as exc:  # noqa: BLE001 - se sigue con las demás
        row["error"] = str(exc)
        print("ERROR:", exc, flush=True)
    over.set()
    rows.append(row)
    (out / "resultado.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    time.sleep(5)
print("\nListo. Resultados en", out)
