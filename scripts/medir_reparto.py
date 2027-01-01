"""En qué se va la lectura de un texto largo, y si repartirla entre el procesador y la tarjeta la acelera.

    python scripts/medir_reparto.py models/Qwen_Qwen3.6-35B-A3B-Q4_K_M

Con ANTES=carpeta de otra versión del motor (con este mismo guion), las compara: antes, nuevo con tensor, nuevo sin él,
y otra vez en orden inverso. Así ni el calor ni lo que Windows guarda del disco favorecen a ninguno.
"""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LONG = int(os.environ.get("LARGO", 2400))


class Clock:
    """Suma lo que tarda cada función que se le da."""

    def __init__(self):
        self.sums = {}

    def wrap(self, owner, name, label):
        real = getattr(owner, name)

        def call(*args, **more):
            t = time.perf_counter()
            try:
                return real(*args, **more)
            finally:
                self.sums[label] = self.sums.get(label, 0) + time.perf_counter() - t

        setattr(owner, name, call)


def once(root, text, out, library=None):
    from kiboengine.dialog import load_tokenizer
    from kiboengine.quant import Quant
    from kiboengine.swarm import open_model, settings

    options = settings(root, "ultra")
    if library:  # en las pruebas: una tarjeta simulada
        options.update(library=library, cache_mib=200, gpu_mib=None, awake=False, threads=2)
        ids = np.random.default_rng(4).integers(0, 300, LONG).tolist()
    else:
        ids = load_tokenizer(root).encode(Path(text).read_text(encoding="utf-8")).ids[:LONG]
    rows = []
    with open_model(root, context=LONG + 200, look=1, **options) as m:
        if library:
            m.few, m.weighed = 9, dict(cpu_ms=0.05, tarjeta_ms=0.015, viaje_ms=0.7)
        clock, crew = Clock(), m.card.crew
        clock.wrap(m.lib, "kibo_wait", "tarjeta_espera_disco")
        clock.wrap(m.lib, "kibo_collect", "espera_al_procesador")
        clock.wrap(crew, "store", "tarjeta_viajes")
        clock.wrap(crew, "lay", "subir_texto")
        clock.wrap(m, "read_there", "tramo_tarjeta")
        clock.wrap(m, "mix", "expertos")
        clock.wrap(m, "gather", "gather")
        if hasattr(m, "fixed"):
            clock.wrap(m, "fixed", "experto_fijo")
        real, counts = m.share_out, [0, 0, 0, 0]

        def share_out(l, wanted, busy, items):
            away, guess = real(l, wanted, busy, items)
            near = set(away)
            here = [e for e in wanted if e not in near]
            for i, v in enumerate((len(here), int(busy[here].sum()), len(away), int(busy[away].sum()))):
                counts[i] += v
            return away, guess

        m.share_out = share_out
        m.forward(ids[:64])
        m.reset()
        m.forward(ids)  # la primera llena la memoria: no cuenta
        for balance in [v == "1" for v in os.environ.get("REPARTOS", "0,1,1,0").split(",")]:
            Quant.balance = balance
            m.reset()
            clock.sums.clear()
            counts[:] = [0, 0, 0, 0]
            before, parts, gpu, hits, misses, t = m.stats().copy(), dict(m.times), m.gpu_seconds, m.cache.hits, m.cache.misses, time.perf_counter()
            last = m.forward(ids)
            took, after = time.perf_counter() - t, m.stats()
            row = dict(tensor=bool(m.integers), reparto=balance, leer_s=round(took, 2), huella=hashlib.sha256(last.tobytes()).hexdigest()[:12])
            row.update(partes={k: round(v - parts.get(k, 0), 2) for k, v in m.times.items() if isinstance(v, (int, float))})
            row.update(reloj={k: round(v, 2) for k, v in clock.sums.items()}, hilo_tarjeta_s=round(m.gpu_seconds - gpu, 2))
            row.update(disco_GB=round((after[0] - before[0]) / 1e9, 2), disco_s=round((after[1] - before[1]) / 1e9, 2), procesador_s=round((after[2] - before[2]) / 1e9 / m.threads, 2), hilos=m.threads)
            row.update(expertos_procesador=counts[0], tokens_procesador=counts[1], expertos_tarjeta=counts[2], tokens_tarjeta=counts[3])
            row.update(aciertos=m.cache.hits - hits, fallos=m.cache.misses - misses, ranuras=m.cache.limit, desde=m.few, pesado=m.weighed, ritmo=m.pace, error=m.gpu_error)
            rows.append(row)
            print("  ", row, flush=True)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    root, library = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    if sys.argv[-1] == "--hijo":
        return once(root, sys.argv[3], Path(sys.argv[4]), None if library == "-" else library)
    import psutil

    while (b := getattr(psutil, "sensors_battery", lambda: None)()) and not b.power_plugged and not library:
        print("Conecta el cargador: sin él la medida no vale.", flush=True)
        time.sleep(5)
    folder = Path(os.environ.get("SALIDA", ROOT / "artifacts" / "reparto")) / time.strftime("reparto-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    text = folder / "texto.txt"
    text.write_text("\n\n".join((ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "MOTOR.md", "docs/MOTOR.md") if (ROOT / n).exists()), encoding="utf-8")
    rows = []
    old = os.environ.get("ANTES")
    new = [("nuevo, con tensor", 1, __file__), ("nuevo, sin tensor", 0, __file__)]
    plan = [*([("motor de hoy", 0, str(Path(old) / "scripts" / "medir_reparto.py"))] if old else []), *new]
    for i, (name, on, script) in enumerate(plan + plan[::-1]):
        print(f"{i + 1} de {2 * len(plan)}, {name}: abriendo el modelo y leyendo…", flush=True)
        out = folder / f"{i}.json"
        env = dict(os.environ, KIBO_TENSOR=str(on))
        if script != __file__:  # que no encuentre antes esta versión
            env["PYTHONPATH"] = os.pathsep.join([old, *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != ROOT)])
        code = subprocess.run([sys.executable, "-B", script, str(root), library or "-", str(text), str(out), "--hijo"], env=env).returncode
        if code:
            print("FALLÓ con código", code)
            return
        rows += [dict(r, motor=name) for r in json.loads(out.read_text(encoding="utf-8"))]
    print()
    for name, *_ in plan:
        for balance in (False, True):
            times = [r["leer_s"] for r in rows if r["motor"] == name and r["reparto"] == balance]
            if times:
                print(f"{name}, reparto {'nuevo' if balance else 'de hoy'}: media {statistics.mean(times):.1f} s, de {min(times):.1f} a {max(times):.1f} ({len(times)} lecturas)")
    for on in (False, True):
        print(f"Resultados distintos con tensor {'encendido' if on else 'apagado'}:", len({r["huella"] for r in rows if r["tensor"] == on}), "(1 es lo correcto)")
    print("Listo. Resultados en", folder)


if __name__ == "__main__":
    main()
