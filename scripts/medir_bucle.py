"""Escribir con el reparto en Python y en el bucle nativo, alternando para que el equipo esté igual en los dos. Con mediana y margen."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from kiboengine import Engine  # noqa: E402

ASK = "Explica con detalle cómo se forma un huracán, qué lo alimenta y por qué pierde fuerza al tocar tierra."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=100)
    a = p.parse_args()
    while (b := getattr(psutil, "sensors_battery", lambda: None)()) and not b.power_plugged:
        print("Conecta el cargador: sin él la medida no vale.", flush=True)
        time.sleep(5)
    out = ROOT / "artifacts" / "bucle" / time.strftime("%Y%m%d-%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, texts = [], set()
    with Engine(a.model, pace="ultra", context=4096) as engine:
        model = engine._chat.chat.model if hasattr(engine._chat, "chat") else engine._chat.model
        engine.chat(ASK, max_tokens=a.tokens, temperature=0).text  # noqa: B018 - la primera carga expertos: no cuenta
        for turn in range(2 * a.rounds):
            native = turn % 4 in (1, 2)  # Python, nativo, nativo, Python: ninguno va siempre primero
            model.cache  # noqa: B018 - suelta las ranuras antes de cambiar
            model.native, model.loop = native, None if native and not model.loop else model.loop
            if not native and model.loop:
                kept, model.loop = model.loop, False
            begin = {k: v for k, v in model.times.items()}
            misses = model.cache.misses
            reply = engine.chat(ASK, max_tokens=a.tokens, temperature=0)
            texts.add(reply.text)
            worked = bool(model.loop and model.loop.held)
            row = dict(nativo=native, trabajo=worked, velocidad=reply.stats["speed"], primera=reply.stats["first_s"], tokens=reply.stats["tokens"], fallos=model.cache.misses - misses)
            row["partes"] = {k: round(v - begin.get(k, 0), 2) for k, v in model.times.items()}
            if not native and model.loop is False and "kept" in locals():
                model.loop = kept
            rows.append(row)
            print("nativo" if native else "Python", {k: v for k, v in row.items() if k != "nativo"}, flush=True)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    for native in (False, True):
        speeds = sorted(r["velocidad"] for r in rows if r["nativo"] == native)
        print(f"{'Bucle nativo' if native else 'Python':>13}: mediana {statistics.median(speeds):.2f} tokens/s, de {speeds[0]:.2f} a {speeds[-1]:.2f}, en {len(speeds)} respuestas")
    print("Textos distintos:", len(texts), "(1 es lo correcto)" if len(texts) == 1 else "(REVISAR)")
    print("Listo. Resultados en", out)


if __name__ == "__main__":
    main()
