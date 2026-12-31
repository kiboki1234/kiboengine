"""Elegir la palabra final en el procesador o en la tarjeta. Abre el modelo cuatro veces, alternando, y mide varias respuestas en cada una."""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import psutil  # noqa: E402
from medir_bucle import ASK  # noqa: E402

from kiboengine import Engine  # noqa: E402
from kiboengine.hybrid import Hybrid  # noqa: E402

LONG = "Resume en una frase: " + "El motor lee del disco solo los expertos que hacen falta y guarda en la memoria los que más se usan. " * 40


def main():
    while (b := getattr(psutil, "sensors_battery", lambda: None)()) and not b.power_plugged:
        print("Conecta el cargador: sin él la medida no vale.", flush=True)
        time.sleep(5)
    out = ROOT / "artifacts" / "palabras" / time.strftime("%Y%m%d-%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, texts = [], set()
    for there in (False, True, True, False):
        Hybrid.head_there = there
        with Engine(sys.argv[1], pace="ultra", context=4096) as engine:
            model = getattr(engine._chat, "chat", engine._chat).model
            engine.chat(ASK, max_tokens=100, temperature=0).text  # noqa: B018 - carga expertos: no cuenta
            for i in range(4):
                before, misses = dict(model.times), model.cache.misses
                last = i == 3  # la última, tras leer un texto
                reply = engine.chat(LONG if last else ASK, max_tokens=60 if last else 100, temperature=0)
                texts.add((last, reply.text))
                row = dict(tarjeta=bool(model.card and model.card.says), larga=last, velocidad=reply.stats["speed"], primera=reply.stats["first_s"], tokens=reply.stats["tokens"])
                row.update(fallos=model.cache.misses - misses, sitios=model.card.slots if model.card else 0, ram_libre=round(psutil.virtual_memory().available / 2**30, 2), error=model.gpu_error)
                row["partes"] = {k: round(v - before.get(k, 0), 2) for k, v in model.times.items()}
                rows.append(row)
                print(row, flush=True)
                out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    for there in (False, True):
        some = [r for r in rows if r["tarjeta"] == there]
        if some:
            speeds, reads = sorted(r["velocidad"] for r in some if not r["larga"]), [r["primera"] for r in some if r["larga"]]
            print(f"{'Tarjeta' if there else 'Procesador':>10}: mediana {statistics.median(speeds):.2f} tokens/s, de {speeds[0]:.2f} a {speeds[-1]:.2f}. Leer el texto: {statistics.mean(reads):.1f} s. Sitios: {some[0]['sitios']}")
    print("Textos distintos:", len(texts), "(2 es lo correcto)" if len(texts) == 2 else "(REVISAR)")
    print("Listo. Resultados en", out)


if __name__ == "__main__":
    main()
