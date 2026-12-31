"""Cuánto se gana al leer varias fotos en cada pasada. Las de un archivo ``muestra.json`` o las de una carpeta."""

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402
from PIL import Image  # noqa: E402

from kiboengine import Engine  # noqa: E402


def ask(engine, size, photos, rules):
    if size != "chat":
        yield from engine.batch("Lee esta etiqueta.", images=photos, system=rules, max_tokens=120, at_once=None if size == "auto" else int(size))
        return
    for photo in photos:
        reply = engine.chat([dict(role="system", content=rules), dict(role="user", content="Lee esta etiqueta.")], images=[photo], max_tokens=120)
        reply.text  # noqa: B018 - espera a que termine
        yield reply


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("photos", type=Path, help="Carpeta con las fotos")
    p.add_argument("rules", type=Path, help="Texto con las instrucciones")
    p.add_argument("--list", type=Path, help="JSON con los nombres, en orden")
    p.add_argument("--sizes", default="chat,4,auto")
    a = p.parse_args()
    while (b := getattr(psutil, "sensors_battery", lambda: None)()) and not b.power_plugged:
        print("Conecta el cargador: sin él la medida no vale.", flush=True)
        time.sleep(5)
    names = json.loads(a.list.read_text(encoding="utf-8")) if a.list else sorted(x.name for x in a.photos.iterdir())
    photos = [Image.open(a.photos / n).convert("RGB") for n in names]
    rules, out, low, on = a.rules.read_text(encoding="utf-8"), ROOT / "artifacts" / "juntas" / time.strftime("%Y%m%d-%H%M%S.json"), [1e9], [True]
    out.parent.mkdir(parents=True, exist_ok=True)

    def watch():
        while on[0]:
            low[0] = min(low[0], psutil.virtual_memory().available / 2**30)
            time.sleep(0.25)

    threading.Thread(target=watch, daemon=True).start()
    rows = []
    with Engine(a.model, pace="ultra", context=8192) as engine:
        list(engine.batch("Lee esta etiqueta.", images=photos[:1], system=rules, max_tokens=120))  # la primera carga expertos: no cuenta
        for size in a.sizes.split(","):
            low[0], begin, model = 1e9, time.perf_counter(), engine._chat.model
            before = dict(model.times)
            said = []
            for i, answer in enumerate(ask(engine, size, photos, rules)):
                said.append(dict(foto=names[i], texto=answer.text, tokens=answer.tokens if size != "chat" else answer.stats["tokens"], a_los=round(time.perf_counter() - begin, 1)))
                print(f"  {size}, {i + 1}/{len(photos)}: {answer.text[:110]!r}", flush=True)
            took = time.perf_counter() - begin
            row = dict(a_la_vez=size, segundos=round(took, 1), por_foto=round(took / len(photos), 2), palabras=statistics.mean(r["tokens"] for r in said), ram_libre_gib=round(low[0], 2))
            row.update(partes={k: round(v - before.get(k, 0), 1) for k, v in model.times.items()}, tarjeta=str(getattr(model, "gpu_error", "") or "bien"), dichos=said)
            rows.append(row)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print({k: v for k, v in row.items() if k != "dichos"}, flush=True)
    on[0] = False
    print("\nFotos a la vez, segundos por foto y RAM libre mínima:")
    for row in rows:
        same = sum(x["texto"] == y["texto"] for x, y in zip(row["dichos"], rows[0]["dichos"], strict=True))
        print(f"{row['a_la_vez']:>5} {row['por_foto']:>7} s {row['ram_libre_gib']:>6} GiB  iguales a la primera: {same}/{len(photos)}")
    print("Listo. Resultados en", out)


if __name__ == "__main__":
    main()
