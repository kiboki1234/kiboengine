"""Mide Unlimited-OCR en este equipo: con tarjeta y sin ella, página entera y con detalle."""

import json
import sys
import time
from pathlib import Path

from PIL import Image

from kiboengine.ocr import Ocr, clean
from kiboengine.swarm import settings

root, image = Path(sys.argv[1]), Image.open(sys.argv[2])
out = Path("artifacts/ocr") / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True, exist_ok=True)
rows = []
for name, gpu, detail, turns in (("tarjeta", None, False, 2), ("tarjeta-detalle", None, True, 1), ("procesador", 0, False, 1)):
    print(f"\n=== {name} ===", flush=True)
    row = dict(prueba=name)
    try:
        with Ocr(root, context=16384, **settings(root, "normal", gpu_mib=gpu)) as m:
            for turn in range(1, turns + 1):  # la segunda página ya encuentra el modelo en la memoria
                t, marks = time.perf_counter(), {}

                def step(part, done, total):
                    marks[part] = time.perf_counter() - t
                    print(f"\r{part} {100 * done // total} %   ", end="", flush=True)

                ids, first = [], None
                for token in m.read(image, detail=detail, limit=2000, progress=step):
                    first = first or time.perf_counter()
                    ids.append(token)
                end = time.perf_counter()
                raw = m.tokenizer_decode(ids)
                (out / f"{name}-{turn}.txt").write_text(raw, encoding="utf-8")
                row[f"pagina{turn}"] = dict(mirar=marks["mirar"], leer=marks["leer"] - marks["mirar"], tokens=len(ids), por_segundo=(len(ids) - 1) / (end - first), total=end - t)
                print("\r", {k: round(v, 2) for k, v in row[f"pagina{turn}"].items()}, flush=True)
            print(clean(raw))
    except Exception as error:  # una prueba que falla no impide las demás
        row["error"] = repr(error)
        import traceback

        (out / f"{name}-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("ERROR", error)
    rows.append(row)
    (out / "resultados.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
print("\nListo. Resultados en", out)
