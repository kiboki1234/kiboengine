"""Lee documentos de ejemplo, cuenta los errores y hace que un agente responda con ellos.

    python scripts/probar_lector.py models/Unlimited-OCR models/gpt-oss-20b artifacts/ocr
"""

import json
import re
import sys
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import psutil

from kiboengine.kit import GUIA, lector

ocr, talker, home = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
truth = json.loads((home / "documentos.json").read_text(encoding="utf-8"))
out = home / time.strftime("lector-%Y%m%d-%H%M%S")
out.mkdir()
rows = []


def words(text):
    text = re.sub(r"[|#*]|-{3,}|<[^>]+>", " ", unicodedata.normalize("NFC", text))
    return text.split()


def save(row):
    rows.append(row)
    (out / "resultados.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(row, flush=True)


(read,) = lector(home / "documentos", ocr)
for key, right in [*truth.items(), ("letra-pequena.png", truth["letra-pequena.png"])]:
    name, _, page = key.partition("#")
    detail = any(r["documento"] == key for r in rows)
    begin = time.time()
    row = dict(documento=key, detalle=detail)
    try:
        said = read(archivo=name, pagina=int(page or 1), detalle=detail).rsplit("\n[", 1)[0]
        (out / f"{key.replace('#', '-')}{'-detalle' if detail else ''}.txt").write_text(said, encoding="utf-8")
        a, b = words(right), words(said)
        lost = Counter(a) - Counter(b)
        row.update(palabras=len(a), falladas=sum(lost.values()), cuales=list(lost)[:12], parecido=round(SequenceMatcher(None, " ".join(a), " ".join(b), False).ratio(), 4))
    except Exception as exc:  # una prueba que falla no impide las demás
        row["error"] = repr(exc)
    save(dict(row, segundos=round(time.time() - begin, 1)))

print("\nAhora el agente, con", talker.name, flush=True)
try:
    from kiboengine import Engine
    from kiboengine.agent import toolbox

    task = "En la carpeta hay un recibo y un contrato escaneado. ¿Cuánto se pagó en total en el recibo y qué día, y cuánto es el alquiler mensual, la garantía y el plazo del contrato?"
    with Engine(talker) as engine:
        times, least = {}, [psutil.virtual_memory().available]
        run = engine.run([dict(role="system", content=GUIA), dict(role="user", content=task)], tools=toolbox(home / "documentos", cambiar=False, ordenes=False, internet=False, ocr=ocr))
        begin = time.time()
        for kind, what in run.events():
            least[0] = min(least[0], psutil.virtual_memory().available)
            if kind == "call":
                times[what.id] = time.time()
                print("\n·", what.name, what.arguments, flush=True)
            elif kind == "result":
                times[what.id] = round(time.time() - times[what.id], 1)
                print("  ", times[what.id], "s", (what.error or what.result)[:100].replace("\n", " "), flush=True)
            elif kind == "text":
                print(what, end="", flush=True)
        save(dict(documento="agente", respuesta=run.text, pasos=[dict(nombre=c.name, datos=c.arguments, segundos=times.get(c.id), error=c.error) for c in run.calls], segundos=round(time.time() - begin, 1), ram_libre_min=round(least[0] / 2**30, 2)))
except Exception as exc:
    import traceback

    traceback.print_exc()
    save(dict(documento="agente", error=repr(exc)))
print("\nListo. Resultados en", out)
