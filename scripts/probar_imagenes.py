"""Prueba las imágenes con Gemma 4 26B: descarga la parte que ve si falta, y mide. No borra nada."""

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from kiboengine import Engine  # noqa: E402
from kiboengine.kit import vista  # noqa: E402

MODEL = ROOT / "models" / "gemma-4-26B-A4B-it-qat-q4_0-gguf"
REPO, NAME = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B-it-mmproj.gguf"


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def draw(folder):
    """Imágenes con respuesta conocida."""
    folder.mkdir(parents=True, exist_ok=True)
    a = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(a)
    for i in range(3):
        d.ellipse((60 + 200 * i, 80, 200 + 200 * i, 220), fill="red")
    for i in range(2):
        d.rectangle((60 + 200 * i, 340, 200 + 200 * i, 480), fill="blue")
    a.save(folder / "figuras.png")
    b = Image.new("RGB", (1000, 640), "white")
    d = ImageDraw.Draw(b)
    d.text((60, 30), "Ventas por mes", fill="black", font=font(40))
    for i, (name, value) in enumerate((("Enero", 120), ("Febrero", 310), ("Marzo", 245))):
        x = 120 + 280 * i
        d.rectangle((x, 560 - value, x + 160, 560), fill="seagreen")
        d.text((x + 40, 515 - value), str(value), fill="black", font=font(34))
        d.text((x + 10, 575), name, fill="black", font=font(34))
    b.save(folder / "ventas.png")
    return folder


class Watch(threading.Thread):
    """La menor RAM libre mientras trabaja."""

    def __init__(self):
        super().__init__(daemon=True)
        self.low, self.on = 1e9, True
        self.start()

    def run(self):
        while self.on:
            self.low = min(self.low, psutil.virtual_memory().available / 2**30)
            time.sleep(0.25)


def main():
    if not any(MODEL.glob("*mmproj*.gguf")):
        from huggingface_hub import hf_hub_download

        print("Descargando la parte que ve imágenes, 1,2 GB", flush=True)
        hf_hub_download(REPO, NAME, local_dir=MODEL)
    out = ROOT / "artifacts" / "imagenes" / time.strftime("%Y%m%d-%H%M%S")
    photos, rows = draw(out / "fotos"), []

    def ask(engine, title, *args, **more):
        begin = time.perf_counter()
        try:
            reply = engine.chat(*args, max_tokens=250, **more)
            text = reply.text
            row = dict(prueba=title, texto=text, total_s=round(time.perf_counter() - begin, 1), **reply.stats)
        except Exception as exc:  # noqa: BLE001 - la prueba sigue con lo demás
            row = dict(prueba=title, error=repr(exc))
        row["donde"] = engine.info["where"]
        rows.append(row)
        (out / "resultado.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    for pace in "normal", "ultra":
        watch = Watch()
        with Engine(MODEL, pace=pace, context=16384) as engine:
            ask(engine, f"{pace}: solo texto", "Di en una frase qué es un átomo.")
            ask(engine, f"{pace}: figuras", "¿Cuántos círculos y cuántos cuadrados hay, y de qué color?", images=[photos / "figuras.png"])
            ask(engine, f"{pace}: gráfico", "¿Qué mes vendió más y cuánto suman los tres meses?", images=[photos / "ventas.png"])
            if pace == "normal":
                begin = time.perf_counter()
                try:
                    job = engine.run("Mira ventas.png y dime cuánto se vendió en marzo.", vista(photos), max_steps=4, max_tokens=400)
                    steps = [(kind, what.name, what.error) for kind, what in job.events() if kind in ("call", "result")]
                    rows.append(dict(prueba="agente", pasos=steps, texto=job.text, total_s=round(time.perf_counter() - begin, 1)))
                except Exception as exc:  # noqa: BLE001
                    rows.append(dict(prueba="agente", error=repr(exc)))
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        watch.on = False
        rows.append(dict(prueba=f"{pace}: menor RAM libre", gib=round(watch.low, 2)))
        (out / "resultado.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Terminado. Resultados en {out}")


if __name__ == "__main__":
    main()
