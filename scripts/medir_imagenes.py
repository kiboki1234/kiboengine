"""En qué se va el tiempo de una imagen con Gemma 4 26B, y qué reparto la mira antes. No descarga ni borra nada."""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ["LLAMA_ARG_LOG_VERBOSITY"] = "5"

import psutil  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from probar_imagenes import MODEL, draw, font  # noqa: E402

from kiboengine import general, mirar  # noqa: E402
from kiboengine.tuning import read_gpu  # noqa: E402

WAYS = [  # nombre, modo, tokens de conversación, leer antes el archivo, quitar o poner argumentos
    ("nuevo-ultra", "ultra", 32768, True, None),
    ("nuevo-ultra-sin-lectura", "ultra", 32768, False, None),
    ("nuevo-normal", "normal", 32768, True, None),
    ("palabras-en-tarjeta", "ultra", 32768, True, "tabla"),
    ("nuevo-ultra-otra-vez", "ultra", 32768, True, None),
]


def receipt(path):
    """Letra pequeña, como la foto de un recibo."""
    page = Image.new("RGB", (900, 1200), "white")
    d = ImageDraw.Draw(page)
    lines = ["FERRETERIA EL TORNILLO", "Factura 0047-2291", "Fecha: 14/11/2026", "", "3 brochas        7,50", "1 martillo      12,80", "2 cajas clavos   4,60", "", "Subtotal        24,90", "IVA 15 %         3,74", "TOTAL           28,64"]
    for i, line in enumerate(lines):
        d.text((90, 80 + 62 * i), line, fill="black", font=font(26))
    page.save(path)


def looked(log):
    """De cada imagen, segundos en mirarla (la pieza) y en leerla (el modelo), según el registro de llama.cpp."""
    clock = lambda m: int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000  # noqa: E731
    see, read, start = [], [], None
    for line in log.splitlines():
        if not (m := re.match(r"(\d+)\.(\d+)\.(\d+)\.\d+ ", line)):
            continue
        if "encoding mtmd batch" in line:
            start = clock(m)
        elif start is not None and (d := re.search(r"image decoded .* in (\d+) ms", line)):
            see.append(round(clock(m) - start - int(d[1]) / 1000, 1))
            read.append(round(int(d[1]) / 1000, 1))
            start = None
    return see, read


def main():
    out = ROOT / "artifacts" / "imagenes" / time.strftime("medida-%Y%m%d-%H%M%S")
    photos, rows = draw(out / "fotos"), []
    receipt(photos / "recibo.png")
    log = (out / "registro.txt").open("w", encoding="utf-8")
    sys.stderr = log
    ours, warm, piece = general.arrange, general.warm, mirar.eyes(MODEL)
    if piece is None:
        return print("Falta la parte que ve imágenes: ejecuta antes GEMMA-IMAGENES.cmd")
    asks = [
        ("figuras", "¿Cuántos círculos y cuántos cuadrados hay, y de qué color?", "figuras.png"),
        ("recibo", "¿Cuál es el número de factura, la fecha y el total?", "recibo.png"),
        ("texto", "¿Por qué cambia la duración del día a lo largo del año? Explícalo en tres oraciones.", None),
    ]
    for name, pace, context, first_read, change in WAYS:
        print(f"\n=== {name} ===", flush=True)
        print(f"\n=== {name} ===", file=log, flush=True)
        general.warm = warm if first_read else lambda *_: []

        def arrange(*a, change=change, **k):
            args, setup = ours(*a, **k)
            if change == "tabla" and "--override-tensor" in args:
                at = args.index("--override-tensor")
                del args[at : at + 2]
            return args, setup

        general.arrange = arrange
        before, low, over = read_gpu(), [1e9], threading.Event()

        def sample(low=low, over=over):
            while not over.wait(0.25):
                low[0] = min(low[0], psutil.virtual_memory().available / 2**30)

        row, chat = dict(name=name, free_gib=round(psutil.virtual_memory().available / 2**30, 2)), None
        threading.Thread(target=sample, daemon=True).start()
        try:
            begin = time.perf_counter()
            chat = general.GeneralChat(MODEL, context, lambda **_: None, pace, False, piece)
            row.update(load_s=round(time.perf_counter() - begin, 1), context=chat.context, eyes_card=chat.setup.get("eyes_card"))
            for title, question, photo in asks:
                ask = dict(role="user", content=question)
                if photo:
                    ask["images"] = [mirar.picture(photos / photo)]
                begin, first, count, text = time.perf_counter(), None, 0, ""
                for piece_ in chat.answer([ask], 120, "low"):
                    first = first or time.perf_counter()
                    count += 1
                    text += piece_[1] if piece_ and piece_[0] == "text" else ""
                end = time.perf_counter()
                row[title] = dict(first_s=round(first - begin, 1), tokens=count, speed=round((count - 1) / max(1e-6, end - first), 2), text=text)
                print(f"{title}: empieza en {row[title]['first_s']} s, {row[title]['speed']} tokens/s. {text[:150]}", flush=True)
            now = read_gpu()
            row["video_gb"] = round(now["used"] - before["used"], 1) if now and before else None
        except Exception as exc:  # noqa: BLE001 - se sigue con las demás
            row["error"] = repr(exc)
            print("ERROR:", exc, flush=True)
        finally:
            if chat:
                chat.close()
            over.set()
        row["left_gib"] = round(low[0], 2)
        log.flush()
        part = (out / "registro.txt").read_text(encoding="utf-8", errors="replace").rsplit(f"=== {name} ===", 1)[-1]
        row["mirar_s"], row["leer_s"] = looked(part)
        rows.append(row)
        (out / "resultado.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        time.sleep(4)
    print("\nListo. Resultados en", out)


if __name__ == "__main__":
    main()
