"""Descarga los modelos de voz que falten y los compara: errores, velocidad y RAM.

    python scripts/comparar_voces.py [whisper-small whisper-large-v3-turbo ...]
"""

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from kiboengine.app.library import CATALOG, MARK, Library, folder_bytes
from kiboengine.voz import RATE, Whisper, load_wav

HERE = Path(__file__).resolve().parents[1]
SOUNDS = HERE / "artifacts" / "voz"


def fetch(library, card):
    """La misma descarga que hace la aplicación: si se corta, sigue donde iba."""
    folder = library.path(card["id"])
    if folder.is_dir() and not (folder / MARK).exists():
        return
    free = shutil.disk_usage(library.models).free / 1e9
    if free < card["gb"] + 10:
        raise SystemExit(f"Hacen falta {card['gb'] + 10:.0f} GB libres y quedan {free:.0f}")
    folder.mkdir(exist_ok=True)
    (folder / MARK).write_text(json.dumps(dict(sources=card["sources"], id=card["id"], gb=card["gb"])), encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-B", "-m", "kiboengine.app.fetch", str(folder.parent), card["id"]], cwd=HERE)
    while process.poll() is None:
        print(f"\rDescargando {card['name']}: {folder_bytes(folder) / 1e9:.2f} de {card['gb']:.1f} GB   ", end="", flush=True)
        time.sleep(1)
    print()
    if process.returncode or (folder / MARK).exists():
        raise SystemExit("La descarga se interrumpió. Vuelve a abrir este archivo y seguirá donde iba.")


def wrong(want, got):
    """Palabras mal, de más o de menos."""
    a, b = (re.findall(r"\w+", x.lower()) for x in (want, got))
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1], len(a)


def main():
    library = Library(HERE / "models", HERE / "carpetas.json")
    names = sys.argv[1:] or ["whisper-small", "whisper-large-v3-turbo"]
    for name in names:
        fetch(library, next(c for c in CATALOG if c["id"] == name))
    cores, out = psutil.cpu_count(logical=False) or 2, []
    for name in ["whisper-base", *names]:
        if not library.path(name).is_dir():
            continue
        folder = library.ready(name, "oido")[0]
        for threads in dict.fromkeys((max(2, cores // 2), max(2, cores - 1))):
            t = time.perf_counter()
            with Whisper(folder, threads) as m:
                print(f"\n{name}, {threads} hilos. Abrir: {time.perf_counter() - t:.1f} s. RAM: {psutil.Process().memory_info().rss / 1e6:.0f} MB")
                for path in sorted(SOUNDS.glob("*.wav")):
                    if not path.with_suffix(".txt").exists():
                        continue
                    audio, times = load_wav(path), []
                    for _ in range(3):
                        t = time.perf_counter()
                        text = " ".join(p[2] for p in m.transcribe(audio, "es")[1])
                        times.append(time.perf_counter() - t)
                    bad, total = wrong(path.with_suffix(".txt").read_text(encoding="utf-8"), text)
                    out.append(dict(modelo=name, hilos=threads, audio=path.stem, segundos=round(len(audio) / RATE, 1), tarda=[round(x, 3) for x in times], errores=bad, palabras=total, ram_mb=round(psutil.Process().memory_info().rss / 1e6), texto=text))
                    print(f"  {path.stem}: {len(audio) / RATE:.1f} s en {min(times):.2f} s, {bad} de {total} palabras mal", flush=True)
                    (SOUNDS / "comparacion.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
