"""Mide la voz a texto en este PC y deja probarla con el micrófono (solo en Windows).

    python scripts/medir_voz.py MODELO [CARPETA CON WAV]
"""

import json
import sys
import time
from pathlib import Path

import psutil

from kiboengine.voz import RATE, Whisper, load_wav

HERE = Path(__file__).resolve().parents[1]


def record(path):
    """Graba con el micrófono de Windows hasta que se pulse Enter."""
    import ctypes

    def tell(text):
        code = ctypes.windll.winmm.mciSendStringW(text, None, 0, None)
        if code:
            why = ctypes.create_unicode_buffer(200)
            ctypes.windll.winmm.mciGetErrorStringW(code, why, 200)
            raise OSError(why.value)

    tell("open new type waveaudio alias kibo")
    try:
        tell("set kibo time format ms bitspersample 16 channels 1 samplespersec 16000 bytespersec 32000 alignment 2")
        tell("record kibo")
        input("Grabando. Habla y pulsa Enter para terminar. ")
        tell("stop kibo")
        path.unlink(missing_ok=True)
        tell(f'save kibo "{path}"')
    finally:
        ctypes.windll.winmm.mciSendStringW("close kibo", None, 0, None)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    model, sounds = Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "artifacts" / "voz"
    cores, out = psutil.cpu_count(logical=False) or 2, []
    for threads in dict.fromkeys((max(1, cores // 2), max(1, cores - 1))):
        t = time.perf_counter()
        with Whisper(model, threads) as m:
            print(f"\n{threads} hilos. Abrir el modelo: {time.perf_counter() - t:.1f} s")
            for path in sorted(sounds.glob("*.wav")):
                audio, times = load_wav(path), []
                for _ in range(4):
                    t = time.perf_counter()
                    _, parts = m.transcribe(audio, "es")
                    times.append(time.perf_counter() - t)
                best = min(times)
                out.append(dict(hilos=threads, audio=path.name, segundos=round(len(audio) / RATE, 1), tarda=[round(x, 3) for x in times], texto=" ".join(p[2] for p in parts)))
                print(f"  {path.name}: {len(audio) / RATE:.1f} s de audio en {best:.2f} s, {len(audio) / RATE / best:.0f} veces más rápido que hablar", flush=True)
    folder = HERE / "artifacts" / "voz"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "medida.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if sys.platform != "win32":
        return
    with Whisper(model) as m:
        while input("\nPulsa Enter para probar con tu voz, o escribe n y Enter para salir: ").strip().lower() != "n":
            path = folder / "tu-voz.wav"
            try:
                record(path)
                audio, t = load_wav(path), time.perf_counter()
                language, parts = m.transcribe(audio)
            except (OSError, ValueError) as exc:
                print(f"No se pudo grabar: {exc}")
                continue
            print("\n" + ("\n".join(p[2] for p in parts) or "No oí a nadie hablar. Revisa el micrófono."))
            print(f"({len(audio) / RATE:.1f} s de audio en {time.perf_counter() - t:.2f} s, idioma {language})")
        (folder / "tu-voz.wav").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
