"""Leer un texto largo con los núcleos tensoriales apagados y encendidos: velocidad, bits y palabras.

    python scripts/medir_tensor.py models/Qwen_Qwen3.6-35B-A3B-Q4_K_M

Abre el modelo cuatro veces, cada una en su proceso (apagado, encendido, encendido, apagado), para que lo que Windows
guarda del disco no favorezca a ninguno.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LONG, WORDS = int(os.environ.get("LARGO", 2400)), 80


def once(root, text, out, library=None):
    from kiboengine.dialog import load_tokenizer
    from kiboengine.swarm import open_model, settings

    on, options = os.environ["KIBO_TENSOR"] == "1", settings(root, "ultra")
    if library:  # en las pruebas: una tarjeta simulada
        options.update(library=library, cache_mib=20, gpu_mib=None, awake=False, threads=2)
        ids = np.random.default_rng(4).integers(0, 300, LONG).tolist()
    else:
        words = load_tokenizer(root)
        ids = words.encode(Path(text).read_text(encoding="utf-8")).ids[:LONG]
    row = dict(tensor=on, tokens=len(ids))
    with open_model(root, context=LONG + 200, look=1, **options) as m:
        crew = m.card.crew if m.card else None
        row.update(encendido=bool(m.integers), tarjeta=crew is not None, pesado=getattr(m, "weighed", None), desde=m.few, sitios=m.card.slots if m.card else 0)
        m.forward(ids[:64])  # el primer arranque no cuenta
        m.reset()
        logits, times = [], []
        for _ in range(2):  # la segunda, con los expertos más usados ya en memoria
            m.reset()
            before, t = dict(m.times), time.perf_counter()
            last = m.forward(ids).copy()
            times.append(round(time.perf_counter() - t, 2))
            row["partes"] = {k: round(v - before.get(k, 0), 2) for k, v in m.times.items() if isinstance(v, (int, float))}
        logits.append(last)
        said, t = [], time.perf_counter()
        for _ in range(WORDS):
            said.append(int(logits[-1].argmax()))
            logits.append(m.forward([said[-1]]).copy())
        row.update(leer_s=times, leer_tokens_s=[round(len(ids) / s, 1) for s in times], escribir_tokens_s=round(WORDS / (time.perf_counter() - t), 2), dicho=said, error=m.gpu_error)
        if on and m.integers and out.stem.endswith("1"):  # el mismo principio con la tarjeta y sin ella
            some = ids[:600]
            m.reset()
            here = m.forward(some).copy()
            m.reset()
            m.lose_card("apagada a propósito")
            row["mismos_bits_sin_tarjeta"] = m.forward(some).tobytes() == here.tobytes()
        if not library:
            row["texto"] = words.decode(said)
    np.save(out.with_suffix(".npy"), np.stack(logits))
    out.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    root, library = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None
    if sys.argv[-1] == "--hijo":
        return once(root, sys.argv[3], Path(sys.argv[4]), None if library == "-" else library)
    import psutil

    while (b := getattr(psutil, "sensors_battery", lambda: None)()) and not b.power_plugged and not library:
        print("Conecta el cargador: sin él la medida no vale.", flush=True)
        time.sleep(5)
    folder = Path(os.environ.get("SALIDA", ROOT / "artifacts" / "tensor")) / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    text = folder / "texto.txt"
    text.write_text("\n\n".join((ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "MOTOR.md", "docs/MOTOR.md") if (ROOT / n).exists()), encoding="utf-8")
    rows = {}
    for name, on in (("no1", 0), ("si1", 1), ("si2", 1), ("no2", 0)):
        print(f"Tensor {'encendido' if on else 'apagado'}: abriendo el modelo y leyendo dos veces…", flush=True)
        out = folder / f"{name}.json"
        code = subprocess.run([sys.executable, "-B", __file__, str(root), library or "-", str(text), str(out), "--hijo"], env=dict(os.environ, KIBO_TENSOR=str(on))).returncode
        if code:
            print("FALLÓ con código", code)
            return
        r = rows[name] = json.loads(out.read_text(encoding="utf-8"))
        print("  ", {k: v for k, v in r.items() if k not in ("dicho", "texto", "partes")}, flush=True)
        print("   partes:", r["partes"], flush=True)
    get = lambda name: np.load(folder / f"{name}.npy")  # noqa: E731
    no, si, again = get("no1"), get("si1"), get("si2")
    print("\nEncendido de verdad:", all(rows[n]["encendido"] for n in ("si1", "si2")))
    print("Mismos bits en las dos aperturas: apagado", no.tobytes() == get("no2").tobytes(), "| encendido", si.tobytes() == again.tobytes())
    print("Encendido, mismos bits con la tarjeta y solo con el procesador:", rows["si1"].get("mismos_bits_sin_tarjeta"))
    print("Diferencia relativa tras leer:", f"{np.abs(no[0] - si[0]).max() / np.abs(no[0]).max():.1e}")
    a, b = rows["no1"]["dicho"], rows["si1"]["dicho"]
    print("Palabras iguales antes de separarse:", next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a)), "de", len(a))
    for i, what in enumerate(("primera lectura", "segunda lectura")):
        off, on = (sum(rows[n + k]["leer_s"][i] for k in "12") / 2 for n in ("no", "si"))
        print(f"{what}: apagado {off:.1f} s, encendido {on:.1f} s: {off / on:.2f} veces")
    print("Listo. Resultados en", folder)


if __name__ == "__main__":
    main()
