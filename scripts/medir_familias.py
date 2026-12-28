"""Descarga modelos GGUF de otras familias, uno a uno, y los mide con el modo general.

Antes de cada descarga comprueba el espacio. Si falta, ofrece borrar los que descargó esta misma prueba; nunca otros.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiboengine.app.library import consult  # noqa: E402

MODELS = {
    "GLM-4.7-Flash": "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/blob/main/GLM-4.7-Flash-Q4_K_M.gguf",
    "Qwen 3.6 35B": "https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/blob/main/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    "Qwen3-Next 80B": "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF/blob/main/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf",
}
SPARE = 5e9  # lo que se deja libre en el disco
LIST = ROOT / "artifacts" / "general" / "descargados.txt"  # solo lo que bajó esta prueba


def mine():
    names = LIST.read_text(encoding="utf-8").split("\n") if LIST.exists() else []
    return [n for n in names if n and (ROOT / "models" / n).is_dir()]


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0


p = argparse.ArgumentParser()
p.add_argument("--solo", nargs="*", default=list(MODELS), choices=list(MODELS))
a = p.parse_args()
for title in a.solo:
    print(f"\n##### {title}", flush=True)
    try:
        card = consult(MODELS[title])
    except ValueError as exc:
        print("No se puede usar:", exc)
        continue
    to, need = ROOT / "models" / card["id"], card["gb"] * 1e9
    print(f"{card['gb']} GB. {card['advice']}")
    done = to / ".completo"
    if not done.exists():
        missing = need - size(to) + SPARE - shutil.disk_usage(ROOT).free
        old = [n for n in mine() if n != card["id"]]
        if missing > 0 and old and sum(size(ROOT / "models" / n) for n in old) >= missing:
            print("Falta sitio. Esta prueba descargó antes: " + ", ".join(old))
            if input("¿Lo borro para seguir? Escribe si o no: ").strip().lower() in ("si", "sí", "s"):
                for n in old:
                    shutil.rmtree(ROOT / "models" / n)
                missing = need - size(to) + SPARE - shutil.disk_usage(ROOT).free
        if missing > 0:
            print(f"No cabe: faltan {missing / 1e9:.0f} GB libres. No se ha descargado nada")
            continue
        from huggingface_hub import snapshot_download

        LIST.parent.mkdir(parents=True, exist_ok=True)
        if not to.exists():
            with LIST.open("a", encoding="utf-8") as f:
                f.write(card["id"] + "\n")
        for s in card["sources"]:
            snapshot_download(s["repo"], local_dir=to, allow_patterns=s["allow"], ignore_patterns=s.get("ignore"))
        done.write_text("ok")
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "medir_general.py"), str(to), "--solo", "general-ultra", "general", "fabrica"], cwd=ROOT, check=False)
print("\nTodo listo")
