"""Dolphin Mistral 24B Venice: el comprimido sin tope de RAM, uno más pequeño que cabe entero, y el original con ese de borrador.

Pide permiso antes de borrar nada, y solo ofrece modelos que descargaron las pruebas y se pueden volver a bajar.
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = "dphn/Dolphin-Mistral-24B-Venice-Edition"
FILES = ["*.safetensors", "*.index.json", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
SPARE = 4e9
CANDIDATES = ["Qwen3-Next-80B-A3B-Instruct-Q4_K_M", "Qwen3-30B-A3B-Instruct-2507-GGUF"]
GGUF = "bartowski/cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-GGUF"
LIGHT = "cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-IQ3_XXS.gguf"  # 9,3 GB: cabe junto al original
models = ROOT / "models"
first, small, to = models / "Dolphin-Mistral-24B-Venice-IQ4_XS", models / "Dolphin-Mistral-24B-Venice-IQ3_XXS", models / "Dolphin-Mistral-24B-Venice-Edition"


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else 0


def measure(model, *names):
    mark = model / ".medido-31"  # si se corta la descarga, no se repite
    if not mark.exists() and subprocess.run([sys.executable, "-B", str(ROOT / "scripts/medir_general.py"), str(model), "--solo", *names], cwd=ROOT, check=False).returncode == 0:
        mark.write_text("ok")


todo = [(small, 9.3e9), (to, 48.1e9)]
if any(not (f / ".completo").exists() for f, _ in todo):
    missing = sum(max(0, n - size(f)) for f, n in todo if not (f / ".completo").exists()) + SPARE - shutil.disk_usage(ROOT).free
    chosen = []
    for name in CANDIDATES:
        if missing - sum(size(models / n) for n in chosen) <= 0:
            break
        if (models / name).is_dir() and not (models / name / "origen.json").exists():
            chosen.append(name)
    if missing > 0:
        if sum(size(models / n) for n in chosen) < missing:
            sys.exit(f"Faltan {missing / 1e9:.0f} GB libres y no basta con borrar los modelos de las pruebas. No se ha tocado nada")
        print("\nFaltan por descargar el original, 48 GB, y una versión comprimida de 9 GB, y no caben. Para hacerle sitio hay que borrar para siempre:")
        for n in chosen:
            print(f"   {n}, {size(models / n) / 1e9:.0f} GB")
        print("Se puede volver a descargar. Los demás modelos no se tocan.")
        if input("Escribe BORRAR para seguir, o cualquier otra cosa para salir: ").strip() != "BORRAR":
            sys.exit("No se ha borrado nada")
        for n in chosen:
            shutil.rmtree(models / n)
    if (first / ".completo").exists():
        print("\nPrimero, el comprimido que ya tienes, sin el tope de RAM", flush=True)
        measure(first, "general-ultra", "general")
    from huggingface_hub import hf_hub_download, snapshot_download

    if not (small / ".completo").exists():
        print("Descargando la versión de 9 GB", flush=True)
        hf_hub_download(GGUF, LIGHT, local_dir=small)
        (small / ".completo").write_text("ok")
    measure(small, "fabrica", "general", "general-ultra")

    print("Descargando el original, 48 GB. Si se corta, vuelve a abrir este archivo y continúa", flush=True)
    snapshot_download(REPO, local_dir=to, allow_patterns=FILES)
    (to / ".completo").write_text("ok")

out = ROOT / "artifacts" / "pareja" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
TESTS = {
    "corta": ("¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres oraciones.", 120),
    "codigo": ("Escribe en Python una función que diga si un número es primo, con un ejemplo de uso. Solo el código.", 160),
}
with (out / "registro.txt").open("w", encoding="utf-8") as log:
    for name, (text, count) in TESTS.items():
        print(f"\n=== {name} ===", flush=True)
        command = [sys.executable, "-B", "-m", "kiboengine.pareja", str(to), str(small), "--prompt", text, "--new-tokens", str(count), "--metrics", str(out / f"{name}.json")]
        subprocess.run(command, cwd=ROOT, check=False, stderr=log)
print("\nListo. Resultados en", out)
