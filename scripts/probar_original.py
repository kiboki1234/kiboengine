"""Dolphin Mistral 24B Venice sin comprimir, con el comprimido escribiendo el borrador.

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
CANDIDATES = ["Qwen3-Next-80B-A3B-Instruct-Q4_K_M", "Qwen_Qwen3.6-35B-A3B-Q4_K_M"]
models = ROOT / "models"
small, to = models / "Dolphin-Mistral-24B-Venice-IQ4_XS", models / "Dolphin-Mistral-24B-Venice-Edition"


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else 0


if not (small / ".completo").exists():
    sys.exit("Falta el modelo comprimido. Abre antes DOLPHIN.cmd")
if not (to / ".completo").exists():
    missing = 48.1e9 - size(to) + SPARE - shutil.disk_usage(ROOT).free
    chosen = []
    for name in CANDIDATES:
        if missing - sum(size(models / n) for n in chosen) <= 0:
            break
        if (models / name).is_dir() and not (models / name / "origen.json").exists():
            chosen.append(name)
    if missing > 0:
        if sum(size(models / n) for n in chosen) < missing:
            sys.exit(f"Faltan {missing / 1e9:.0f} GB libres y no basta con borrar los modelos de las pruebas. No se ha tocado nada")
        print("\nEl original ocupa 48 GB y no cabe. Para hacerle sitio hay que borrar para siempre:")
        for n in chosen:
            print(f"   {n}, {size(models / n) / 1e9:.0f} GB")
        print("Se puede volver a descargar. Los demás modelos no se tocan.")
        if input("Escribe BORRAR para seguir, o cualquier otra cosa para salir: ").strip() != "BORRAR":
            sys.exit("No se ha borrado nada")
        for n in chosen:
            shutil.rmtree(models / n)
    from huggingface_hub import snapshot_download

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
