"""Descarga Dolphin Mistral 24B Venice comprimido y lo mide de varias formas. No borra nada."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO = "bartowski/cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-GGUF"
FILE = "cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-IQ4_XS.gguf"
SMALL = "alamios/Mistral-Small-3.1-DRAFT-0.5B-GGUF"  # 0,5 GB: propone palabras para que el grande las compruebe
SPARE = 5e9

to = ROOT / "models" / "Dolphin-Mistral-24B-Venice-IQ4_XS"
free = shutil.disk_usage(ROOT).free
have = (to / FILE).stat().st_size if (to / FILE).exists() else 0
if free + have < 12.8e9 + 0.6e9 + SPARE:
    sys.exit(f"No cabe: hay {free / 1e9:.0f} GB libres y hacen falta 18. No se ha descargado nada")
print("Descargando el modelo, 12,8 GB. Si se corta, vuelve a abrir este archivo y continúa", flush=True)
hf_hub_download(REPO, FILE, local_dir=to)
names = ["fabrica", "general", "general-ultra", "conversacion-8bits", "repeticiones"]
try:
    files = [f for f in HfApi().list_repo_files(SMALL) if f.endswith(".gguf")]
    pick = next((f for q in ("Q8_0", "q8_0", "Q6_K", "f16", "F16") for f in files if q in f), files[0])
    print("Descargando el ayudante:", pick, flush=True)
    hf_hub_download(SMALL, pick, local_dir=to / "borrador")
    names += ["borrador-gpu-6", "borrador-cpu-6", "borrador-gpu-12"]
except Exception as exc:  # noqa: BLE001 - se mide sin él
    print("Sin ayudante:", exc, flush=True)
(to / ".completo").write_text("ok")
sys.exit(subprocess.run([sys.executable, "-B", str(ROOT / "scripts/medir_general.py"), str(to), "--solo", *names], cwd=ROOT, check=False).returncode)
