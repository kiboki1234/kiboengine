"""Descarga Qwen3 30B en GGUF de 4 bits, si no está, y mide su velocidad con KiboEngine."""

import json
import shutil
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiboengine.app.library import CATALOG  # noqa: E402

card = next(c for c in CATALOG if c["id"] == "Qwen3-30B-A3B-Instruct-2507-GGUF")
to = ROOT / "models" / card["id"]
mark = to / ".completo"
if not mark.exists():
    from huggingface_hub import HfApi, snapshot_download

    plan, need = [], 0
    for s in card["sources"]:
        files = [f for f in HfApi().model_info(s["repo"], files_metadata=True).siblings if any(fnmatch(f.rfilename, p) for p in s["allow"]) and not any(fnmatch(f.rfilename, p) for p in s.get("ignore", ()))]
        need += sum(f.size or 0 for f in files)
        plan.append((s["repo"], [f.rfilename for f in files]))
    if not any(n.endswith(".gguf") for _, names in plan for n in names):
        raise SystemExit("La página del modelo ya no tiene el archivo esperado")
    have = sum(p.stat().st_size for p in to.rglob("*") if p.is_file()) if to.exists() else 0
    free = shutil.disk_usage(ROOT).free
    print(f"Descarga: {need / 1e9:.1f} GB. Libres en el disco: {free / 1e9:.1f} GB")
    if free < need - have + 5e9:
        raise SystemExit(f"Falta espacio: libera {(need - have + 5e9 - free) / 1e9:.0f} GB y vuelve a abrir este archivo. No se ha descargado nada")
    for repo, names in plan:
        snapshot_download(repo, local_dir=to, allow_patterns=names)
    mark.write_text("ok")
out = ROOT / "artifacts" / "qwen30" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
question = "¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres oraciones."
long = (ROOT / "README.md").read_text(encoding="utf-8")[:8000] + "\n\nResume este texto en tres oraciones."
cases = (
    ("tarjeta", question, 200, ["--pace", "normal"]),
    ("tarjeta-ultra", question, 200, ["--pace", "ultra"]),
    ("lectura-tarjeta", long, 120, ["--pace", "normal", "--context", "6000"]),
    ("lectura-procesador", long, 120, ["--pace", "normal", "--context", "6000", "--gpu-mib", "0"]),
)
for name, prompt, count, more in cases:
    free = psutil.virtual_memory().available / 2**30
    print(f"\n=== {name} === RAM libre al empezar: {free:.1f} GiB", flush=True)
    with (out / "ram-libre.txt").open("a", encoding="utf-8") as f:
        f.write(f"{name} {free:.2f}\n")
    with (out / f"{name}-errores.txt").open("w", encoding="utf-8") as errors:
        done = subprocess.run([sys.executable, "-B", "-m", "kiboengine.swarm", str(to), "--prompt", prompt, "--new-tokens", str(count), "--metrics", str(out / f"{name}.json"), *more], cwd=ROOT, check=False, stderr=errors)
    if done.returncode:
        print("ERROR:", (out / f"{name}-errores.txt").read_text(encoding="utf-8", errors="replace")[-1500:])
for p in sorted(out.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"{p.stem}: {d['tokens_per_s']} tokens/s, {d['rss_peak_mib'] / 1024:.1f} GiB de RAM, {d['gpu_mib']} MiB de tarjeta, {d['prompt_tokens']} tokens leídos, primera palabra en {d['first_token_s']} s. {d['gpu_error'] or ''}")
print("\nListo. Resultados en", out)
