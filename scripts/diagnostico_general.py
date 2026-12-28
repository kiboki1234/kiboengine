"""Por qué no arranca llama.cpp: mira el proceso atascado, si lo hay, y prueba varias formas de abrirlo. No carga modelos."""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiboengine import general  # noqa: E402

out = (ROOT / "artifacts" / "general" / f"diagnostico-{time.strftime('%Y%m%d-%H%M%S')}.txt").open("w", encoding="utf-8")


def say(text):
    print(text[:300], flush=True)
    out.write(text + "\n")
    out.flush()


def look(p):
    """Qué está haciendo un proceso: procesador, hilos y las bibliotecas que llegó a cargar."""
    try:
        a = p.cpu_times()
        time.sleep(2)
        b, io = p.cpu_times(), p.io_counters()
        say(f"  procesador {b.user + b.system - a.user - a.system:.1f} de 2 s, {p.num_threads()} hilos, {p.memory_info().rss >> 20} MiB, leídos {io.read_bytes >> 20} MiB, prioridad {p.nice()}")
        names = [Path(m.path).name for m in p.memory_maps(grouped=True) if m.path.lower().endswith((".dll", ".exe"))]
        out.write("  módulos: " + ", ".join(names) + "\n")
    except (psutil.Error, OSError) as exc:
        say(f"  no se pudo mirar: {exc}")


stuck = [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "llama-server.exe"]
say(f"Procesos de llama.cpp abiertos: {len(stuck)}")
for p in stuck:
    say(f"PID {p.pid}")
    look(p)

new = general.engine()
quiet = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
names = sorted({p.info["name"] for p in psutil.process_iter(["name"]) if any(w in (p.info["name"] or "").lower() for w in ("rtss", "afterburner", "obs", "overlay", "nvidia share", "gamebar"))})
say("Programas que se dibujan sobre otros: " + (", ".join(names) or "ninguno"))
ways = {k: {**os.environ, **v} for k, v in general.WAYS.items()}
cases = (
    ("sin tarjeta", new, quiet, ways["ninguna"], False),
    ("solo NVIDIA, sin capturadores", new, quiet, ways["nvidia"], True),
    ("todas las tarjetas, sin capturadores", new, quiet, ways["todas"], False),
    ("como estaba, con capturadores", new, quiet, None, False),
)
for name, program, options, env, leash in cases:
    if not program or not Path(program).is_file():
        say(f"\n{name}: no está")
        continue
    begin = time.perf_counter()
    log = ROOT / "artifacts" / "general" / "salida.tmp"
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen([str(program), "--list-devices"], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, cwd=Path(program).parent, env=env, **options)
        job = general.leash(p) if leash else None
        try:
            code = p.wait(25)
            say(f"\n{name}: terminó en {time.perf_counter() - begin:.1f} s, código {code}")
        except subprocess.TimeoutExpired:
            say(f"\n{name}: ATASCADO")
            look(psutil.Process(p.pid))
            p.kill()
            time.sleep(2)
            if p.poll() is None:
                say("  no se deja cerrar: el controlador lo retiene. Las pruebas siguientes no serían fiables")
                break
    say(log.read_text(encoding="utf-8", errors="replace")[-1500:].strip())
say("\nListo")
