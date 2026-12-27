"""Compara Enjambre con llama.cpp en el mismo equipo, con los mismos tokens de entrada.

llama.cpp se ejecuta como servidor local y se consulta por HTTP en 127.0.0.1.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KIBO_DATE", "2026-12-22")  # la misma entrada todos los días
sys.path.insert(0, str(ROOT))
MIB = 2**20
QUESTION = "¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres oraciones."


class Watch:
    """RAM del proceso, RAM libre del equipo y lecturas del disco mientras dura una prueba."""

    def __init__(self, pid, disk):
        self.proc, self.disk = psutil.Process(pid), disk
        self.peak, self.free, self.stop = 0, psutil.virtual_memory().available, threading.Event()
        self.first = self.read()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def read(self):
        disks = psutil.disk_io_counters(perdisk=True) or {}
        chosen = [v for k, v in disks.items() if not self.disk or k == self.disk]
        return sum(v.read_bytes for v in chosen)

    def run(self):
        while not self.stop.wait(0.25):
            self.free = min(self.free, psutil.virtual_memory().available)
            try:
                self.peak = max(self.peak, self.proc.memory_info().rss)
            except psutil.Error:
                return

    def close(self):
        self.stop.set()
        self.thread.join()
        return dict(
            process_ram_peak_mib=self.peak // MIB,
            system_ram_free_min_mib=self.free // MIB,
            disk_read_gb=round((self.read() - self.first) / 1e9, 1),
        )


def swarm(args, name, extra):
    metrics = args.output / f"{name}.json"
    command = [sys.executable, "-B", "-m", "kiboengine.swarm", str(args.kibo), "--prompt", args.question]
    command += ["--new-tokens", str(args.tokens), "--metrics", str(metrics), *extra]
    proc = subprocess.Popen(command, cwd=ROOT)
    watch = Watch(proc.pid, args.disk)
    try:
        code = proc.wait(args.limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return dict(error=f"Superó {args.limit} s", **watch.close())
    usage = watch.close()
    if code:
        return dict(error=f"Código de salida {code}", **usage)
    data = json.loads(metrics.read_text("utf-8"))
    return dict(
        tokens=len(data["tokens"]),
        tokens_per_s=data["tokens_per_s"],
        prompt_s=data["first_token_s"],
        total_s=data["total_s"],
        text=data["text"],
        **{k: data.get(k) for k in ("hit_rate", "gb_per_token", "gpu_mib", "gpu_hits", "gpu_s", "gpu_error", "guesses", "guesses_right", "look_chance")},
        **{k: data.get(k) for k in ("cache_final_mib", "stage_s", "decode_s", "thread_read_s", "thread_compute_s")},
        **usage,
    )


# Sin el proxy de Windows: el servidor está en este mismo equipo.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe(exe, env, log):
    """Comprueba que llama.cpp arranca y qué tarjetas ve. Devuelve su respuesta o None."""
    try:
        done = subprocess.run(
            [str(exe), "--list-devices"],
            env=env,
            timeout=60,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        text, code = done.stdout.decode("utf-8", "replace"), done.returncode
    except subprocess.TimeoutExpired as exc:
        text, code = (exc.stdout or b"").decode("utf-8", "replace"), "colgado"
    except OSError as exc:
        text, code = str(exc), "no se pudo abrir"
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{exe}\nresultado: {code}\n{text}\n\n")
    return text if code == 0 else None


def choose(args, gpu):
    """Busca una forma de arrancar con CPU y otra con GPU. None si no hay."""
    log, base = args.output / "diagnostico.txt", dict(os.environ)
    cpu = args.llama.parent.with_name(args.llama.parent.name + "-cpu") / args.llama.name
    if not cpu.exists():
        # Sin la biblioteca Vulkan no puede atascarse al buscar tarjetas.
        skip = shutil.ignore_patterns("ggml-vulkan*")
        shutil.copytree(args.llama.parent, cpu.parent, ignore=skip, dirs_exist_ok=True)
    found = {"cpu": (cpu, base) if probe(cpu, base, log) is not None else None, "gpu": None}
    for extra in () if not gpu else ({}, {"VK_LOADER_DRIVERS_SELECT": "*nv*"}, {"VK_LOADER_LAYERS_DISABLE": "~all~"}):
        env = base | extra
        if "Vulkan" in (probe(args.llama, env, log) or ""):
            found["gpu"] = args.llama, env
            break
    print(log.read_text("utf-8"), flush=True)
    return found


def post(url, body, limit):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with LOCAL.open(request, timeout=limit) as reply:
        return json.load(reply)


def llama(args, name, extra, ids, how):
    if how is None:
        return dict(
            error="llama.cpp no arranca. Ver diagnostico.txt",
            process_ram_peak_mib=0,
            system_ram_free_min_mib=0,
            disk_read_gb=0,
        )
    exe, env = how
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(exe), "-m", str(args.gguf), "-c", "2048", "-np", "1", "--no-warmup"]
    command += ["--host", "127.0.0.1", "--port", str(port), *extra]
    log = args.output / f"{name}.log"
    with log.open("wb") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env)
        watch = Watch(proc.pid, args.disk)
        end, start = time.monotonic() + args.limit, time.perf_counter()
        try:
            while True:
                if proc.poll() is not None:
                    return dict(error=f"llama.cpp terminó al cargar. Ver {log.name}", **watch.close())
                if time.monotonic() > end:
                    return dict(error=f"No cargó en {args.limit} s", **watch.close())
                try:
                    with LOCAL.open(url + "/health", timeout=5):
                        break
                except (urllib.error.URLError, OSError):
                    time.sleep(1)
            loaded = time.perf_counter() - start
            body = dict(prompt=ids, n_predict=args.tokens, temperature=0, cache_prompt=False)
            data = post(url + "/completion", body, max(1, end - time.monotonic()))
            took = data["timings"]
            return dict(
                tokens=took["predicted_n"],
                tokens_per_s=round(took["predicted_per_second"], 3),
                prompt_s=round(took["prompt_ms"] / 1000, 2),
                total_s=round((took["prompt_ms"] + took["predicted_ms"]) / 1000, 2),
                load_s=round(loaded, 1),
                text=data["content"],
                **watch.close(),
            )
        except (TimeoutError, OSError, KeyError, ValueError) as exc:
            return dict(error=f"{type(exc).__name__}: {exc}", **watch.close())
        finally:
            proc.kill()
            proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kibo", type=Path, required=True)
    p.add_argument("--gguf", type=Path)
    p.add_argument("--llama", type=Path, help="llama-server")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=1200, help="Segundos como máximo por prueba")
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--disk", help="Por ejemplo PhysicalDrive1. Sin indicarlo, suma todos")
    p.add_argument("--only", nargs="+", help="Nombres de las pruebas que se ejecutan")
    args = p.parse_args()
    args.output.mkdir(parents=True)

    from tokenizers import Tokenizer

    from kiboengine.swarm import chat

    tokenizer = Tokenizer.from_file(str(args.kibo / "tokenizer.json"))
    ids = tokenizer.encode(chat(args.kibo, args.question, "low"), add_special_tokens=False).ids
    cores = str(psutil.cpu_count(logical=False) or os.cpu_count())
    # --no-repack: sin él, llama.cpp intenta copiar los 61 GB de pesos a la RAM y no arranca.
    # Cada programa en su configuración discreta y con todos los núcleos.
    cases = [
        ("kibo-discreto", lambda n: swarm(args, n, [])),
        ("llama-cpu", lambda n: llama(args, n, ["-t", cores, "-ngl", "0", "--no-repack"], ids, how["cpu"])),
        ("llama-gpu", lambda n: llama(args, n, ["-t", cores, "-ngl", "99", "--cpu-moe"], ids, how["gpu"])),
        # La que llama.cpp elige sola: reparte entre tarjeta y procesador según la memoria libre.
        ("llama-auto", lambda n: llama(args, n, ["-t", cores, "-fitt", "512"], ids, how["gpu"] or how["cpu"])),
        ("kibo-maximo", lambda n: swarm(args, n, ["--threads", cores, "--full-speed"])),
        *((f"kibo-mira-{k}", lambda n, k=k: swarm(args, n, ["--threads", cores, "--full-speed", "--look", str(k)])) for k in (0, 1, 2, 3)),
        *((f"kibo-{k}", lambda n, k=k: swarm(args, n, ["--pace", k])) for k in ("tranquilo", "normal", "ultra")),
        ("kibo-un-disco", lambda n: swarm(args, n, ["--pace", "normal", "--no-second"])),
        ("kibo-dormida", lambda n: swarm(args, n, ["--pace", "ultra", "--sleepy"])),
        ("kibo-sin-gpu", lambda n: swarm(args, n, ["--threads", cores, "--full-speed", "--gpu-mib", "0"])),
        ("kibo-8-lectores", lambda n: swarm(args, n, ["--threads", cores, "--full-speed", "--readers", "8"])),
    ]
    known = dict(cases)
    if args.only:  # se respeta el orden pedido y se puede repetir una prueba
        cases = [(n if args.only[:i].count(n) == 0 else f"{n}-bis", known[n]) for i, n in enumerate(args.only)]
    else:
        cases = [c for c in cases if c[0] not in ("kibo-un-disco", "kibo-dormida", "kibo-tranquilo", "kibo-normal", "kibo-ultra", "kibo-sin-gpu", "kibo-8-lectores", "llama-auto") and "mira" not in c[0]]
    if any(c[0].startswith("llama") for c in cases) and not (args.gguf and args.llama):
        p.error("Las pruebas de llama.cpp necesitan --gguf y --llama")
    how = choose(args, any(c[0].startswith(("llama-gpu", "llama-auto")) for c in cases)) if any(c[0].startswith("llama") for c in cases) else {}
    results = {}
    for name, run in cases:
        print(f"\n=== {name} ===", flush=True)
        results[name] = run(name)
        brief = {k: v for k, v in results[name].items() if k != "text"}
        print(json.dumps(brief, indent=2, ensure_ascii=False), flush=True)
        (args.output / "comparacion.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), "utf-8"
        )
        time.sleep(5)
    print(f"\n{'':18}{'tokens/s':>10}{'RAM proceso':>14}{'RAM libre min':>16}{'disco GB':>10}")
    for name, r in results.items():
        speed = r.get("tokens_per_s") or "fallo"
        ram, free = f"{r['process_ram_peak_mib']} MiB", f"{r['system_ram_free_min_mib']} MiB"
        print(f"{name:18}{speed:>10}{ram:>14}{free:>16}{r['disk_read_gb']:>10}")


if __name__ == "__main__":
    main()
