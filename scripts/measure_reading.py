"""Cuánto tarda cada modelo en leer textos largos, con la versión anterior y con esta.

    python scripts/measure_reading.py --output artifacts/lectura/prueba

Cada caso va en un proceso nuevo. «guardado» repite el mismo texto con las lecturas guardadas en el SSD.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MODELS = ("gemma-4-26B-A4B-it-qat-q4_0-gguf", "gpt-oss-20b", "OLMoE-1B-7B-0924-Instruct", "gpt-oss-120b")
TALK = "¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres párrafos."
ASK = "\n\nResume en dos oraciones, en español, el texto anterior."


def one(a):
    """Dentro del proceso de cada caso: usa el KiboEngine que indique PYTHONPATH."""
    import psutil
    from tokenizers import Tokenizer

    from kiboengine.swarm import chat, open_model, settings
    from kiboengine.tokens import stop_ids

    peak, ram = [0], round(psutil.virtual_memory().available / 2**30, 1)
    tok = Tokenizer.from_file(str(a.one / "tokenizer.json"))
    encode = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
    from kiboengine.families import family, read_config

    a.tokens = min(a.tokens, family(read_config(a.one)).limit - 200)  # algunos modelos no admiten textos tan largos
    source = a.text.read_text(encoding="utf-8")
    part = encode(source)
    text = source[: part.offsets[min(a.tokens, len(part.ids)) - 1][1]] + ASK if a.tokens > 0 else TALK
    ids = encode(chat(a.one, text, "low")).ids
    options = dict(settings(a.one, "normal"), look=1, context=len(ids) + a.write + 40)
    if a.bulk:
        options["bulk"] = a.bulk
    if a.readers:
        options["readers"] = a.readers
    stops = stop_ids(a.one)
    if a.memo:
        options["memo"] = a.memo
    start = time.perf_counter()
    with open_model(a.one, **options) as m:
        opened = time.perf_counter() - start
        layers = []
        proc = psutil.Process()
        if a.blind and hasattr(m, "foresee"):
            m.foresee = lambda l, x: None
        m.progress = lambda done, total: (layers.append(1), peak.__setitem__(0, max(peak[0], proc.memory_info().rss)))
        out, marks, start = [], [], time.perf_counter()
        for token in m.generate(ids, a.write, stops):
            marks.append(time.perf_counter())
            if not out:
                first = time.perf_counter() - start
                detail = {k: round(v, 2) for k, v in getattr(m, "detail", {}).items()}
                times = {k: round(v, 2) for k, v in m.times.items()}
                before = m.read_bytes, m.cache.hits, m.cache.misses, m.gpu_hits, m.guessed, m.guessed_right, dict(m.times), m.lib.kibo_twin_bytes(m.engine[1]), m.gpu_copies
                gpu, read, disk, compute = m.gpu_seconds, m.read_bytes, m.read_seconds, m.compute_seconds
            out.append(token)
        n = len(marks)
        speed = lambda i, j: round((j - i) / (marks[j] - marks[i]), 2) if j > i else None  # noqa: E731
        more = max(1, n - 1)
        writing = dict(
            gb=round((m.read_bytes - before[0]) / more / 1e9, 3), del_segundo=round((m.lib.kibo_twin_bytes(m.engine[1]) - before[7]) / more / 1e9, 3),
            segundo_apagado=bool(m.lib.kibo_twin_off(m.engine[1])), aciertos=round((m.cache.hits - before[1]) / max(1, m.cache.hits - before[1] + m.cache.misses - before[2]), 3),
            en_tarjeta=round((m.gpu_hits - before[3]) / more, 1), copias=round((m.gpu_copies - before[8]) / more, 2), sitio_tarjeta=len(m.gpu.slots) if m.gpu else getattr(getattr(m, "card", None), "slots", 0),
            previstos=round((m.guessed - before[4]) / more, 1), previstos_bien=round((m.guessed_right - before[5]) / more, 1),
            ms={k: round(1000 * (v - before[6][k]) / more) for k, v in m.times.items()},
        )  # fmt: skip
        time.sleep(3 if a.memo else 0)  # las lecturas terminan de guardarse
        print("RESULTADO " + json.dumps(dict(
            tokens=len(ids), first_s=round(first, 2), per_s=round(len(ids) / first, 1), recalled=getattr(m, "recalled", 0),
            write_per_s=speed(0, n - 1), write_first=speed(0, min(23, n - 1)), write_half=speed(n // 2, n - 1), wrote=n, open_s=round(opened, 1), stages=times, detail=detail, gpu_s=round(gpu, 2), read_gb=round(read / 1e9, 1),
            disk_thread_s=round(disk, 1), cpu_thread_s=round(compute, 1), writing=writing, free_gib=ram, ram_gib=round(peak[0] / 2**30, 2), cache_mib=m.cache.made * m.expert_bytes // 2**20, guessed=[m.guessed, m.guessed_right], weighed=getattr(m, "weighed", None), few=getattr(m, "few", None),
            card=bool(m.gpu or getattr(m, "card", None)), gpu_error=m.gpu_error, said=out, text=tok.decode(out),
        ), ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--one", type=Path)
    p.add_argument("--tokens", type=int, default=1000)
    p.add_argument("--memo", type=Path)
    p.add_argument("--write", type=int, default=24, help="Tokens que escribe cada caso")
    p.add_argument("--readers", type=int)
    p.add_argument("--bulk", type=int)
    p.add_argument("--blind", action="store_true", help="Sin adelantar lecturas al leer el texto")
    p.add_argument("--cause", action="store_true", help="Busca por qué cambia la velocidad al escribir")
    p.add_argument("--writing", action="store_true", help="Mide la escritura: sin texto largo y después de uno")
    p.add_argument("--text", type=Path)
    p.add_argument("--before", type=Path, help="Carpeta con otra versión de KiboEngine para compararla con esta")
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--only", nargs="*", default=MODELS)
    p.add_argument("--sizes", nargs="*", type=int, default=[1000, 4000])
    p.add_argument("--limit", type=int, default=900, help="Segundos como máximo por caso")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.one:
        return one(a)
    a.output.mkdir(parents=True, exist_ok=True)
    text = a.output / "texto.txt"
    names = ("README.md", "docs/APLICACION.md", "docs/MOTOR.md", "docs/MODELOS3D.md")
    text.write_text("\n\n".join((HERE / n).read_text(encoding="utf-8") for n in names if (HERE / n).exists()), encoding="utf-8")
    memo, results = a.output / "lecturas", []
    for name in a.only:
        if not (a.models / name / "config.json").exists():
            print(f"Falta {name}", flush=True)
            continue
        for size in a.sizes:
            cases = [("antes", a.before, None, None), ("ahora", HERE, memo, None), ("guardado", HERE, memo, None)]
            if a.writing:
                cases = [("antes", a.before, None, None), ("ahora", HERE, None, None), ("2 lecturas", HERE, None, 2)]
                cases += [("antes otra", a.before, None, None)] if size == 0 else []
            cases = [(*c, []) for c in cases]
            if a.cause:
                old, new = ("antes", a.before, None, None, []), ("ahora", HERE, None, None, [])
                cases = [old, new, ("umbral 24", HERE, None, None, ["--bulk", "24"]), ("sin adelanto", HERE, None, None, ["--blind"]), old, new]
            for case, code, saved, readers, extra_args in [c for c in cases if c[1]]:
                if not (code / "kiboengine").is_dir():
                    continue
                more = ["--memo", str(saved.resolve())] if saved else []
                command = [sys.executable, "-B", str(Path(__file__).resolve()), "--one", str((a.models / name).resolve()), "--tokens", str(size), "--text", str(text.resolve()), "--write", str(a.write), *(["--readers", str(readers)] if readers else []), *extra_args, *more]
                extra = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x and Path(x).resolve() != HERE]
                env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(code.resolve()), *extra]), "PYTHONSAFEPATH": "1", "PYTHONUTF8": "1", "KIBO_DATE": "2026-12-26"}
                try:
                    done = subprocess.run(command, env=env, cwd=code, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.limit)
                    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULTADO ")), None)
                    row = json.loads(line[10:]) if line else dict(error=(done.stderr or done.stdout)[-2000:])
                except subprocess.TimeoutExpired:
                    row = dict(error=f"Más de {a.limit} s")
                results.append(dict(model=name, size=size, case=case, **row))
                if "error" in row:
                    print(f"{name[:14]:14} {case:9} ERROR {row['error'][-300:]}", flush=True)
                else:
                    print(f"{name[:14]:14} {row['tokens']:5} tokens  {case:9} {row['first_s']:7.1f} s  {row['per_s']:7.1f} tokens/s  RAM {row['ram_gib']} GiB  escribe {row['write_per_s']} tokens/s (al final {row['write_half']})", flush=True)
                (a.output / "resultados.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
            shutil.rmtree(memo, ignore_errors=True)


if __name__ == "__main__":
    main()
