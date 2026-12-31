"""Reúne en un solo archivo las medidas que usa el apartado Investigación de la aplicación.

    python scripts/paper_data.py

Lee los resultados originales de ``artifacts`` y escribe ``kiboengine/app/web/investigacion.json``.
Las figuras se dibujan con ese archivo, así que ninguna cifra de una figura se copia a mano.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts"
SWARM = DATA / "enjambre"
GIB = 1024  # las medidas guardan MiB


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def runs(folder):
    return load(SWARM / folder / "comparacion.json")


def row(label, run, **more):
    return dict(
        label=label,
        speed=round(run["tokens_per_s"], 3),
        tokens=run["tokens"],
        prompt=round(run["prompt_s"], 1),
        total=round(run["total_s"], 1),
        ram=round(run["process_ram_peak_mib"] / GIB, 1),
        free=round(run["system_ram_free_min_mib"] / GIB, 1),
        disk=round(run["disk_read_gb"]),
        **more,
    )


def cost():
    """Bytes de expertos por token si no hubiera caché, a partir de las dimensiones."""
    mixtral = 32 * 2 * 3 * 4096 * 14336 * 2
    oss = 13_236_480  # suma de los tensores de un experto en los archivos publicados
    return [
        dict(label="Mixtral 8x7B, BF16", total=93.4, gb=round(mixtral / 1e9, 2)),
        dict(label="Mixtral 8x7B, comprimido sin pérdida", total=62, gb=round(mixtral * 10.62 / 16 / 1e9, 2)),
        dict(label="gpt-oss-120b", total=65.2, gb=round(36 * 4 * oss / 1e9, 2)),
        dict(label="OLMoE 1B-7B, BF16", total=13.8, gb=round(16 * 8 * 3 * 1024 * 2048 * 2 / 1e9, 2)),
        dict(label="gpt-oss-20b", total=13.8, gb=round(24 * 4 * oss / 1e9, 2)),
    ]


def energy(folder):
    """Consumo por token de procesador y tarjeta. Con varias mediciones de un modelo, la mediana."""
    from statistics import median

    found = {}
    for path in sorted(Path(folder).glob("*.json")):
        d = load(path)
        w = [r["power"]["writing"] for r in d["runs"]]
        found.setdefault(d["model"], []).append(dict(
            speed=median(r["speed"] for r in d["runs"]), cpu=median(x["cpu"] for x in w), gpu=median(x["gpu"] for x in w),
            idle=d["idle"]["cpu"] + d["idle"]["gpu"], size=d["model_gb"]))  # fmt: skip
    names = {"gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b", "OLMoE-1B-7B-0924-Instruct": "OLMoE 1B-7B", "Qwen3-4B": "Qwen3-4B, denso"}
    out = []
    for key, label in names.items():
        speed, cpu, gpu, idle, size = (median(r[k] for r in found[key]) for k in ("speed", "cpu", "gpu", "idle", "size"))
        total = (cpu + gpu) / speed
        out.append(dict(label=label, size=size, times=len(found[key]), speed=round(speed, 2), cpu=round(cpu, 1), gpu=round(gpu, 1),
                        idle=round(idle, 1), joules=round(total, 1), base=round(idle / speed, 1), extra=round(total - idle / speed, 1)))  # fmt: skip
    return out


def now():
    """Las medidas del 25 de diciembre con la versión 0.20: todos los modelos, un disco frente a dos, y llama.cpp."""
    last = DATA / "modelos/20261225-223434"
    names = (("gemma", "Gemma 4 26B"), ("loyal", "Loyal 6GB (27B)"), ("gpt-oss-20b", "gpt-oss-20b"), ("olmoe", "OLMoE 1B-7B"), ("gpt-oss-120b", "gpt-oss-120b, dos discos"))
    models = []
    for folder, label in names:
        found = load(last / folder / "comparacion.json")
        models.append(dict(label=label, **{mode: row(label, found[f"kibo-{mode}"]) for mode in ("normal", "ultra") if f"kibo-{mode}" in found}))
    loyal = load(last / "loyal/comparacion.json")
    ternary = [
        row("KiboEngine, Ultra", loyal["kibo-ultra"], who="kibo"),
        row("KiboEngine, Normal", loyal["kibo-normal"], who="kibo"),
        row("llama.cpp, CPU y GPU", loyal["llama-auto"], who="llama"),
        row("KiboEngine, solo CPU", loyal["kibo-sin-gpu"], who="kibo"),
        row("llama.cpp, solo CPU", loyal["llama-cpu"], who="llama"),
    ]
    g = load(DATA / "gemma/20261225-182040/medidas/comparacion.json")
    gemma = [
        row("KiboEngine, Ultra", g["kibo-ultra"], who="kibo"),
        row("KiboEngine, Normal", g["kibo-normal"], who="kibo"),
        row("llama.cpp, CPU y GPU", g["llama-gpu"], who="llama"),
    ]
    disks = []
    for label, folder, one, two in (
        ("25 dic, 18:42, Ultra", "120b/20261225-184244/dos", "kibo-un-disco", "kibo-ultra"),
        ("25 dic, 22:34, Normal", "modelos/20261225-223434/gpt-oss-120b", "kibo-un-disco", "kibo-normal"),
    ):
        found = load(DATA / folder / "comparacion.json")
        held = load(DATA / folder / f"{two}.json")["twin_gb"]
        disks.append(dict(label=label, one=row("Un disco", found[one]), two=row("Dos discos", found[two]), second=round(held, 1)))
    best = load(DATA / "120b/20261225-184244/uno/comparacion.json")["kibo-antes"]
    both = load(DATA / "120b/20261225-194213/dos/comparacion.json")
    later = [row("Más RAM para la caché, un disco", best), row("Dos discos y atención en la GPU", both["kibo-ultra"])]
    sleep = {}
    lines = max((DATA / "tarjeta").glob("*/salida.txt")).read_bytes().decode("utf-16").splitlines()
    for key, start in (("alone", "sin carga ni relleno"), ("idle", "con carga, sin relleno"), ("awake", "cuentas 0.1 ms sin parar")):
        line = next(x for x in lines if x.strip().startswith(start))
        sleep[key] = dict(ms=float(line.split("atencion")[1].split()[0]), mhz=int(line.split(" MHz")[0].split()[-1]), watts=float(line.split(" W,")[0].split()[-1]))
    return dict(models=models, ternary=ternary, gemma=gemma, disks=disks, sleep=sleep), later


SHORT = {"gemma-4-26B-A4B-it-qat-q4_0-gguf": "Gemma 4 26B", "gpt-oss-20b": "gpt-oss-20b", "gpt-oss-120b": "gpt-oss-120b", "OLMoE-1B-7B-0924-Instruct": "OLMoE 1B-7B"}


def reading():
    """Leer textos largos: antes, ahora y con la lectura guardada. Medidas del 26 y 27 de diciembre."""
    folder = DATA / "lectura"
    versions = (("0.23", "20261226-192259"), ("0.24.0", "20261226-195532"), ("0.24.1", "20261226-201050"),
                ("0.24.2", "20261226-204253"), ("0.24.3", "20261226-221732"), ("0.25", "20261226-231132"))  # fmt: skip
    found, card = {}, {}
    for version, name in versions:
        for r in load(folder / name / "resultados.json"):
            if r["size"] == 4000 and not r.get("error"):
                found[r["model"], "0.22" if r["case"] == "antes" else version, r["case"] == "guardado"] = r
        if (folder / name / "tarjeta.json").exists():
            card[version] = round(load(folder / name / "tarjeta.json")["MXFP4, 256 tokens"]["ritmo"])
    # Con el mismo texto, todas las versiones deben empezar igual la respuesta.
    for model in SHORT:
        assert len({tuple(r["said"]) for (m, _, _), r in found.items() if m == model}) == 1, model

    def cell(r):
        return r and dict(seconds=round(r["first_s"], 1), tokens=r["tokens"], attention=round(r["stages"]["attention"], 1), experts=round(r["stages"]["experts"], 1),
                          disk=r["read_gb"], ram=round(r["ram_gib"], 1), recalled=r["recalled"])  # fmt: skip

    models = [dict(label=label, before=cell(found.get((m, "0.22", False))), now=cell(found[m, "0.25", False]), saved=cell(found[m, "0.25", True])) for m, label in SHORT.items()]
    steps = [dict(version=v, card=card.get(v), seconds=[(r := found.get((m, v, False))) and round(r["first_s"]) for m in SHORT]) for v in ("0.22", *(v for v, _ in versions))]
    pairs = {}
    for r in load(DATA / "escritura/20261227-004309/resultados.json"):
        if r["size"] == 3000 and r["case"] in ("antes", "ahora"):
            pairs.setdefault(r["model"], {})[r["case"]] = round(r["first_s"], 1)
    return dict(models=models, steps=steps, names=list(SHORT.values()), check=[dict(label=SHORT[m], **v) for m, v in pairs.items()])


def writing():
    """Escribir con la versión 0.22 y con la 0.26, en la misma sesión y con el mismo texto."""
    out = []
    for session, name in (("27 dic, 00:43", "20261227-004309"), ("27 dic, 00:43", "20261227-004309/120b"), ("27 dic, 01:18", "20261227-011807")):
        cases = {}
        for r in load(DATA / "escritura" / name / "resultados.json"):
            who = {"antes": "before", "antes otra": "before", "ahora": "now"}.get(r["case"])
            if who:
                cases.setdefault((r["model"], r["size"]), []).append((who, r))
        for (model, size), found in cases.items():
            assert len({tuple(r["said"]) for _, r in found}) == 1, model
            row = dict(label=SHORT[model], session=session, prompt=found[0][1]["tokens"], tokens=found[0][1]["wrote"])
            for who in ("before", "now"):
                row[who] = [r["write_per_s"] for w, r in found if w == who]
            out.append(row)
    last = [r for r in load(DATA / "escritura/20261227-011807/resultados.json") if r["case"] in ("antes", "ahora")]
    disk = dict(gb=[r["writing"]["gb"] for r in last], hits=[round(100 * r["writing"]["aciertos"], 1) for r in last], cache=[round(r["cache_mib"] / GIB, 1) for r in last])
    old = load(DATA / "modelos/20261225-223434/gpt-oss-120b/kibo-normal.json")
    disk["old"] = dict(gb=round(old["gb_per_token"], 2), hits=round(100 * old["hit_rate"], 1), cache=round(old["cache_final_mib"] / GIB, 1), speed=round(old["tokens_per_s"], 2))
    return dict(rows=out, disk=disk)


def agents():
    """Una conversación de agente repetida con la 0.28 publicada y con la corregida, y las ocho tareas del agente."""
    out = {}
    for r in load(DATA / "velocidad/20261228-020030/resultados.json"):
        kind, who = ("chat" if "charla" in r["case"] else "agent"), ("before" if "antes" in r["case"] else "now")
        if "," in r["case"]:  # variante descartada
            continue
        row = out.setdefault((r["model"], kind), dict(label=SHORT[r["model"]], kind=kind, before=[], now=[]))
        wrote = [s for s in r["steps"] if s["kind"] == "escribe"]
        n = sum(s["n"] for s in wrote)
        row[who].append(dict(speed=r["per_s"], gb=round(sum(s["gb"] for s in wrote) / n, 3), missing=round(sum(s["misses"] for s in wrote) / n, 1),
                             card=round(sum(s["card"] for s in wrote) / n, 1), places=[s["places"] for s in wrote]))
    tasks = {}
    for r in load(DATA / "agente/20261228-005949.json"):
        tasks.setdefault(r["task"], dict(label=r["task"], ok=[], seconds=[]))
        tasks[r["task"]]["ok"].append(r["ok"])
        tasks[r["task"]]["seconds"].append(r["seconds"])
    return dict(rows=list(out.values()), tasks=list(tasks.values()))


def compacting():
    """Resumir una conversación en el grafo y preguntar por ella."""
    import importlib.util
    import sys

    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("probar_memoria", ROOT / "scripts/probar_memoria.py")
    test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test)
    out = []
    for r in load(DATA / "memoria/20261227-000832/memoria.json"):
        right = 0  # se cuenta otra vez: la primera cuenta no reconocía «1 850» con un espacio especial
        for (_, good, _), a in zip(test.ASKED, r["answers"], strict=True):
            said = a["said"].replace("\u202f", " ").replace("\u00a0", " ").lower()
            right += sum(any(x.lower() in said for x in g.split("|")) for g in good)
        out.append(dict(label=SHORT[r["model"]], before=r["tokens"][0], after=r["tokens"][1], seconds=round(r["order_s"]), right=right, total=r["total"], stale=r["stale"],
                        answers=[round(a["seconds"]) for a in r["answers"]], lines=r["notes"].count("\n- ")))  # fmt: skip
    return out


def general():
    """GGUF con el motor propio, con llama.cpp repartido por KiboEngine y con llama.cpp de fábrica."""

    def take(folder, name):
        runs = load(DATA / f"general/{folder}/resultado.json")
        r = next(x for x in runs if x["name"] == name)
        short, long = r["corta"], r["larga"]
        return dict(first=short["first_s"], speed=short["speed"], read=long["first_s"], tokens=long["read"], after=long["speed"], written=long["tokens"],
                    total=round(long["first_s"] + (long["tokens"] - 1) / long["speed"], 1), ram=r["used_gib"], video=r["video_gb"])  # fmt: skip

    qwen, glm, new, big = "20261228-145619", "20261228-174922", "20261228-195754", "20261228-204256"
    rows = [
        dict(label="GLM-4.7-Flash", size=18.3, ours=take(glm, "general"), plain=take(glm, "fabrica")),
        dict(label="Qwen 3.6 35B", size=22.3, ours=take(new, "general"), plain=take(new, "fabrica")),
        dict(label="Qwen3-Next 80B", size=48.4, ours=take(big, "general-ultra"), plain=take(big, "fabrica")),
    ]
    both = dict(own=take("20261228-171304", "propio-ultra"), ours=take("20261228-171304", "cache-cpu-95"), plain=take(qwen, "fabrica"))
    caps = [dict(gib=n, **take("20261228-202447", f"tope-{n}")) for n in (8, 6, 4)]
    return dict(rows=rows, qwen=both, caps=caps)


def voice():
    """Mediana de cada audio, con cada programa y modelo."""
    out = {}
    for r in load(DATA / "voz/final.json")["medidas"]:
        times = sorted(r["tarda"])
        row = out.setdefault((r["programa"], r["modelo"]), dict(program=r["programa"], model=r["modelo"], audio=[]))
        row["audio"].append(dict(name=r["audio"], long=r["segundos"], seconds=round((times[len(times) // 2] + times[(len(times) - 1) // 2]) / 2, 2), wrong=r["errores"], words=r["palabras"]))
    ram = {}
    for r in load(DATA / "voz/comparacion.json"):
        ram[r["modelo"]] = max(ram.get(r["modelo"], 0), r["ram_mb"])
    for row in out.values():
        row["ram"] = ram[row["model"]] if row["program"] == "KiboEngine" else None
    return list(out.values())


def main():
    first = runs("frente-a-llama-20261222-174608")
    gpu = runs("gpu-20261222-204100")
    native = runs("revancha-20261222-211101/medidas")
    shared = runs("revancha-20261222-212618/medidas")
    ahead = runs("adelanto-20261222-232903/velocidad")
    cpu, card = (runs(f"solo-llama-20261222-{n}") for n in ("202400", "201711"))
    story = [
        row("Primera versión, solo CPU", first["kibo-maximo"]),
        row("Expertos frecuentes en la GPU", gpu["kibo-maximo"]),
        row("Lectura y cálculo en hilos nativos", native["kibo-maximo"]),
        row("Pesos compartidos en RAM", shared["kibo-maximo"]),
        row("Menos RAM, sin adelantar", ahead["kibo-mira-0"]),
        row("Menos RAM y selector adelantado", ahead["kibo-mira-1"]),
    ]
    versus = [
        row("KiboEngine, 8 hilos y GPU", shared["kibo-maximo"], who="kibo"),
        row("KiboEngine, 4 hilos y GPU", shared["kibo-discreto"], who="kibo"),
        row("llama.cpp, 8 hilos", shared["llama-cpu"], who="llama"),
    ]
    sessions = [
        row("22 dic, 17:46", first["kibo-maximo"], who="kibo"),
        row("22 dic, 20:17", card["llama-gpu"], who="llama", note="GPU y expertos en CPU"),
        row("22 dic, 20:24", cpu["llama-cpu"], who="llama", note="CPU"),
        row("22 dic, 21:11", native["kibo-maximo"], who="kibo"),
        row("22 dic, 21:11", native["llama-cpu"], who="llama", note="CPU"),
        row("22 dic, 21:26", shared["kibo-maximo"], who="kibo"),
        row("22 dic, 21:26", shared["llama-cpu"], who="llama", note="CPU"),
    ]
    names = {"kibo-mira-0": "Sin adelantar", "kibo-mira-1": "1 capa", "kibo-mira-2": "2 capas",
             "kibo-mira-1-bis": "1 capa, repetición", "kibo-mira-0-bis": "Sin adelantar, repetición"}
    look = [row(names[k], v, per_token=round(v["gb_per_token"], 2)) for k, v in ahead.items()]
    guesses = load(SWARM / "adelanto-20261222-232903/pronosticos/pronosticos.json")["forecasts"]
    title = {"capa anterior": "Expertos de la capa anterior", "índice por palabra": "Índice por palabra",
             "selector a 1": "Selector, 1 capa antes", "selector a 2": "Selector, 2 capas antes",
             "selector a 3": "Selector, 3 capas antes"}
    forecasts = [dict(label=title[g["forecast"]], covers=round(100 * g["covers"]), right=round(100 * g["right"]))
                 for g in guesses if g["k"] == 4]
    context = []
    for label, folder in (("antes", "contexto-20261222-222117"), ("con GPU", "contexto-20261222-230510")):
        for test in load(SWARM / folder / "contexto.json"):
            if "prompt_s" in test:
                stage = test["prompt_stage_s"]
                context.append(dict(label=f"{test['prompt_tokens']:,}".replace(",", ".") + f" tokens, {label}",
                                    attention=round(stage["attention"], 1), experts=round(stage["experts"], 1),
                                    total=round(test["prompt_s"], 1), ram=round(test["rss_peak_mib"] / GIB, 1),
                                    found=test["found"]))
    context.sort(key=lambda t: t["total"] > 200)
    tree = [dict(label=label, points=[[r["budget"], r["tokens_per_pass"], round(100 * r["saving"], 1)]
                                      for r in load(DATA / f"kibotree/{name}.summary.json")["rows"]])
            for name, label in (("qwen05-gpu", "Auxiliar de 0,5B"), ("qwen15-gpu", "Auxiliar de 1,5B"))]
    video = []
    for name in ("pequeno-17", "normal-33", "largo-81"):
        m = load(DATA / f"video-grande-20261223-111845/{name}/metricas.json")
        v, s, steps = m["video"], m["seconds"], m["steps"]
        video.append(dict(label=f"{v['width']}×{v['height']}, {v['frames']} fotogramas",
                          text=round(s["text"]), diffusion=round(s["diffusion"]), decode=round(s["decode"]),
                          total=m["total_minutes"], ram=round(m["ram_peak_mib"] / GIB, 1),
                          vram=round(m["vram_peak_mib"] / GIB, 1), step=[round(x["elapsed_s"]) for x in steps],
                          wait=[x["wait_read_s"] for x in steps], read=steps[0]["read_gb"]))
    disk = load(SWARM / "diagnostico-20261222-205507/velocidades.json")
    threads = [[n, disk[f"azar 2 MiB, {n} hilos"]] for n in (1, 2, 4, 8, 16)]
    fresh, later = now()
    out = dict(cost=cost(), story=story + later, versus=versus, sessions=sessions, look=look, forecasts=forecasts,
               context=context, tree=tree, video=video, disk=threads, energy=energy(DATA / "energia"), now=fresh, reading=reading(), writing=writing(), compact=compacting(), agents=agents(), general=general(), voice=voice(), sight=load(DATA / "imagenes/resumen.json"), qwen=load(DATA / "qwen36/resumen.json"))
    path = ROOT / "kiboengine/app/web/investigacion.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
