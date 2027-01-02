"""Ajustes del motor: cuánto usa de este equipo, qué elige solo y qué pasa al cambiarlo.

Sin tocar nada, cada valor sale del equipo: sus núcleos, su memoria libre y lo que miden el disco y el procesador.
Cambiar un ajuste solo cambia la velocidad y la memoria que se usa. Las respuestas son las mismas.

    python -m kiboengine.tuning                              qué hay ahora
    python -m kiboengine.tuning --medir models/gpt-oss-20b   mide este equipo
    python -m kiboengine.tuning --poner lecturas=8 ram_libre=3
    python -m kiboengine.tuning --auto lecturas              vuelve al valor automático (sin nombre, todos)
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GIB = 2**30
PROCESSOR = 150.0  # lo que calcula el procesador del equipo en el que se sacaron las proporciones. Aproximado
PROBE = ".medida-kibo"  # carpeta del archivo de prueba, que se borra al terminar
TYPICAL_DISK = 2.0  # GB/s de un NVMe corriente, hasta que se mida el propio

# clave, nombre, unidad, qué es, qué pasa al subirlo, qué pasa al bajarlo
KNOBS = (
    ("ram_expertos", "RAM para el modelo", "GB", "Hasta cuánta RAM usa para tener a mano las partes del modelo que más se repiten.",
     "Lee menos del disco y escribe más rápido, hasta que el modelo entero cabe. A partir de ahí no gana nada.",
     "Deja más RAM a otros programas y lee más del disco."),
    ("ram_libre", "RAM que deja libre", "GB", "Si las demás aplicaciones necesitan RAM y queda menos que esto, KiboEngine devuelve la suya.",
     "Tu PC responde mejor con otros programas abiertos y el modelo va algo más lento.",
     "El modelo tiene más sitio, pero el equipo puede volverse lento."),
    ("hilos", "Núcleos del procesador", "", "Cuántos núcleos calculan a la vez.",
     "Calcula más rápido si el procesador es lo que frena. Los demás programas van más lentos y el equipo se calienta más.",
     "El equipo va más fresco y libre, y el modelo calcula más despacio."),
    ("tarjeta", "Usar la tarjeta NVIDIA", "", "La tarjeta guarda partes del modelo y hace los cálculos grandes.",
     "Lee los textos largos mucho más rápido.",
     "La tarjeta queda libre para juegos u otros programas."),
    ("video_libre", "Memoria de vídeo que deja libre", "GB", "Lo que no toca de la memoria de la tarjeta.",
     "Más sitio para la pantalla, juegos y otros programas, y menos partes del modelo en la tarjeta.",
     "Caben más partes del modelo en la tarjeta. Si falta memoria de vídeo, la pantalla puede ir a saltos."),
    ("lecturas", "Lecturas a la vez del disco", "", "Cuántas partes del modelo se piden juntas al disco.",
     "Los SSD NVMe rinden más con varias a la vez. Pasado su límite no gana nada.",
     "Es lo mejor en discos duros y en algunos SSD antiguos."),
    ("lote", "Texto que lee de una vez", "tokens", "En textos largos, cuántos tokens lee juntos. Una palabra son uno o dos tokens.",
     "Lee cada parte del modelo una sola vez por texto, pero gasta más RAM mientras lee.",
     "Gasta menos RAM y repite lecturas del disco en textos más largos que esto."),
    ("contexto", "Memoria de cada chat", "tokens", "Cuánta conversación tiene delante el modelo. Lo que no cabe se resume y se puede buscar.",
     "Recuerda más sin resumir, pero gasta más RAM y tarda más en releer un chat.",
     "Gasta menos RAM y resume antes las conversaciones largas."),
    ("umbral", "Desde cuándo usa la tarjeta al leer", "tokens", "Cuántos tokens debe tener un cálculo para enviarlo a la tarjeta en vez de hacerlo en el procesador.",
     "El procesador hace más trabajo. Conviene con una tarjeta lenta o mal conectada.",
     "La tarjeta hace más trabajo. Conviene con una tarjeta rápida y un procesador lento."),
)  # fmt: skip
NAMES = tuple(k[0] for k in KNOBS)


def place():
    return Path(os.environ.get("KIBO_DATOS") or Path.home() / ".kiboengine") / "ajustes.json"


def saved():
    try:
        out = json.loads(place().read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def keep(data):
    path = place()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def read_gpu():
    """La primera tarjeta NVIDIA, o ``None``. Memoria en GB."""
    hidden = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}
    try:
        query = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version", "--format=csv,noheader,nounits"]
        line = subprocess.run(query, capture_output=True, text=True, timeout=8, check=True, **hidden).stdout.splitlines()[0]
        name, used, total, load, version = (x.strip() for x in line.split(","))
        name = name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        return dict(name=name, used=round(int(used) / 1024, 1), total=round(int(total) / 1024, 1), load=int(load) if load.isdigit() else 0, driver=version)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def machine(card=None, models=None):
    """Lo que importa de este equipo. ``card``: {"name", "total"} de la tarjeta, en GB, si ya se conoce."""
    import psutil

    ram = psutil.virtual_memory()
    if card is None:
        card = read_gpu()
    disk = Path(models or ".").resolve()
    return dict(
        cores=psutil.cpu_count(logical=False) or 4, ram=ram.total / GIB, free=ram.available / GIB,
        card=(card or {}).get("name"), vram=(card or {}).get("total") or 0, volume=disk.drive or str(disk.anchor),
    )  # fmt: skip


def signature(pc):
    return [pc["cores"], round(pc["ram"]), pc["card"], pc["volume"]]


def measured(pc):
    """Lo que se midió en este equipo. Vacío si cambió el equipo."""
    out = saved().get("medido") or {}
    return out if out.get("equipo") == signature(pc) else {}


def limits(pc):
    """clave: (mínimo, máximo, paso) en este equipo."""
    ram, vram = pc["ram"], pc["vram"]
    top = max(1.0, float(int(ram - 2)))
    return dict(
        ram_expertos=(0.5, top, 0.5), ram_libre=(0.5, max(1.0, float(int(ram / 2))), 0.5), hilos=(1, max(2, pc["cores"]), 1),
        tarjeta=(False, True, 1), video_libre=(0.25, max(0.5, float(int(vram / 2))), 0.25), lecturas=(1, 16, 1),
        lote=(4096, 32768, 1024), contexto=(4096, 131072, 4096), umbral=(2, 512, 1),
    )  # fmt: skip


def most_ram(pace, ram):
    """GB a los que puede crecer lo que se guarda en RAM. En equipos con más memoria sube con ella."""
    part = dict(tranquilo=0.2, normal=0.4).get(pace, 1.0)
    from .swarm import PACES

    return max(min(PACES[pace].most / 1024, 0.75 * ram), part * ram)


def automatic(pc, pace="normal", card=None):
    """Lo que elige solo en este equipo. ``None`` en ``umbral``: se mide al cargar cada modelo."""
    from .swarm import PACES

    p, known = PACES[pace], measured(pc)
    cores, card = pc["cores"], bool(pc["card"]) if card is None else card
    threads = max(2, int(cores * p.cores)) if p.cores else max(2, cores // 2 if card else cores)
    threads = min(threads, useful(known.get("procesador"), cores))
    most = min(round(2 * most_ram(pace, pc["ram"])) / 2, limits(pc)["ram_expertos"][1])
    return dict(
        ram_expertos=most, ram_libre=p.reserve / 1024, hilos=min(threads, max(2, cores)), tarjeta=card,
        video_libre=p.video / 1024, lecturas=best_readers(known.get("disco")), lote=None, contexto=None, umbral=None,
    )  # fmt: skip


def best_readers(table):
    """Las menos lecturas a la vez que llegan al 95 % de lo mejor que se midió, y nunca menos de 4.

    La medida es de lecturas largas y seguidas. Al escribir se piden pocas partes sueltas, y ahí esperar turno cuesta más.
    """
    if not table:
        return 4
    top = max(table.values())
    return max(4, min(int(n) for n, v in table.items() if v >= 0.95 * top))


def useful(table, cores):
    """Los menos núcleos que llegan al 95 % de lo que calcula el procesador: los demás solo gastan."""
    if not table:
        return cores
    top = max(table.values())
    return max(2, min(int(n) for n, v in table.items() if v >= 0.95 * top))


def clean(values, pc):
    """Solo ajustes conocidos y dentro de lo que este equipo admite. ``None`` quita el valor propio."""
    out, room = {}, limits(pc)
    for k, v in values.items():
        if k not in room:
            raise ValueError(f"No existe el ajuste «{k}»")
        if v is None:
            out[k] = None
            continue
        low, high, step = room[k]
        if k == "tarjeta":
            out[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "si", "sí", "true")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"«{k}» debe ser un número") from None
        if not low <= v <= high:  # también descarta NaN
            raise ValueError(f"«{k}» va de {low:g} a {high:g} en este PC")
        out[k] = v if isinstance(low, float) else int(v)
    return out


def manual():
    known = saved().get("propios")
    return {k: v for k, v in known.items() if k in NAMES and v is not None} if isinstance(known, dict) else {}


def store(values, pc):
    """Guarda ajustes propios. Un valor ``None`` vuelve a automático."""
    values = clean(values, pc)
    data = saved()
    data["propios"] = {k: v for k, v in {**manual(), **values}.items() if v is not None}
    keep(data)


def apply(options, chosen=None):
    """``options``: las que salen del modo elegido, para ``open_model``. Pone encima los ajustes propios."""
    mine, out = manual() if chosen is None else chosen, dict(options)
    if "ram_expertos" in mine:
        out["grow_mib"] = int(mine["ram_expertos"] * 1024)
        out["cache_mib"] = min(out["cache_mib"], out["grow_mib"])
    if "ram_libre" in mine:
        out["reserve_mib"] = int(mine["ram_libre"] * 1024)
    if "hilos" in mine:
        out["threads"] = max(1, mine["hilos"])
    if mine.get("tarjeta") is False:
        out["gpu_mib"] = 0
    if "video_libre" in mine:
        out["video_mib"] = int(mine["video_libre"] * 1024)
    if "lote" in mine:
        out["stretch"] = mine["lote"]
    out["bulk"] = mine.get("umbral", "medir")
    out["readers"] = mine.get("lecturas") or best_readers((saved().get("medido") or {}).get("disco"))
    return out


# --- Medir


class Halted(Exception):
    """Se detuvo la medida. No se guarda nada."""


def measure(models, pc, say=lambda text, part=0.0: None, library=None):
    """Menos de un minuto: el disco, el procesador y la tarjeta. ``say(texto, parte hecha)`` puede detenerla con ``Halted``."""
    out = dict(equipo=signature(pc), fecha=time.strftime("%Y-%m-%d"), avisos=surroundings())
    table = disk_table(Path(models), say)
    if table:
        out["disco"] = table
    counts = sorted({n for n in (1, 2, 4, 6, 8, 12, 16, 24, 32) if n < pc["cores"]} | {pc["cores"]})
    out["procesador"] = {}
    for i, n in enumerate(counts):
        say(f"Procesador con {n} núcleos" if n > 1 else "Procesador con un núcleo", 0.6 + 0.2 * i / len(counts))
        out["procesador"][str(n)] = round(processor(n), 1)
    if pc["card"] or library:
        say("Tarjeta gráfica", 0.8)
        out["tarjeta"] = card_table(library)
    say("Eligiendo los ajustes", 1.0)
    data = saved()
    data["medido"] = out
    data.pop("saltado", None)
    keep(data)
    return out


def surroundings():
    """Lo que puede estropear la medida: «bateria» o «ocupado»."""
    import psutil

    out = []
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, OSError):
        battery = None
    if battery and battery.power_plugged is False:
        out.append("bateria")
    if psutil.cpu_percent(0.5) > 40:
        out.append("ocupado")
    return out


def disk_table(models, say):
    """GB/s con distintas lecturas a la vez, en un modelo instalado o, si no hay, en un archivo de prueba que se borra."""
    import shutil

    from .core.disks import speed

    probe = models / PROBE
    shutil.rmtree(probe, ignore_errors=True)  # de una medida que se cortó
    files = [(p.stat().st_size, p) for kind in ("*.safetensors", "*.gguf") for p in models.rglob(kind) if p.is_file()]
    try:
        if files and max(files)[0] > 200e6:
            path = max(files)[1]
        elif shutil.disk_usage(models).free < 6 * GIB:
            return None
        else:
            path = trial(probe, say)
        table = {}
        for i, n in enumerate((1, 2, 4, 8, 16)):
            say(f"Disco con {n} lecturas a la vez" if n > 1 else "Disco, leyendo de una en una", 0.3 + 0.06 * i)
            table[str(n)] = round(speed(path, 0.8, n), 2)
        return table if min(table.values()) > 0 else None
    except OSError:
        return None  # sin permiso de escritura o sin sitio: se usa un valor corriente
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def trial(folder, say, size=GIB, seconds=15):
    """Archivo de prueba de 1 GB con datos que ningún disco puede comprimir. En un disco lento, lo que dé tiempo."""
    folder.mkdir(parents=True, exist_ok=True)
    path, piece, start = folder / "prueba.tmp", np.random.default_rng().bytes(16 * 2**20), time.perf_counter()
    with path.open("wb") as f:
        for done in range(0, size, len(piece)):
            say("Preparando un archivo de prueba de 1 GB, que se borrará", 0.3 * done / size)
            f.write(piece)
            f.flush()
            os.fsync(f.fileno())
            if time.perf_counter() - start > seconds and done >= 128 * 2**20:
                break
    return path


def card_table(library=None):
    """Lo que mide ``tarjeta.py`` en otro proceso, o None si la tarjeta no respondió."""
    exe = Path(sys.executable)
    if exe.stem.lower() == "pythonw" and exe.with_stem("python").exists():
        exe = exe.with_stem("python")
    hidden = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}
    try:
        command = [str(exe), *(["-P"] if getattr(sys.flags, "safe_path", False) else []), "-X", "utf8", "-m", "kiboengine.tarjeta", *([library] if library else [])]
        done = subprocess.run(command, capture_output=True, text=True, timeout=40, **hidden)
        out = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return None if "error" in out else out


# --- Aprender de lo que pasa de verdad


def remember(model, pace, speed, tokens, pc):
    """Apunta a cuántos tokens por segundo respondió un modelo en este equipo. Las respuestas cortas no dicen nada."""
    if not speed or tokens < 40:
        return
    data = saved()
    known = data.get("reales") or {}
    if known.get("equipo") != signature(pc):
        known = dict(equipo=signature(pc), modelos={})
    paces = known["modelos"].setdefault(model, {})
    paces[pace] = [*paces.get(pace, []), round(float(speed), 2)][-8:]
    data["reales"] = known
    keep(data)


def real(pc):
    """modelo: segundos por token de sus últimas respuestas en este equipo, en modo normal si lo hay."""
    out, known = {}, saved().get("reales") or {}
    for model, paces in (known["modelos"].items() if known.get("equipo") == signature(pc) else ()):
        if speeds := paces.get("normal") or paces.get("ultra") or paces.get("tranquilo"):
            out[model] = 1 / statistics.median(speeds)
    return out


def correction(guessed, seen):
    """Cuánto se equivocan aquí las estimaciones: lo real entre lo estimado, en los modelos que ya se usaron."""
    ratios = [seen[k] / guessed[k] for k in seen if guessed.get(k)]
    return min(2.5, max(0.4, statistics.median(ratios))) if ratios else 1.0


def processor(threads, seconds=0.25):
    """Miles de millones de operaciones por segundo multiplicando matrices como las del motor."""
    from .core.native import native

    lib, rows, cols, n = native(), 1024, 2048, 16
    engine = lib.kibo_open(1, threads)
    try:
        r = np.random.default_rng(0)
        w = (r.standard_normal((rows, cols)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        x, y = r.standard_normal((n, cols)).astype(np.float32), np.empty((n, rows), np.float32)
        work = lambda: lib.kibo_dense(engine, x.ctypes.data, n, w.ctypes.data, rows, cols, y.ctypes.data)  # noqa: E731
        work()
        start, times = time.perf_counter(), 0
        while time.perf_counter() - start < seconds:
            work()
            times += 1
        return 2 * rows * cols * n * times / (time.perf_counter() - start) / 1e9
    finally:
        lib.kibo_close(engine)


# --- Explicar


def between(table, n):
    """Valor de una tabla medida para ``n``, en línea recta entre los dos puntos vecinos."""
    points = sorted((int(k), v) for k, v in table.items())
    return float(np.interp(n, [k for k, _ in points], [v for _, v in points]))


def per_word(total, each, room, disk, calculation=1.0):
    """Segundos por palabra de un modelo de expertos. Las proporciones salen de las medidas de docs/MOTOR.md."""
    hit = min(1.0, 0.5 + 0.6 * room / total)
    return max(0.08, max(each * (1 - hit) / (0.75 * disk), each / 15 / calculation) + 0.05)


def forecast(plan, pc, values, base=None):
    """Lo que cabe esperar de un modelo con unos ajustes: segundos por palabra y RAM. Es una estimación.

    ``values``: todos los ajustes. ``base``: los automáticos, con los que se midieron las proporciones.
    """
    total, each = plan.get("total_gb"), plan.get("per_token_gb")
    if not total or not each or plan.get("mode") != "enjambre" or each > 0.9 * total:
        return None
    known, shared = measured(pc), plan.get("shared_gb") or 0
    base = base or values
    cache = min(values["ram_expertos"], max(0.25, pc["free"] - shared - 1.3 - values["ram_libre"]), max(0.25, total - shared))
    video = max(0.0, pc["vram"] - values["video_libre"] - 0.5) * 0.9 if values["tarjeta"] else 0.0
    table = known.get("disco")
    disk = between(table, values["lecturas"]) if table else TYPICAL_DISK
    cpu = known.get("procesador")
    speed = between(cpu, values["hilos"]) / between(cpu, base["hilos"]) if cpu else 1.0
    return dict(segundos=round(per_word(total, each, cache + video, disk, speed), 3), ram_gb=round(shared + cache + 1.3, 1))


def hint(key, value, pc, base):
    """Lo que significa este valor en este equipo, con lo medido si lo hay. (texto, si es un aviso)"""
    text, warn = explain(key, value, pc, base)
    return re.sub(r"(\d)\.(\d)", r"\1,\2", text), warn


def explain(key, value, pc, base):
    known = measured(pc)
    if key == "ram_expertos":
        if value > pc["free"] - 1:
            return f"Ahora mismo solo hay {pc['free']:.1f} GB libres. Usará los que pueda.", True
        return f"Este PC tiene {pc['ram']:.0f} GB de RAM y ahora hay {pc['free']:.1f} libres.", False
    if key == "ram_libre":
        if value < 1:
            return "Muy poco. El equipo puede quedarse lento o cerrar programas.", True
        return f"Es un {100 * value / pc['ram']:.0f} % de la RAM de este PC.", False
    if key == "hilos":
        table, text = known.get("procesador"), f"Este PC tiene {pc['cores']} núcleos."
        if table and value != base["hilos"]:
            change = between(table, value) / between(table, base["hilos"])
            text += f" Con {value} calcula {change:.1f} veces lo que con {base['hilos']}, según lo medido aquí."
        if value >= pc["cores"] and value != base["hilos"]:
            return text + " Usarlos todos hace más lentos a los demás programas.", True
        return text + (" En automático, Gemma y Loyal usan todos." if value == base["hilos"] else ""), False
    if key == "tarjeta":
        if not pc["card"]:
            return "Este PC no tiene una tarjeta NVIDIA que KiboEngine pueda usar.", False
        return f"Este PC tiene una {pc['card']} de {pc['vram']:.0f} GB.", False
    if key == "video_libre":
        if pc["card"] and value < 0.4:
            return "Muy poco si la pantalla usa esta misma tarjeta.", True
        return f"La tarjeta tiene {pc['vram']:.1f} GB." if pc["card"] else "Sin efecto: no hay tarjeta NVIDIA.", False
    if key == "lecturas":
        table = known.get("disco")
        if not table:
            return "Mide el equipo para saber cuántas le convienen a tu disco.", False
        best = max(table.values())
        text = f"Medido en tu disco: {between(table, value):.1f} GB/s. Lo mejor fue {best:.1f}."
        return text, between(table, value) < 0.8 * best
    if key == "lote":
        if value is None:
            return "Lee el texto entero de una vez si la RAM libre alcanza, y por partes si no.", False
        need = value * 115e3 / GIB
        return f"Con gpt-oss-120b, el más exigente, son hasta {need:.1f} GB de RAM extra mientras lee.", need > pc["free"] - 1.5
    if key == "contexto":
        if value is None:
            return "32.768 tokens, unas 20.000 palabras, o menos si la RAM no alcanza.", False
        need = value * 77e3 / GIB
        return f"Unas {value * 6 // 10000} mil palabras. Con gpt-oss-120b, hasta {need:.1f} GB de RAM con el chat lleno.", need > pc["ram"] / 4
    if value is None:
        return "Lo mide con cada modelo al cargarlo: compara tu tarjeta y tu procesador.", False
    return "Sin efecto: no hay tarjeta NVIDIA." if not pc["card"] else "Un valor propio sustituye a la medida de cada modelo.", False


def view(pc, values=None, plan=None, pace="normal"):
    """Todo lo que necesita una pantalla. ``values``: propuesta sin guardar; sin ella, lo guardado."""
    mine = manual() if values is None else {k: v for k, v in clean(values, pc).items() if v is not None}
    base = automatic(pc, pace)
    base["hilos"] = automatic(pc, pace, bool(pc["card"]) and mine.get("tarjeta", True))["hilos"]
    now, room, rows = {**base, **mine}, limits(pc), []
    if not pc["card"]:
        now["tarjeta"] = False
    for key, name, unit, what, more, less in KNOBS:
        low, high, step = room[key]
        text, warn = hint(key, now[key], pc, base)
        rows.append(dict(
            key=key, name=name, unit=unit, what=what, more=more, less=less, min=low, max=high, step=step, value=now[key],
            auto=base[key], mine=key in mine, hint=text, warn=warn, works=bool(pc["card"]) or key not in ("tarjeta", "video_libre", "umbral"),
        ))  # fmt: skip
    out = dict(knobs=rows, measured=measured(pc), pc=pc)
    if plan:
        out["before"], out["after"] = forecast(plan, pc, base), forecast(plan, pc, now, base)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine ajustes", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--medir", type=Path, metavar="MODELO", help="Mide el disco de este modelo y el procesador")
    p.add_argument("--poner", nargs="+", metavar="AJUSTE=VALOR")
    p.add_argument("--auto", nargs="*", metavar="AJUSTE", help="Vuelve al valor automático. Sin nombre, todos")
    p.add_argument("--modelo", type=Path, help="Estima el efecto en este modelo")
    a = p.parse_args(argv)
    pc = machine(models=a.medir or a.modelo)
    try:
        if a.medir:
            measure(a.medir, pc, lambda text, part=0.0: print(text, flush=True))
        if a.auto is not None:
            store(dict.fromkeys(a.auto or NAMES), pc)
        if a.poner:
            store(dict(x.split("=", 1) if "=" in x else p.error(f"Falta el valor de {x}") for x in a.poner), pc)
        plan = None
        if a.modelo:
            from .run import inspect
            from .swarm import weight_sizes

            plan = inspect(a.modelo)
            if plan["mode"] == "enjambre":
                plan["shared_gb"] = weight_sizes(a.modelo)[1] / 1e9
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    data = view(pc, plan=plan)
    show = lambda k, v: "automático" if v is None else ("sí" if v else "no") if k == "tarjeta" else f"{v:g}"  # noqa: E731
    for k in data["knobs"]:
        print(f"\n{k['key']} = {show(k['key'], k['value'])} {k['unit']}{'  (tuyo; automático: ' + show(k['key'], k['auto']) + ')' if k['mine'] else ''}")
        print(f"  {k['what']}\n  {'Si la activas' if k['key'] == 'tarjeta' else 'Si subes'}: {k['more']}\n  {'Si la quitas' if k['key'] == 'tarjeta' else 'Si bajas'}: {k['less']}\n  {'AVISO: ' if k['warn'] else ''}{k['hint']}")
    if data.get("after"):
        b, c = data["before"], data["after"]
        print(f"\nEstimado: {1 / c['segundos']:.1f} tokens/s y {c['ram_gb']} GB de RAM. En automático: {1 / b['segundos']:.1f} y {b['ram_gb']}.")


if __name__ == "__main__":
    main()
