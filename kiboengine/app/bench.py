"""Medir este PC: la misma prueba en cualquier equipo, con un informe que se puede compartir.

El informe lleva el equipo, el modelo y las medidas. No lleva nombres, carpetas, conversaciones ni números de serie,
y no se envía a ninguna parte: lo comparte quien quiera.
"""

import hashlib
import json
import platform
import re
import statistics
import threading
import time
from pathlib import Path

import psutil

from .. import __version__
from .energy import Meter, processor_plan
from .jobs import Chat

QUESTION = "¿Por qué cambia la duración del día a lo largo del año? Explícalo en español en tres oraciones."
DATE = "2026-12-24"  # algunas plantillas escriben la fecha: fija, todos los equipos responden a lo mismo
TOKENS, TIMES, REST = 64, 3, 20  # REST: segundos en reposo para saber qué gasta el equipo sin el modelo
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()


def dec(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


class Bench:
    def __init__(self, app):
        self.app, self.folder = app, app.home / "mediciones"
        self.thread, self.chat, self.halt = None, None, False
        self.stage, self.progress, self.error = "", 0.0, None
        self.lock = threading.Lock()

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def view(self):
        return dict(running=self.running, stage=self.stage, progress=round(self.progress, 3), error=self.error, last=self.last())

    def last(self):
        found = sorted(self.folder.glob("medicion-*.txt")) if self.folder.is_dir() else []
        return found[-1].stem if found else None

    def file(self, name):
        if not re.fullmatch(r"medicion-[\d-]{15}", name):
            raise ValueError("Medición no válida")
        return self.folder / f"{name}.txt"

    def start(self, name):
        with self.lock:
            if self.running or self.app.busy():
                raise ValueError("Espera a que termine el trabajo en curso: la medida saldría mal")
            folder, card = self.app.library.ready(name, "enjambre", "universal", "general")
            self.app.demand(card)
            self.app.unload()
            self.stage, self.progress, self.error, self.halt = "Midiendo el disco", 0.0, None, False
            self.thread = threading.Thread(target=self.follow, args=(folder, card), daemon=True)
            self.thread.start()

    def stop(self):
        self.halt = True
        if chat := self.chat:
            chat.close()

    def follow(self, folder, card):
        try:
            self.write(self.measure(folder, card))
        except Exception as exc:  # noqa: BLE001 - se explica en la ventana
            if not self.halt:
                self.error = f"No se pudo terminar la medición: {exc}"
        finally:
            if self.chat:
                self.chat.close()
            self.chat, self.stage = None, ""

    def measure(self, folder, card):
        self.app.machine.measure()
        if self.halt:
            raise ValueError("Detenida")
        self.stage, self.progress = "Midiendo el consumo en reposo", 0.02
        meter = Meter()
        try:
            return self.work(folder, card, meter)
        finally:
            meter.close()

    def work(self, folder, card, meter):
        still = time.perf_counter()
        while time.perf_counter() - still < REST and not self.halt:
            time.sleep(0.2)
        if self.halt:
            raise ValueError("Detenida")
        idle = meter.mean(still + min(3, REST / 4), time.perf_counter())  # el arranque del medidor no cuenta
        self.stage, self.progress = "Cargando el modelo", 0.05
        low, high, over = [psutil.virtual_memory().available], [0], threading.Event()
        begin = time.perf_counter()
        self.chat = chat = Chat(folder, card, self.app.log_path, context=2048, env=dict(KIBO_DATE=DATE))
        if self.halt:
            raise ValueError("Detenida")

        def sample():
            while not over.wait(0.5):
                low[0] = min(low[0], psutil.virtual_memory().available)
                try:
                    high[0] = max(high[0], psutil.Process(chat.process.pid).memory_info().rss)
                except psutil.Error:
                    pass

        threading.Thread(target=sample, daemon=True).start()
        try:
            runs, load = [], None
            for turn in range(TIMES):
                said, count, asked, first = [], 0, time.perf_counter(), None
                for piece in chat.ask([dict(role="user", content=QUESTION)], TOKENS, "low"):
                    if piece.get("loading"):
                        continue
                    if load is None:
                        load = time.perf_counter() - begin
                    if piece.get("error"):
                        raise ValueError(piece["error"])
                    if new := piece.get("think") or piece.get("text"):
                        said.append(new)
                        first = first or time.perf_counter()
                        count += 1
                    self.stage = f"Prueba {turn + 1} de {TIMES}"
                    self.progress = 0.1 + 0.9 * (turn + min(count / TOKENS, 0.98)) / TIMES
                    if done := piece.get("done"):
                        now = time.perf_counter()
                        spent = dict(reading=meter.mean(asked, first or now), writing=meter.mean(first or now, now))
                        runs.append(dict(done, digest=hashlib.sha256("".join(said).encode()).hexdigest()[:12], power=spent))
        finally:
            over.set()
        if not all(r["speed"] for r in runs):
            raise ValueError("El modelo respondió demasiado poco para medirlo")
        pc, gpu = self.app.machine.view(self.app.gpu), self.app.gpu
        return dict(
            version=__version__,
            date=time.strftime("%Y-%m-%d %H:%M"),
            system=f"{platform.system()} {platform.version() if platform.system() == 'Windows' else platform.release()}",
            cpu=pc["cpu"],
            cores=pc["cores"],
            ram_gb=pc["ram_gb"],
            gpu=gpu and gpu["name"],
            vram_gb=pc["vram_gb"],
            driver=(gpu or {}).get("driver"),
            disk_gb_s=pc["disk_gb_s"],
            model=card["id"],
            model_gb=round(card["gb"], 1),
            where=chat.where,
            load_s=round(load, 1),
            runs=[{k: r[k] for k in ("tokens", "first_s", "speed", "digest", "power")} for r in runs],
            idle=idle,
            plan=processor_plan(),
            sensors=sorted(meter.sensors),
            ram_peak_gib=round(high[0] / 2**30, 1),
            ram_free_min_gib=round(low[0] / 2**30, 1),
        )

    def write(self, data):
        self.folder.mkdir(exist_ok=True)
        path = self.folder / f"medicion-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        path.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        path.write_text(report(data), encoding="utf-8")


def report(d):
    """Texto para pegar en un mensaje o en GitHub."""
    runs, year, month, day = d["runs"], *d["date"][:10].split("-")
    speeds, firsts = [r["speed"] for r in runs], [r["first_s"] for r in runs]
    same = len({r["digest"] for r in runs}) == 1
    card = "Sin NVIDIA" if not d["gpu"] else f"{d['gpu']}, {dec(d['vram_gb'], 0)} GB" + (f", controlador {d['driver']}" if d["driver"] else "")
    rows = [
        ("Procesador", f"{d['cpu']}, {d['cores']} núcleos"),
        ("RAM", f"{dec(d['ram_gb'], 0)} GB"),
        ("Tarjeta gráfica", card),
        ("Disco", f"{dec(d['disk_gb_s'])} GB/s" if d["disk_gb_s"] else "Sin medir"),
        ("Sistema", d["system"]),
        ("Modelo", f"{d['model']}, {dec(d['model_gb'], 1)} GB"),
        ("Dónde calcula", d["where"]),
        ("Velocidad", f"{dec(statistics.median(speeds))} tokens/s ({'; '.join(dec(s) for s in speeds)})"),
        ("Primer token", f"{dec(statistics.median(firsts), 1)} s ({'; '.join(dec(s, 1) for s in firsts)})"),
        ("Carga del modelo", f"{dec(d['load_s'], 1)} s"),
        ("RAM del motor", f"{dec(d['ram_peak_gib'], 1)} GiB como máximo"),
        ("RAM libre", f"{dec(d['ram_free_min_gib'], 1)} GiB como mínimo"),
        ("Respuesta", f"{runs[0]['digest']}, " + (f"igual en las {len(runs)} pruebas" if same else "distinta entre pruebas")),
    ]
    rows += electricity(d)
    head = f"KiboEngine {d['version']}, medición del {int(day)} de {MONTHS[int(month) - 1]} de {year}"
    return "\n".join([head, "", *(f"{name + ':':<22}{value}" for name, value in rows), ""])


def electricity(d):
    """Filas del informe sobre consumo. La energía de cada token es potencia media entre velocidad."""
    idle, rows = d.get("idle"), []
    if not idle:
        return rows

    def typical(name):
        found = [r["power"]["writing"][name] for r in d["runs"] if r["power"]["writing"][name] is not None]
        return statistics.median(found) if len(found) == len(d["runs"]) else None

    speed = statistics.median(r["speed"] for r in d["runs"])
    for name, label in (("system", "Consumo total"), ("cpu", "Consumo procesador"), ("gpu", "Consumo tarjeta")):
        watts = typical(name)
        if watts is None:
            continue
        text = f"{dec(watts, 1)} W al escribir"
        if idle[name] is not None:
            text += f", {dec(idle[name], 1)} W en reposo"
        rows.append((label, f"{text}; {dec(watts / speed, 1)} J por token, {dec(watts / speed / 3.6, 1)} Wh por 1.000 tokens"))
    if typical("system") is None:
        why = "desconecta el cargador y repite la prueba para medirlo" if idle["plugged"] else "este equipo no lo publica"
        rows.append(("Consumo total", f"Sin dato: {why}"))
    if (ghz := typical("ghz")) is not None:
        rows.append(("Reloj del procesador", f"{dec(ghz)} GHz de media al escribir"))
    if plan := d.get("plan"):
        held = [f"límite del {plan['limit']} %"] * (plan.get("limit", 100) < 100) + ["turbo apagado"] * (plan.get("boost") == 0)
        held += [f"tope de {plan['mhz']} MHz"] * bool(plan.get("mhz"))
        rows.append(("Plan de energía", ", ".join(held) or "sin límites para el procesador"))
    if (rest := idle["plugged"]) is not None:
        rows.append(("Corriente", "Con cargador" if rest else "Con batería"))
    return rows
