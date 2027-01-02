"""Trabajos en procesos aparte: un modelo de texto cargado, o una imagen, un vídeo o un 3D generándose, nunca a la vez."""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

from .library import MARK, folder_bytes

HIDDEN = dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}
SAFE = ["-P"] if getattr(sys.flags, "safe_path", False) else []  # los hijos tampoco cargan nada de la carpeta actual
SAME = "sigue="  # prefijo que entiende join.py
IDLE = 15 * 60  # segundos sin uso tras los que un modelo de texto se descarga de la memoria


def python(*args, **kw):
    # La ventana usa pythonw, sin consola. Los procesos hijos necesitan python para sus tuberías.
    exe = Path(sys.executable)
    if exe.stem.lower() == "pythonw" and exe.with_stem("python").exists():
        exe = exe.with_stem("python")
    return subprocess.Popen([str(exe), *SAFE, "-X", "utf8", "-u", "-m", *map(str, args)], **HIDDEN, **kw)


def finish(process, wait=8):
    """Cierra un proceso y los que haya creado."""
    if process is None or process.poll() is not None:
        return
    try:
        family = [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]
    except psutil.Error:
        return
    for p in family:
        try:
            p.terminate()
        except psutil.Error:
            pass
    for p in psutil.wait_procs(family, wait)[1]:
        try:
            p.kill()
        except psutil.Error:
            pass


class Chat:
    """Modelo de texto cargado en su proceso."""

    def __init__(self, folder, card, log, context=32768, env=None, pace="normal", memo=None, hilo=None, images=False):
        self.pace = pace
        self.ended = lambda chat, done: None  # se avisa de cómo fue cada respuesta
        self.id, self.name = card["id"], card["name"]
        self.log = open(log, "a", encoding="utf-8")  # noqa: SIM115 - vive tanto como el proceso
        self.process = python(
            "kiboengine.app.worker", folder, "--mode", card["mode"], "--context", context, "--pace", pace, *(("--memo", memo) if memo else ()), *(("--hilo", hilo) if hilo else ()), *(("--ojos",) if images else ()),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8",
            env={**os.environ, **(env or {})},
        )  # fmt: skip
        self.state, self.where, self.error, self.last = "cargando", "", None, time.time()
        self.lines, self.busy = queue.Queue(), threading.Lock()
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in self.process.stdout:
            data = json.loads(line)
            if self.state == "cargando":
                if data.get("ready"):
                    self.state, self.where = "listo", data["where"]
                else:
                    self.error = data.get("error")
                continue
            self.lines.put(data)
        self.process.wait()
        self.state = "cerrado"
        self.lines.put(dict(error=self.error or "El modelo se cerró de forma inesperada. Puede faltar memoria"))

    def send(self, **data):
        self.process.stdin.write(json.dumps(data) + "\n")
        self.process.stdin.flush()

    def ask(self, messages, limit, effort, talk=None, sampling=None, tools=None):
        """Trozos de la respuesta. Si quien pregunta se va, la respuesta se detiene."""
        if not self.busy.acquire(blocking=False):
            raise ValueError("El modelo está respondiendo otro mensaje")
        ended = False
        try:
            while self.state == "cargando":
                yield dict(loading=True)
                time.sleep(0.5)
            if self.state == "cerrado":
                raise ValueError(self.error or "El modelo se cerró. Puede faltar memoria")
            self.state = "respondiendo"
            self.send(messages=messages, limit=limit, effort=effort, talk=talk, sampling=sampling, tools=tools)
            while not ended:
                try:
                    data = self.lines.get(timeout=5)
                except queue.Empty:
                    data = dict(waiting=True)  # mantiene viva la conexión durante lecturas largas
                ended = "done" in data or "error" in data
                if "done" in data:
                    self.ended(self, data["done"])
                yield data
        finally:
            if not ended and self.state == "respondiendo":
                self.stop()
                while self.state == "respondiendo":
                    data = self.lines.get()
                    if "done" in data or "error" in data:
                        break
            if self.state == "respondiendo":
                self.state = "listo"
            self.last = time.time()
            self.busy.release()

    def stop(self):
        try:
            self.send(stop=True)
        except (OSError, ValueError):
            pass

    def close(self):
        finish(self.process)
        self.log.close()


def complete(folder):
    """Una escena solo cuenta si su generación terminó: el archivo de vídeo puede existir a medias."""
    try:
        return json.loads((folder / "metricas.json").read_text(encoding="utf-8"))["status"] == "complete"
    except (OSError, ValueError, KeyError):
        return False


def last_frame(folder, frames):
    """Último fotograma sin pérdida. Los vídeos anteriores a esta función guardaban el mismo con otro nombre."""
    for name in ("ultimo.png", f"frame-{frames - 1:03d}.png"):
        if (folder / name).is_file():
            return folder / name
    raise RuntimeError("No se encuentra el último fotograma de la escena anterior")


class Job:
    """Una imagen, un vídeo o un 3D. Todo queda en su carpeta, así que sobrevive a un cierre."""

    def __init__(self, folder, data):
        self.folder, self.data = Path(folder), data
        self.process, self.halt = None, False

    def __getitem__(self, key):
        return self.data[key]

    def save(self, **changes):
        self.data.update(changes)
        part = self.folder / "trabajo.part"
        part.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        for turn in range(5):
            try:
                return part.replace(self.folder / "trabajo.json")
            except PermissionError:  # el antivirus o el Explorador lo están leyendo
                if turn == 4:
                    raise
                time.sleep(0.1)

    def view(self):
        files = [n for n in ("video.mp4", "modelo.glb", "vista.png", "portada.png", "entrada.png", "imagen.png") if (self.folder / n).exists()]
        out = {**self.data, "files": files}
        if self.data["status"] == "en marcha":
            spent = time.time() - self.data["started"] + self.data.get("before", 0)
            done = self.data.get("progress", 0)
            out["elapsed_s"] = round(spent)
            out["left_s"] = round(spent * (1 - done) / done) if done > 0.08 else None
        return out


class Runner:
    """Cola: de uno en uno, porque comparten la GPU, la RAM y el disco."""

    def __init__(self, folder, library, clear, log):
        self.folder, self.library, self.clear, self.log = Path(folder), library, clear, log
        self.folder.mkdir(parents=True, exist_ok=True)
        self.jobs, self.wake, self.closing = {}, threading.Condition(), False
        for path in sorted(self.folder.glob("*/trabajo.json")):
            try:
                job = Job(path.parent, json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
            if job["status"] in ("en marcha", "en cola"):
                job.save(status="detenido", error="La aplicación se cerró antes de terminar")
            self.jobs[job["id"]] = job
        threading.Thread(target=self.loop, daemon=True).start()

    def add(self, kind, title, **options):
        name = f"{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}"[:-3]
        folder = self.folder / name
        folder.mkdir()
        job = Job(folder, dict(id=name, kind=kind, title=title, options=options, status="en cola", progress=0, created=time.time()))
        job.save()
        with self.wake:
            self.jobs[name] = job
            self.wake.notify()
        return job

    def current(self):
        return next((j for j in list(self.jobs.values()) if j["status"] == "en marcha"), None)

    def pending(self):
        return any(j["status"] in ("en marcha", "en cola") for j in list(self.jobs.values()))

    def get(self, name):
        if name not in self.jobs:
            raise ValueError("Ese trabajo ya no existe")
        return self.jobs[name]

    def stop(self, name):
        job = self.get(name)
        job.halt = True
        if job["status"] == "en cola":
            job.save(status="detenido")
        finish(job.process)

    def resume(self, name):
        job = self.get(name)
        if job["status"] not in ("detenido", "falló"):
            raise ValueError("Ese trabajo no está detenido")
        job.halt = False
        with self.wake:
            job.save(status="en cola", error=None)
            self.wake.notify()

    def extend(self, name, scenes, links, guess=None):
        """Añade escenas a un vídeo terminado. Las que ya están no se repiten."""
        job = self.get(name)
        if job["kind"] != "video" or job["status"] != "listo":
            raise ValueError("Solo se puede continuar un vídeo terminado")
        o = dict(job["options"])
        count = len(o["scenes"])
        o["links"] = [*(o.get("links") or ["corte"] * count), *links]
        o["seeds"] = [*(o.get("seeds") or [o["seed"] + i for i in range(count)]), *(int.from_bytes(os.urandom(3), "big") for _ in scenes)]
        o["scenes"] = [*o["scenes"], *scenes]
        if guess and o.get("guess"):
            o["guess"] += guess
        self.queue(job, o, count / len(o["scenes"]))

    def shorten(self, name):
        """Quita la última escena y vuelve a unir las demás."""
        job = self.get(name)
        count = len(job["options"].get("scenes", []))
        if job["status"] in ("en marcha", "en cola") or count < 2:
            raise ValueError("No hay ninguna escena que se pueda quitar")
        o = dict(job["options"])
        for key in ("scenes", "links", "seeds"):
            if o.get(key):
                o[key] = o[key][:-1]
        shutil.rmtree(job.folder / f"escena-{count}", ignore_errors=True)
        self.queue(job, o, 1)

    def queue(self, job, options, progress):
        job.halt = False
        with self.wake:
            job.save(options=options, status="en cola", progress=progress, error=None)
            self.wake.notify()

    def remove(self, name):
        job = self.get(name)
        if job["status"] in ("en marcha", "en cola"):
            raise ValueError("Detén el trabajo antes de borrarlo")
        shutil.rmtree(job.folder)
        self.jobs.pop(name)

    def loop(self):
        while True:
            with self.wake:
                while not (waiting := [j for j in self.jobs.values() if j["status"] == "en cola"]) or self.closing:
                    self.wake.wait()
                job = min(waiting, key=lambda j: j["created"])
                job.save(status="en marcha", started=time.time(), stage="Preparando")
            try:
                self.clear()  # el modelo de texto deja libre la memoria
                {"video": self.video, "imagen": self.image, "3d": self.shape}[job["kind"]](job)
                job.save(status="listo", progress=1, stage=None)
            except Exception as exc:  # noqa: BLE001 - un trabajo fallido no detiene la cola
                job.save(status="detenido" if job.halt else "falló", error=None if job.halt else str(exc))
            spent = time.time() - job["started"] + job.data.get("before", 0)
            job.save(before=spent, seconds=round(spent))

    def execute(self, job, args, watch):
        """Ejecuta una parte del trabajo y sigue su avance línea a línea."""
        if job.halt:
            raise RuntimeError("Detenido")
        tail = []
        with open(job.folder / "registro.txt", "a", encoding="utf-8") as log:
            job.process = python(*args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in job.process.stdout:
                log.write(line)
                log.flush()
                tail = [*tail[-20:], line.strip()]
                watch(line)
            code = job.process.wait()
        if code:
            lines = [t for t in tail if t and not t.startswith(("Loading", "{"))]
            raise RuntimeError(lines[-1] if lines else f"El proceso terminó con el código {code}")

    def video(self, job):
        o = job["options"]
        folder, _ = self.library.ready(o["model"], "video-grande")
        scenes, parts = o["scenes"], []
        links = o.get("links") or ["corte"] * len(scenes)
        seeds = o.get("seeds") or [o["seed"] + i for i in range(len(scenes))]
        for i, prompt in enumerate(scenes):
            out = job.folder / f"escena-{i + 1}"
            parts.append(f"{SAME if links[i] == 'sigue' else ''}{out / 'wan.mp4'}")
            if complete(out):
                continue
            label = f"Tramo {i + 1} de {len(scenes)}: " if len(scenes) > 1 else ""

            def watch(line, i=i, label=label):
                done, stage = None, None
                if m := re.match(r"Paso (\d+)/(\d+), capa (\d+)/(\d+)", line):
                    step, steps, layer, layers = map(int, m.groups())
                    done, stage = 0.05 + 0.85 * (step - 1 + layer / layers) / steps, f"paso {step} de {steps}"
                elif line.startswith("Convirtiendo"):
                    done, stage = 0.9, "convirtiendo a imágenes"
                elif line.startswith("Leyendo la imagen"):
                    done, stage = 0.03, "leyendo el fotograma de partida"
                elif line.startswith("Loading text_encoder"):
                    done, stage = 0.01, "leyendo la descripción"
                if stage:
                    job.save(progress=round((i + done) / len(scenes), 4), stage=(label + stage)[:1].upper() + (label + stage)[1:])

            engine, start = folder, []
            if links[i] != "corte":
                engine, _ = self.library.continuer()
                start = ["--image", job.folder / "inicio.png" if links[i] == "imagen" else last_frame(job.folder / f"escena-{i}", o["frames"])]
            self.execute(
                job,
                ["kiboengine", "video-grande", *start, "--model", engine, "--text-model", self.library.path("Wan2.2-TI2V-5B-Diffusers"),
                 "--prompt", prompt, "--output", out, "--width", o["width"], "--height", o["height"], "--frames", o["frames"],
                 "--seed", seeds[i], "--convivencia", o["pace"]],
                watch,
            )  # fmt: skip
        self.execute(job, ["kiboengine.app.join", job.folder / "video.mp4", job.folder / "portada.png", *parts], lambda _: None)

    def image(self, job):
        o, out = job["options"], job.folder / "resultado"
        folder, _ = self.library.ready(o["model"], "imagen")

        def watch(line):
            if m := re.match(r"Paso (\d+)/(\d+), capa (\d+)/(\d+)", line):
                step, steps, layer, layers = map(int, m.groups())
                job.save(progress=round(0.08 + 0.87 * (step - 1 + layer / layers) / steps, 4), stage=f"Paso {step} de {steps}")
            elif line.startswith("Leyendo la petición"):
                job.save(progress=0.01, stage="Leyendo la descripción")
            elif line.startswith("Terminando"):
                job.save(progress=0.95, stage="Terminando la imagen")

        self.execute(
            job,
            ["kiboengine", "imagen", "--model", folder, "--prompt", o["prompt"], "--output", out, "--width", o["width"],
             "--height", o["height"], "--seed", o["seed"], "--convivencia", o["pace"]],
            watch,
        )  # fmt: skip
        (out / "imagen.png").replace(job.folder / "imagen.png")

    def shape(self, job):
        o = job["options"]
        folder, _ = self.library.ready(o["model"], "3d")
        out = job.folder / "resultado"
        shutil.rmtree(out, ignore_errors=True)  # un intento anterior a medias

        def watch(line):
            if m := re.match(r"Paso (\d+)/(\d+)", line):
                job.save(progress=round(0.15 + 0.55 * int(m[1]) / int(m[2]), 3), stage="Dando forma")
            elif line.startswith("Superficie"):
                job.save(progress=0.72, stage="Construyendo la superficie")
            elif line.startswith("Color"):
                job.save(progress=0.86, stage="Poniendo el color")
            elif line.startswith("Aviso: "):
                notes.append(line[7].upper() + line[8:].strip())

        args = ["--no-color"] if not o["color"] else []
        for side in o.get("sides", []):
            args += [f"--{side}", job.folder / f"{side}.png"]
        notes = []
        self.execute(
            job,
            ["kiboengine", "3d", job.folder / "imagen.png", "--model", folder, "--output", out, "--seed", o["seed"],
             "--resolution", o["resolution"], "--convivencia", o["pace"], *args],
            watch,
        )  # fmt: skip
        for name in ("modelo.glb", "vista.png", "entrada.png"):
            (out / name).replace(job.folder / name)
        job.save(note=". ".join(notes))

    def close(self):
        self.closing = True
        for job in list(self.jobs.values()):
            if job["status"] == "en marcha":
                job.halt = True
                finish(job.process)


class Downloads:
    def __init__(self, library, log):
        self.library, self.log, self.active, self.errors = library, log, {}, {}

    def start(self, card):
        folder = self.library.path(card["id"])
        root = folder.parent  # una descarga a medias sigue en la carpeta donde empezó
        if card["id"] in self.active:
            raise ValueError("Ya se está descargando")
        free = shutil.disk_usage(root).free / 1e9
        need = card["gb"] - (folder_bytes(folder) / 1e9 if folder.exists() else 0)
        shared = {s["to"] for s in card["sources"] if s.get("to")}
        need -= sum(min(11.4, folder_bytes(root / t / "text_encoder") / 1e9) for t in shared)
        if free - need < 10:
            raise ValueError(f"Hacen falta {need:.0f} GB más 10 GB de margen, y quedan {free:.0f} GB libres")
        folder.mkdir(exist_ok=True)
        (folder / MARK).write_text(json.dumps(dict(sources=card["sources"], id=card["id"], gb=card["gb"])), encoding="utf-8")
        self.errors.pop(card["id"], None)
        process = python("kiboengine.app.fetch", root, card["id"], stdout=self.log, stderr=self.log)
        self.active[card["id"]] = dict(process=process, card=card, folders=[folder, *(root / t for t in shared)], seen=[])
        threading.Thread(target=self.follow, args=(card["id"],), daemon=True).start()

    def again(self, name):
        """Tarjeta de una descarga que quedó a medias."""
        return json.loads((self.library.path(name) / MARK).read_text(encoding="utf-8"))

    def follow(self, name):
        entry = self.active[name]
        while entry["process"].poll() is None:
            size = sum(folder_bytes(f) if i == 0 else folder_bytes(f / "text_encoder") + folder_bytes(f / ".cache") for i, f in enumerate(entry["folders"]))
            entry["seen"] = [*entry["seen"][-14:], (time.time(), size)]
            entry["still"] = entry.get("still", 0) + 1 if len(entry["seen"]) > 1 and size <= entry["seen"][-2][1] else 0
            time.sleep(2)
        if entry["process"].returncode and not entry.get("paused"):
            self.errors[name] = "La descarga se interrumpió. Comprueba la conexión y pulsa Continuar"
        self.active.pop(name)

    def pause(self, name):
        if name in self.active:
            self.active[name]["paused"] = True
            finish(self.active[name]["process"])

    def view(self):
        out = {}
        for name, e in list(self.active.items()):
            try:
                total = json.loads((self.library.path(name) / MARK).read_text(encoding="utf-8")).get("bytes")
            except (OSError, ValueError):
                total = None
            total, seen = total or e["card"]["gb"] * 1e9, e["seen"]
            size = seen[-1][1] if seen else 0
            rate = (size - seen[0][1]) / (seen[-1][0] - seen[0][0]) if len(seen) > 2 else 0
            out[name] = dict(
                name=e["card"].get("name", name), done=min(0.999, size / total), gb=round(size / 1e9, 1), total_gb=round(total / 1e9, 1),
                waiting=e.get("still", 0) > 20, mb_s=round(rate / 1e6, 1), left_s=round((total - size) / rate) if rate > 1e5 else None,
            )  # fmt: skip
        return out

    def close(self):
        for name in list(self.active):
            self.pause(name)
