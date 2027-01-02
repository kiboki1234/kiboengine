"""Agentes de la aplicación: el modelo cargado usa las herramientas del kit y la ventana da los permisos.

Una tarea a la vez. Vive tanto como la conexión de la ventana: si se cierra, la tarea se detiene.
"""

import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

from .. import tools as T
from ..agent import NEVER, toolbox
from ..api import EFFORTS, PACES, Run
from ..kit import GUIA
from ..kit.permiso import visible
from ..mirar import MOST, START, eyes, picture
from .jobs import HIDDEN

STEPS, LIMIT, SHOWN = 25, 4096, 8000
PICK = (  # la ventana de Windows para elegir una carpeta, por delante de las demás
    "[Console]::OutputEncoding=[Text.Encoding]::UTF8;Add-Type -AssemblyName System.Windows.Forms;"
    "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true;ShowInTaskbar=$false};"
    "$d=New-Object System.Windows.Forms.FolderBrowserDialog;$d.Description='TITULO';"
    "if($d.ShowDialog($o) -eq 'OK'){[Console]::Write($d.SelectedPath)}"
)


class Stopped(Exception):
    pass


def workplace(text):
    """La carpeta de trabajo, comprobada."""
    text = str(text or "").strip().strip('"')
    if not text:
        raise ValueError("Elige la carpeta en la que trabajará el agente")
    path = Path(text).expanduser()
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f"No existe la carpeta {text}")
    path = path.resolve()
    if path == Path(path.anchor):
        raise ValueError("Elige una carpeta concreta, no el disco entero")
    return path


def pick(title="Carpeta en la que trabajará el agente"):
    """Abre la ventana del sistema para elegir una carpeta. Vacío si se cancela."""
    if os.name != "nt":
        from .linux import pick

        return pick(title)
    done = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", PICK.replace("TITULO", title)], capture_output=True, encoding="utf-8", errors="replace", timeout=600, check=False, **HIDDEN)
    if done.returncode:
        raise ValueError("No se pudo abrir la ventana. Escribe la ruta de la carpeta")
    return done.stdout.strip()


class Said:
    """Una respuesta del modelo cargado, con la forma que espera ``Run``."""

    def __init__(self, task, messages):
        self.task, self.messages = task, messages
        self.calls, self.said, self.thought, self.stats = [], [], [], dict(limited=False)

    def pieces(self):
        task = self.task
        if task.halt.is_set():
            raise Stopped
        chat = task.app.load(task.model, task.pace, bool(task.images))
        source = chat.ask(T.read_messages(self.messages), LIMIT, task.effort, None, None, task.cards)
        try:
            for data in source:
                if task.halt.is_set():
                    raise Stopped
                if "error" in data:
                    raise (T.Full if data.get("full") else ValueError)(data["error"])
                if "think" in data:
                    self.thought.append(data["think"])
                    yield "think", data["think"]
                elif "text" in data:
                    self.said.append(data["text"])
                    yield "text", data["text"]
                elif "call" in data:
                    self.calls.append(T.from_message(data["call"]))
                elif "done" in data:
                    done = data["done"]
                    task.speeds.append((done.get("tokens") or 0, done.get("speed")))
                    self.stats = dict(limited=(done.get("tokens") or 0) >= LIMIT)
                else:
                    task.tell(data)
        finally:
            source.close()

    @property
    def text(self):
        return "".join(self.said)

    @property
    def message(self):
        out = dict(role="assistant", content=self.text)
        if self.calls:
            out.update(tool_calls=[c.message() for c in self.calls], reasoning_content="".join(self.thought))
        return out


class Task:
    """Una petición del usuario, desde que la envía hasta la respuesta."""

    def __init__(self, app, talk, asked, tools, always, images=()):
        self.app, self.talk, self.asked, self.always, self.images = app, talk, asked, always, list(images)
        self.model, self.pace, self.effort = talk["model"], talk["pace"], talk["effort"]
        self.cards, self.functions = T.read_tools(tools)
        self.lines, self.halt, self.speeds, self.view, self.read = queue.Queue(), threading.Event(), [], [], set()
        self.waiting, self.answer, self.count, self.gate = None, None, 0, threading.Condition()

    def tell(self, data):
        self.lines.put(data)

    # ----- Preguntas al usuario -----

    def ask(self, **what):
        """Enseña una pregunta en la ventana y espera. None si se detiene la tarea."""
        with self.gate:
            self.count += 1
            self.waiting, self.answer = self.count, None
            self.tell(dict(ask=dict(what, n=self.count)))
            while self.answer is None and not self.halt.is_set():
                self.gate.wait(1)
            self.waiting, said = None, self.answer
        return said

    def reply(self, n, value):
        with self.gate:
            if self.waiting != n:
                raise ValueError("Esa pregunta ya no espera respuesta")
            self.answer = str(value)
            self.gate.notify_all()

    def permit(self, call):
        if self.halt.is_set():
            return False
        if call.name in self.always:
            return True
        once = call.name in NEVER
        said = self.ask(kind="permiso", id=call.id, name=call.name, args=shown(call), once=once)
        if said == "siempre" and not once:
            self.always.add(call.name)
        return said == "si" or (said == "siempre" and not once)

    def question(self, text):
        said = self.ask(kind="pregunta", text=visible(text))
        if said is None:
            raise Stopped
        return said

    def stop(self):
        self.halt.set()
        with self.gate:
            self.gate.notify_all()
        chat = self.app.chat
        if chat and chat.state == "respondiendo":
            chat.stop()

    # ----- El trabajo -----

    def work(self):
        rules = dict(role="system", content=f"{GUIA}\nCarpeta de trabajo: {self.talk['folder']}")
        start = [rules, *self.talk["messages"], dict(role="user", content=self.asked, **(dict(images=self.images) if self.images else {}))]
        run = Run(lambda m: Said(self, m), start, self.cards, self.functions, STEPS, 8000, self.permit)
        begin, error, stopped = time.time(), None, False
        self.view.append(dict(me=self.asked, **(dict(pics=self.images) if self.images else {})))
        try:
            for kind, what in run.events():
                self.note(kind, what)
        except Stopped:
            stopped = True
        except T.Full:
            error = "La tarea ya no cabe en la memoria del modelo. Empieza otra"
        except Exception as exc:  # noqa: BLE001 - se explica en la ventana
            error = str(exc) or type(exc).__name__
        stopped = stopped or self.halt.is_set()
        useful = len(self.view) > 1
        words, spent = [], sum(n / s for n, s in self.speeds if s)
        if stopped:
            words.append("Detenida. Lo que ya se hizo no se deshace")
        elif run.limited:
            words.append("Paró antes de terminar porque llegó a su límite. Escribe «sigue» para continuar")
        words.append(f"{len(run.calls)} {'paso' if len(run.calls) == 1 else 'pasos'} en {clock(time.time() - begin)}")
        if any(c.name == "ver_carpeta" for c in run.calls) or self.read:
            words.append(f"Abrió {len(self.read)} {'archivo' if len(self.read) == 1 else 'archivos'}" if self.read else "No abrió ningún archivo: solo vio los nombres")
        if spent:
            words.append(f"{sum(n for n, s in self.speeds if s) / spent:.1f} tokens por segundo".replace(".", ","))
        self.view.append(dict(note=". ".join(words)))
        if useful:
            self.talk["messages"] = closed(run._messages[1:])
            self.talk["view"] += self.view
        return dict(note=self.view[-1]["note"] if useful else "", error=error, saved=useful)

    def note(self, kind, what):
        """Apunta un suceso para la conversación guardada y lo envía a la ventana."""
        if kind in ("think", "text"):
            if self.view and kind in self.view[-1]:
                self.view[-1][kind] += what
            else:
                self.view.append({kind: what})
            self.tell({kind: what})
        elif kind == "call":
            args = shown(what)
            self.tell(dict(call=dict(id=what.id, name=what.name, args=args)))
            self.view.append(dict(call=dict(id=what.id, name=what.name, args={k: v[:SHOWN] for k, v in args.items()}, result=None, error=None)))
        else:
            if not what.error and what.name in ("leer_archivo", "mirar_archivos", "consultar_datos", "leer_imagen", "ver_imagen"):
                if what.name == "mirar_archivos":  # solo los que de verdad se abrieron
                    names = re.findall(r"^=== (.+)\n(?!No se pudo leer)", what.result, re.M)
                else:
                    names = [str(what.arguments["archivo"]).replace("\\", "/")]
                self.read |= set(names)
            done = dict(result=visible(what.result)[:SHOWN], error=what.error and visible(what.error)[:SHOWN], **(dict(pics=what.images) if what.images else {}))
            next(v["call"] for v in reversed(self.view) if v.get("call", {}).get("id") == what.id).update(done)
            self.tell(dict(result=dict(done, id=what.id)))


def shown(call):
    """Los datos de una petición tal como son, sin caracteres que puedan disfrazarlos."""
    if call.arguments is None:
        return dict(datos=visible(call.raw))
    return {visible(str(k)): visible(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in call.arguments.items()}


def closed(messages):
    """Una conversación interrumpida, completada para poder seguirla."""
    out = list(messages)
    asked = {c["id"] for m in out for c in m.get("tool_calls", ())} - {m.get("tool_call_id") for m in out}
    for m in list(out):
        out += [dict(role="tool", tool_call_id=c["id"], content="La tarea se detuvo antes de tener este resultado") for c in m.get("tool_calls", ()) if c["id"] in asked]
    if out[-1]["role"] != "assistant":
        out.append(dict(role="assistant", content="La tarea se detuvo aquí."))
    return out


def clock(seconds):
    return f"{max(1, round(seconds))} s" if seconds < 90 else f"{round(seconds / 60)} min"


class Agents:
    def __init__(self, app):
        self.app, self.folder = app, app.home / "agentes"
        self.lock, self.task, self.kit = threading.Lock(), None, None

    def view(self):
        task = self.task
        return dict(id=task.talk["id"], title=task.talk["title"], waiting=task.waiting is not None) if task else None

    def path(self, name):
        if not re.fullmatch(r"[a-z0-9]{8,40}", str(name)):
            raise ValueError("Tarea no válida")
        return self.folder / f"{name}.json"

    def list(self):
        out = []
        for p in self.folder.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append(dict(id=p.stem, title=d["title"], model=d["model"], time=p.stat().st_mtime))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(out, key=lambda d: -d["time"])

    def open(self, name):
        """Lo que enseña la ventana: sin los mensajes internos."""
        d = json.loads(self.path(name).read_text(encoding="utf-8"))
        return {k: v for k, v in d.items() if k != "messages"}

    def save(self, talk):
        self.folder.mkdir(exist_ok=True)
        path = self.path(talk["id"])
        part = path.with_suffix(".part")
        part.write_text(json.dumps(talk, ensure_ascii=False), encoding="utf-8")
        part.replace(path)

    def remove(self, name):
        if self.task and self.task.talk["id"] == name:
            raise ValueError("Esa tarea está en marcha. Detenla antes")
        self.path(name).unlink(missing_ok=True)

    def tools(self, talk):
        """Las mismas herramientas y permisos mientras no cambie lo que se le deja hacer."""
        ocr = self.app.library.reader()
        sees = eyes(self.app.library.real(talk["model"])) is not None
        key = talk["id"], talk["folder"], talk["can"], talk["web"], ocr, sees
        if self.kit is None or self.kit[0] != key:
            can = talk["can"]
            made = toolbox(talk["folder"], cambiar=can != "leer", ordenes=can == "todo", internet=talk["web"], preguntar=lambda q: self.task.question(q), ocr=ocr, ver=sees, detenida=lambda: self.task is None or self.task.halt.is_set())
            self.kit = key, made, set()
        return self.kit[1:]

    def start(self, body):
        """Comprueba la petición y devuelve los sucesos de la tarea."""
        asked, path = str(body["task"]).strip(), self.path(body["id"])
        if not asked:
            raise ValueError("Escribe qué quieres que haga")
        images = [picture(i) for i in (body.get("images") or [])[:MOST] if str(i).startswith(START)]
        if images and not eyes(self.app.library.real(str(body["model"]))):
            raise ValueError("Este modelo no puede ver imágenes. Usa Gemma 4 26B con su pieza para verlas")
        effort, pace, can = body.get("effort", "low"), body.get("pace", "normal"), body.get("can", "leer")
        if effort not in EFFORTS or pace not in PACES or can not in ("leer", "cambiar", "todo"):
            raise ValueError("Opción no válida")
        talk = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(id=body["id"], title=" ".join(asked.split())[:60], messages=[], view=[])
        talk.update(model=str(body["model"]), folder=str(workplace(body.get("folder"))), effort=effort, pace=pace, can=can, web=bool(body.get("web")))
        with self.lock:
            if self.task:
                raise ValueError("Ya hay un agente trabajando. Espera a que termine o detenlo")
            self.app.load(talk["model"], pace, bool(images) or any(m.get("images") for m in talk["messages"]))
            self.task = task = Task(self.app, talk, asked, *self.tools(talk), images)

        def work():
            end = dict(note="", error="La tarea falló", saved=False)
            try:
                end = task.work()
                if end["saved"]:
                    self.save(talk)
            except Exception as exc:  # noqa: BLE001 - la ventana debe enterarse siempre del final
                end = dict(end, error=str(exc) or type(exc).__name__)
            finally:
                self.task = None
                task.tell(dict(end=end))

        threading.Thread(target=work, daemon=True, name="agente").start()
        return self.events(task)

    def events(self, task):
        ended = False
        try:
            while not ended:
                try:
                    data = task.lines.get(timeout=3)
                except queue.Empty:
                    data = dict(waiting=True)  # así se nota si la ventana se cerró
                ended = "end" in data
                yield data
        finally:
            if not ended:
                task.stop()

    def answer(self, body):
        if not self.task:
            raise ValueError("Esa tarea ya terminó")
        self.task.reply(body.get("n"), body.get("value", ""))

    def stop(self):
        if task := self.task:
            task.stop()
