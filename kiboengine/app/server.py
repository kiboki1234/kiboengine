"""Servidor de la aplicación. Solo escucha en este equipo y rechaza peticiones de otras páginas web.

Además de la ventana, ofrece la API de OpenAI para otros programas:
    GET  /v1/models
    POST /v1/chat/completions   (con o sin stream)
"""

import base64
import io
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import psutil

from .. import __version__, memo, sampling, tuning
from ..dialog import accepts_tools
from ..hilo import TITLES, Hilo
from ..mirar import eyes
from ..tools import read_messages, read_tools
from ..tuning import read_gpu
from .agents import Agents, pick
from .bench import Bench
from .components import Graphics, driver
from .finder import Finder
from .gauge import Gauge
from .jobs import IDLE, Chat, Downloads, Runner
from .library import CATALOG, Library, consult
from .machine import Machine, estimate, nvidia_card, recommend, three, verdict
from .micro import Micro
from .oido import Ear
from .primera import First
from .twins import Twins

WEB = Path(__file__).parent / "web"
PORT = 11500
PICTURES = {"1024x1024": (1024, 1024), "1328x1328": (1328, 1328), "1664x928": (1664, 928), "928x1664": (928, 1664), "1472x1104": (1472, 1104), "1104x1472": (1104, 1472)}
SIZES = {"832x480": (832, 480), "480x832": (480, 832), "480x272": (480, 272), "640x640": (640, 640)}
# Lo que se puede hacer mientras se mide el equipo sin estropear la medida.
MODES = "tranquilo", "normal", "ultra"
CALM = r"/api/(primera|lista|medicion/parar|agente/parar|experimental/parar|salir|chat/parar|acceso-directo|microfono|conversaciones/[^/]+|modelos/consultar)"
PACES = ("silencioso", "equilibrado", "maximo")


class App:
    def __init__(self, home, models=None):
        self.home = Path(home).resolve()
        self.data = self.home / "creaciones"
        self.talks = self.home / "conversaciones"
        self.talks.mkdir(parents=True, exist_ok=True)
        self.memo = self.home / "lecturas"  # lo que los modelos ya leyeron
        self.hilo = Hilo(self.home / "memoria" / "hilo.sqlite")  # lo resumido de las conversaciones largas
        self.log_path = self.home / "app.log"
        self.log = open(self.log_path, "a", encoding="utf-8")  # noqa: SIM115
        self.library = Library(models or self.home / "models", self.home / "carpetas.json")
        self.finder = Finder(self.library)
        self.lock, self.chat, self.seen = threading.RLock(), None, time.time()
        self.runner = Runner(self.data, self.library, self.unload, self.log)
        self.downloads = Downloads(self.library, self.log)
        self.graphics, self.leaving = Graphics(self.home, self.log), threading.Event()
        self.gpu, self.closed = read_gpu(), threading.Event()
        self.machine = Machine(self.home, self.library.models)
        self.shown = threading.Event()  # la ventana ya tiene todo cargado
        self.gauge = Gauge(self.library.models)
        self.micro = Micro(self)
        self.twins = Twins(self)
        self.agents = Agents(self)
        self.ear, self.mouth = Ear(self.home, self.log), Ear(self.home, self.log)
        self.bench, self.card = Bench(self), self.gpu is None and nvidia_card()
        self.first = First(self)
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        """Mide la GPU y suelta el modelo de texto si nadie lo usa."""
        while not self.closed.wait(4):
            self.gpu = read_gpu() or self.gpu
            chat = self.chat
            if chat and chat.state == "listo" and time.time() - chat.last > IDLE:
                self.unload()
            self.ear.tick()
            self.mouth.tick()
            self.twins.tick()

    def unload(self):
        with self.lock:
            chat, self.chat = self.chat, None
        if chat:
            if chat.state == "respondiendo":
                chat.stop()
            chat.close()
            self.twins.soon()

    def heard(self, chat, done):
        """Apunta a qué velocidad respondió de verdad: con eso mejoran las estimaciones."""
        try:
            tuning.remember(chat.id, chat.pace, done.get("speed"), done.get("tokens") or 0, tuning.machine(self.gpu or {}, self.library.models))
        except (OSError, TypeError, KeyError):
            pass  # solo es una ayuda

    def guess(self, card, calculation=1.0):
        ram = psutil.virtual_memory()
        # Lo que quedaría libre sin el modelo que esté cargado ahora.
        free, vram = ram.available / 1e9 + (3 if self.chat else 0), (self.gpu or {}).get("total", 0)
        return estimate(card, free, vram, self.machine.disk, calculation) if card.get("mode") in ("enjambre", "universal", "general") else None

    def insight(self):
        """(cuánto calcula este procesador, lo que ya se sabe de cada modelo, cuánto se equivocan aquí las estimaciones)."""
        pc = tuning.machine(self.gpu or {}, self.library.models)
        table, seen = tuning.measured(pc).get("procesador"), tuning.real(pc)
        calculation = min(4.0, max(0.3, tuning.between(table, tuning.automatic(pc)["hilos"]) / tuning.PROCESSOR)) if table else 1.0
        cards = {c["id"]: c for c in (*CATALOG, *self.library.installed())} if seen else {}
        return calculation, seen, tuning.correction({k: self.guess(cards[k], calculation) for k in seen if k in cards}, seen)

    def judge(self, card, insight=None):
        """Añade a la ficha lo que cabe esperar de ella en este equipo."""
        calculation, seen, factor = insight or self.insight()
        known = card.get("id") in seen
        each = seen[card["id"]] if known else self.guess(card, calculation)
        if each and not known:
            each *= factor
        level, reason = verdict(card, self.machine.view(self.gpu), each)
        return {**card, "sources": None, "seconds_per_word": round(each, 3) if each else None, "known": known, "level": level, "reason": reason}

    def demand(self, card, usable=True):
        """Se niega con el motivo si este equipo no llega al mínimo o le falta el componente gráfico."""
        level, reason = verdict(card, self.machine.view(self.gpu))
        if level == "no":
            raise ValueError(reason)
        if usable:
            self.graphics.demand(card.get("mode"))

    def load(self, name, pace=None, images=False):
        """``images``: si lo primero que va a recibir trae imágenes. ``pace``: tranquilo, normal o ultra. Sin él se conserva el que haya. Cambiarlo vuelve a cargar el modelo."""
        if pace not in (None, *MODES):
            raise ValueError("Modo no válido")
        folder, card = self.library.ready(name, "enjambre", "universal", "general")
        self.demand(card)
        with self.lock:
            if job := self.runner.current():
                raise ValueError(f"Se está generando «{job['title']}». Espera a que termine o detenlo para conversar")
            if self.chat and self.chat.id == name and self.chat.state != "cerrado" and pace in (None, self.chat.pace):
                return self.chat
            if self.chat and self.chat.state == "respondiendo":
                raise ValueError(f"{self.chat.name} está respondiendo. Detenlo antes de cambiar de modelo o de modo")
            self.twins.stop()  # el motor necesita los discos enteros
            pace = pace or (self.chat.pace if self.chat else "normal")
            self.unload()
            self.chat = Chat(folder, card, self.log_path, pace=pace, memo=self.memo if memo.allowed(self.memo) else None, hilo=self.hilo.path, images=images)
            self.chat.ended = self.heard
            return self.chat

    def tune(self, body):
        """Ajustes del motor: con ``values`` y sin ``save``, solo dice qué pasaría."""
        pc, values = tuning.machine(self.gpu or {}, self.library.models), body.get("values")
        if self.chat:
            pc["free"] += 3  # lo que devuelve el modelo cargado
        if values is not None and body.get("save"):
            if self.chat and self.chat.state == "respondiendo":
                raise ValueError("Espera a que termine la respuesta para guardar los ajustes")
            tuning.store({**dict.fromkeys(tuning.NAMES), **values}, pc)
            self.unload()  # se aplican al cargar el modelo
            values = None
        plan = next((c for c in self.library.installed() if c["id"] == body.get("model")), None)
        return tuning.view(pc, values, plan)

    def busy(self):
        return self.first.running or self.ear.busy.locked() or self.mouth.busy.locked() or self.agents.task is not None or self.bench.running or self.micro.running or self.runner.pending() or bool(self.downloads.active) or self.graphics.process is not None or bool(self.chat and self.chat.state == "respondiendo")

    def status(self):
        ram, chat = psutil.virtual_memory(), self.chat
        return dict(
            version=__version__,
            graphics=self.graphics.view(self.gpu),
            driver=driver(self.gpu, self.card),
            bench=self.bench.view(),
            first=self.first.view(),
            micro=self.micro.view(),
            twins=self.twins.view(),
            memo=dict(auto=memo.allowed(self.memo), gb=round(memo.usage(self.memo)[0] / 1e9, 1)),
            ram=dict(total=round(ram.total / 2**30, 1), used=round((ram.total - ram.available) / 2**30, 1)),
            gpu=self.gpu,
            disk_free_gb=round(shutil.disk_usage(self.library.models).free / 1e9),
            chat=dict(id=chat.id, name=chat.name, state=chat.state, where=chat.where, pace=chat.pace) if chat else None,
            agent=self.agents.view(),
            jobs=[j.view() for j in sorted(self.runner.jobs.values(), key=lambda j: -j["created"])],
            downloads=self.downloads.view(),
            download_errors=self.downloads.errors,
            search=self.finder.view(),
        )

    def models(self):
        if self.machine.disk is None and not self.busy():
            self.machine.measure()
        insight = self.insight()
        have = [dict(self.judge(c, insight), tools=c["tools"] if c.get("mode") == "general" else c["kind"] == "texto" and accepts_tools(self.library.real(c["id"])), **self.sight(c)) for c in self.library.installed()]
        listed, ids = [self.judge(c, insight) for c in CATALOG], {c["id"] for c in have}
        texts = [c for c in listed if c["kind"] == "texto" and not c.get("check")]
        best = recommend(texts)
        picks = three([c for c in texts if c["use"] == "conversar"], shutil.disk_usage(self.library.models).free / 1e9, ids)
        return dict(
            installed=have, catalog=[c for c in listed if c["id"] not in ids], best=best, picks=[dict(role=role, **card, here=card["id"] in ids) for role, card in picks],
            machine=dict(self.machine.view(self.gpu), **self.findings()), places=self.library.places(),
        )

    def findings(self):
        """Lo que se midió y lo que se eligió con ello."""
        pc = tuning.machine(self.gpu or {}, self.library.models)
        known, auto = tuning.measured(pc), {**tuning.automatic(pc), **tuning.manual()}
        return dict(measured=known.get("fecha"), card_speed=known.get("tarjeta"), chosen={k: auto[k] for k in ("ram_expertos", "hilos", "lecturas", "tarjeta")})

    def sight(self, card):
        """Si el modelo ve imágenes y, si no, cuánto ocupa la pieza que le falta."""
        if card.get("mode") not in ("enjambre", "general"):
            return {}
        listed = next((c for c in CATALOG if c["id"] == card["id"]), {})
        sees = eyes(self.library.real(card["id"])) is not None
        return dict(sees=sees, eyes_gb=None if sees or card.get("linked") else listed.get("eyes_gb"))

    def relocate(self, body):
        """Cambia la carpeta de las descargas, o deja de mirar una anterior."""
        if self.downloads.active:
            raise ValueError("Hay una descarga en marcha. Espera a que termine o ponla en pausa")
        if self.busy():
            raise ValueError("Espera a que termine el trabajo en curso para cambiar de carpeta")
        if body.get("forget"):
            self.library.forget(body["forget"])
        else:
            folder = body.get("folder") or pick("Carpeta donde se guardarán los modelos que descargues")
            if not folder:  # se cerró la ventana sin elegir
                return self.library.places()
            self.unload()
            self.library.move(folder)
            self.machine = Machine(self.home, self.library.models)
            self.machine.disk = None  # puede ser otro disco: se mide otra vez
            self.first.look()
            self.gauge = Gauge(self.library.models)
        return self.library.places()

    def search(self, body):
        """Busca modelos en todo el PC, o en la carpeta que se elija."""
        if body.get("stop"):
            self.finder.stop()
        elif body.get("pick"):
            if folder := body.get("folder") or pick("Carpeta donde buscar modelos"):
                self.finder.start(folder)
        else:
            self.finder.start()
        return self.finder.view()

    def download(self, body):
        name = body.get("id")
        if name:
            card = next((c for c in CATALOG if c["id"] == name), None)
            if card is None:
                card = {"name": name, **self.downloads.again(name)}
            elif card.get("check"):  # la página pudo cambiar desde que se hizo esta versión
                card = {**consult(card["sources"][0]["repo"]), "name": card["name"]}
        else:
            card = consult(body["repo"], body.get("file"))
            if self.library.path(card["id"]).exists():
                raise ValueError(f"{card['id']} ya está en la biblioteca")
        self.demand({"kind": "texto", **card}, usable=False)
        if card.get("local"):  # ya está en este PC: solo se apunta dónde
            self.library.link(card)
            return dict(ok=True)
        self.downloads.start(card)
        return dict(ok=True)

    def make_video(self, body):
        scenes = [s.strip() for s in body.get("scenes", []) if s.strip()]
        if not 1 <= len(scenes) <= 24 or max(map(len, scenes)) > 3000:
            raise ValueError("Escribe entre 1 y 24 escenas")
        if body.get("size") not in SIZES or body.get("frames") not in (17, 33, 49, 65, 81):
            raise ValueError("Tamaño o duración no válidos")
        self.demand(self.library.ready(body["model"], "video-grande")[1])
        width, height = SIZES[body["size"]]
        links = self.links(body, len(scenes), first=True)
        options = dict(model=body["model"], scenes=scenes, links=links, width=width, height=height, frames=body["frames"])
        options["guess"] = max(1.0, float(body.get("guess") or 1)) if body.get("guess") else None  # para corregir la siguiente
        start = picture(body["image"]).convert("RGB") if links[0] == "imagen" else None
        with self.runner.wake:  # la imagen tiene que estar antes de que empiece
            job = self.runner.add("video", scenes[0][:80], **options, **common(body))
            if start:
                start.save(job.folder / "inicio.png")
        return job.view()

    def make_image(self, body):
        prompt = str(body.get("prompt") or "").strip()
        if not 1 <= len(prompt) <= 4000:
            raise ValueError("Describe la imagen, en menos de 4.000 letras")
        if body.get("size") not in PICTURES:
            raise ValueError("Tamaño no válido")
        self.demand(self.library.ready(body["model"], "imagen")[1])
        width, height = PICTURES[body["size"]]
        return self.runner.add("imagen", prompt[:80], model=body["model"], prompt=prompt, width=width, height=height, **common(body)).view()

    def links(self, body, count, first):
        """Cómo empieza cada escena: 'corte', 'sigue' desde la anterior o, la primera, 'imagen'."""
        links = body.get("links") or ["corte"] * count
        if len(links) != count or any(k not in ("corte", "sigue", "imagen") for k in links):
            raise ValueError("Enlace entre escenas no válido")
        if (first and links[0] == "sigue") or "imagen" in links[1 if first else 0 :]:
            raise ValueError("Enlace entre escenas no válido")
        if any(k != "corte" for k in links):
            self.demand(self.library.continuer()[1])
        return links

    def extend_video(self, name, body):
        scenes = [s.strip() for s in body.get("scenes", []) if s.strip()]
        have = len(self.runner.get(name)["options"].get("scenes", []))
        if not scenes or have + len(scenes) > 24 or max(map(len, scenes)) > 3000:
            raise ValueError("Escribe qué pasa a continuación. Un vídeo admite hasta 24 escenas")
        self.runner.extend(name, scenes, self.links(body, len(scenes), first=False), float(body.get("guess") or 0))

    def make_shape(self, body):
        self.demand(self.library.ready(body["model"], "3d")[1])
        if body.get("resolution") not in (256, 512):
            raise ValueError("Detalle no válido")
        image = picture(body["image"])
        title = str(body.get("name") or "Imagen")[:80]
        extra = body.get("sides") or {}
        if not isinstance(extra, dict) or set(extra) - {"atras", "izquierda", "derecha"}:
            raise ValueError("Foto adicional no válida")
        photos = {side: picture(data) for side, data in extra.items()}
        with self.runner.wake:  # la imagen tiene que estar antes de que empiece
            job = self.runner.add("3d", title, model=body["model"], resolution=body["resolution"], color=bool(body.get("color", True)), sides=sorted(photos), **common(body))
            image.save(job.folder / "imagen.png")
            for side, photo in photos.items():
                photo.save(job.folder / f"{side}.png")
        return job.view()

    def conversation(self, name):
        if not re.fullmatch(r"[a-z0-9]{8,40}", name):
            raise ValueError("Conversación no válida")
        return self.talks / f"{name}.json"

    def conversations(self):
        out = []
        for p in self.talks.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append(dict(id=p.stem, title=d["title"], model=d.get("model"), time=p.stat().st_mtime))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(out, key=lambda d: -d["time"])

    def close(self):
        self.closed.set()
        self.finder.stop()
        self.ear.close()
        self.mouth.close()
        self.agents.stop()
        self.twins.stop()
        self.bench.stop()
        self.micro.stop()
        self.downloads.close()
        self.graphics.stop()
        self.runner.close()
        self.unload()


def picture(data):
    import io

    from PIL import Image, ImageOps

    try:
        image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        if image.width * image.height > 60e6:
            raise ValueError("La imagen es demasiado grande")
        return ImageOps.exif_transpose(image).convert("RGBA")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow lanza muchos tipos
        raise ValueError("No se pudo leer la imagen. Usa PNG, JPG o WebP") from exc


def common(body):
    seed, pace = body.get("seed"), body.get("pace", "equilibrado")
    if pace not in PACES:
        raise ValueError("Ritmo no válido")
    seed = int(seed) if seed not in (None, "") else int.from_bytes(os.urandom(3), "big")
    return dict(seed=max(0, min(seed, 2**31 - 100)), pace=pace)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    app = None

    def log_message(self, *_):
        pass

    def allowed(self):
        """Una página web cualquiera no puede usar este servidor desde el navegador del usuario."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        good = self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)
        if not good or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.reply(dict(error="Petición no permitida"), 403)
            return False
        return True

    def head(self, status, kind, length=None, **extra):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'")
        for k, v in extra.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()

    def reply(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode()
        if status >= 400:
            self.close_connection = True
        self.head(status, "application/json; charset=utf-8", len(raw))
        self.wfile.write(raw)

    def file(self, path):
        if not path.is_file():
            return self.reply(dict(error="No encontrado"), 404)
        size, start, end = path.stat().st_size, 0, None
        kind = {".js": "text/javascript", ".glb": "model/gltf-binary"}.get(path.suffix) or mimetypes.guess_type(path.name)[0]
        kind = (kind or "application/octet-stream") + ("; charset=utf-8" if path.suffix in (".html", ".js", ".css", ".txt") else "")
        if m := re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")):
            start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
            if start > end:
                return self.reply(dict(error="Rango no válido"), 416)
            self.head(206, kind, end - start + 1, Content_Range=f"bytes {start}-{end}/{size}", Accept_Ranges="bytes")
        else:
            end = size - 1
            self.head(200, kind, size, Accept_Ranges="bytes")
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0 and (block := f.read(min(left, 2**20))):
                self.wfile.write(block)
                left -= len(block)

    def body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 60 * 2**20:
            raise ValueError("El envío pasa de 60 MB")
        raw = self.rfile.read(length)
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            raise ValueError("Se esperaba JSON")
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Se esperaba un objeto JSON")
        return data

    def handle_safely(self, action):
        if not self.allowed():
            return
        try:
            action()
        except (BrokenPipeError, ConnectionError):
            self.close_connection = True
        except KeyError as exc:
            self.reply(dict(error=f"Falta {exc}"), 400)
        except (ValueError, OSError) as exc:
            self.reply(dict(error=str(exc)), 400)

    def do_GET(self):  # noqa: N802
        self.handle_safely(self.get)

    def do_POST(self):  # noqa: N802
        self.handle_safely(self.post)

    def do_DELETE(self):  # noqa: N802
        self.handle_safely(self.delete)

    def get(self):
        path, app = unquote(urlsplit(self.path).path), self.app
        if path == "/":
            return self.file(WEB / "index.html")
        if path in ("/app.js", "/agentes.js", "/voz.js", "/habla.js", "/ajustes.js", "/imagenes.js", "/tema.js", "/visor.js", "/estilo.css", "/icono.svg", "/investigacion.html", "/investigacion.js", "/investigacion.json"):
            return self.file(WEB / path[1:])
        if path == "/api/estado":
            app.seen = time.time()
            return self.reply(app.status())
        if path == "/api/medidor":
            return self.reply(app.gauge.read())
        if path == "/api/modelos":
            return self.reply(app.models())
        if path == "/api/buscar":
            return self.reply(dict(app.finder.view(), found=[app.judge(c) for c in list(app.finder.found.values())]))
        if path == "/api/conversaciones":
            return self.reply(app.conversations())
        if path == "/api/agentes":
            return self.reply(app.agents.list())
        if m := re.fullmatch(r"/api/agentes/([^/]+)", path):
            return self.reply(app.agents.open(m[1]))
        if m := re.fullmatch(r"/api/memoria/([a-z0-9]{8,40})", path):
            return self.reply([dict(id=f["id"], kind=TITLES[f["kind"]], text=app.hilo.line(f)) for f in app.hilo.facts(m[1])])
        if m := re.fullmatch(r"/api/conversaciones/([^/]+)", path):
            return self.file(app.conversation(m[1]))
        if m := re.fullmatch(r"/creaciones/([\w-]+)/(video\.mp4|modelo\.glb|vista\.png|portada\.png|entrada\.png|imagen\.png)", path):
            return self.file(app.runner.get(m[1]).folder / m[2])
        if m := re.fullmatch(r"/mediciones/([\w-]+)\.txt", path):
            return self.file(app.bench.file(m[1]))
        if path == "/v1/models":
            ready = [c for c in app.library.installed() if c["kind"] == "texto" and not c["problem"]]
            return self.reply(dict(object="list", data=[dict(id=c["id"], object="model", owned_by="local") for c in ready]))
        return self.reply(dict(error="No encontrado"), 404)

    def post(self):
        path, app = unquote(urlsplit(self.path).path), self.app
        if path == "/api/voz":
            return self.hear()
        body = self.body()
        if app.bench.running and not re.fullmatch(CALM, path):
            raise ValueError("Se está midiendo el PC. Espera a que termine o detén la medición en Este PC")
        if app.first.running and not re.fullmatch(CALM, path):
            raise ValueError("Se está midiendo el PC. Termina en menos de un minuto")
        if path == "/api/medicion":
            app.twins.stop()
            app.bench.start(body["model"])
            return self.reply(dict(ok=True))
        if path == "/api/medicion/parar":
            app.bench.stop()
            return self.reply(dict(ok=True))
        if path == "/api/experimental":
            app.twins.stop()
            app.micro.start(body["model"], str(body["text"]), body.get("count", 8))
            return self.reply(dict(ok=True))
        if path == "/api/experimental/parar":
            app.micro.stop()
            return self.reply(dict(ok=True))
        if path == "/v1/chat/completions":
            return self.completions(body)
        if path == "/v1/audio/speech":
            return self.speech(body)
        if path == "/api/hablar":
            return self.send(self.voice(body))
        if path == "/api/chat":
            return self.talk(body)
        if path == "/api/agente":
            return self.send(app.agents.start(body))
        if path == "/api/agente/responder":
            app.agents.answer(body)
            return self.reply(dict(ok=True))
        if path == "/api/agente/parar":
            app.agents.stop()
            return self.reply(dict(ok=True))
        if path == "/api/agente/carpeta":
            return self.reply(dict(folder=pick()))
        if path == "/api/chat/parar":
            if app.chat:
                app.chat.stop()
            return self.reply(dict(ok=True))
        if path == "/api/chat/cargar":
            app.load(body["model"])
            return self.reply(dict(ok=True))
        if path == "/api/chat/soltar":
            app.unload()
            return self.reply(dict(ok=True))
        if path == "/api/modelos/consultar":
            return self.reply(app.judge(consult(body["repo"], body.get("file"))))
        if path == "/api/segundo-disco":
            app.twins.set(bool(body.get("auto")))
            return self.reply(app.twins.view())
        if path == "/api/ajustes":
            return self.reply(app.tune(body))
        if path == "/api/ajustes/medir":
            if app.busy():
                raise ValueError("Espera a que termine el trabajo en curso: la medida saldría mal")
            app.twins.stop()
            app.unload()
            tuning.measure(app.library.models, tuning.machine(app.gpu or {}, app.library.models))
            return self.reply(app.tune(body))
        if path == "/api/primera":
            app.first.skip() if body.get("skip") else app.first.stop() if body.get("stop") else app.first.start()
            return self.reply(app.first.view())
        if path == "/api/lecturas":
            if "auto" in body:
                memo.allow(app.memo, bool(body["auto"]))
                if not (app.chat and app.chat.state == "respondiendo"):
                    app.unload()  # el modelo lo tiene en cuenta al cargarse
            if body.get("clear") or not body.get("auto", True):
                memo.clear(app.memo)
            return self.reply(dict(ok=True))
        if path == "/api/componente":
            app.graphics.stop() if body.get("stop") else app.graphics.install(app.gpu)
            return self.reply(dict(ok=True))
        if path == "/api/lista":
            app.shown.set()
            return self.reply(dict(ok=True))
        if path == "/api/salir":
            app.leaving.set()
            return self.reply(dict(ok=True))
        if path == "/api/equipo/medir":
            if app.busy():
                raise ValueError("Espera a que termine el trabajo en curso: la medida saldría mal")
            app.machine.measure()
            return self.reply(app.machine.view(app.gpu))
        if path == "/api/carpetas":
            return self.reply(app.relocate(body))
        if path == "/api/buscar":
            return self.reply(app.search(body))
        if path == "/api/buscar/anadir":
            app.finder.take([str(n) for n in body["ids"]])
            return self.reply(dict(ok=True))
        if path == "/api/modelos/descargar":
            return self.reply(app.download(body))
        if path == "/api/modelos/pausar":
            app.downloads.pause(body["id"])
            return self.reply(dict(ok=True))
        if path == "/api/video":
            return self.reply(app.make_video(body))
        if path == "/api/imagen":
            return self.reply(app.make_image(body))
        if path == "/api/3d":
            return self.reply(app.make_shape(body))
        if m := re.fullmatch(r"/api/trabajos/([\w-]+)/(parar|continuar|carpeta|escenas|quitar)", path):
            if m[2] == "escenas":
                app.extend_video(m[1], body)
            elif m[2] == "carpeta":
                folder = app.runner.get(m[1]).folder
                if os.name == "nt":
                    os.startfile(folder)  # noqa: S606 - carpeta creada por la aplicación
                else:
                    from .linux import reveal

                    reveal(folder)
            else:
                dict(parar=app.runner.stop, continuar=app.runner.resume, quitar=app.runner.shorten)[m[2]](m[1])
            return self.reply(dict(ok=True))
        if m := re.fullmatch(r"/api/conversaciones/([^/]+)", path):
            target = app.conversation(m[1])
            part = target.with_suffix(".part")
            part.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
            part.replace(target)
            return self.reply(dict(ok=True))
        if path == "/api/microfono":
            if os.name != "nt":
                raise ValueError("Abre los permisos del micrófono en los ajustes del sistema")
            os.startfile("ms-settings:privacy-microphone")
            return self.reply(dict(ok=True))
        if path == "/api/acceso-directo":
            from .desktop import shortcut

            return self.reply(dict(path=shortcut(app.home), where="el escritorio" if os.name == "nt" else "el menú de aplicaciones"))
        return self.reply(dict(error="No encontrado"), 404)

    def delete(self):
        path, app = unquote(urlsplit(self.path).path), self.app
        if m := re.fullmatch(r"/api/modelos/([^/]+)", path):
            if app.bench.running:
                raise ValueError("Se está midiendo el PC. Espera a que termine")
            if app.micro.running and app.micro.model == m[1]:
                raise ValueError("Ese modelo se está usando en Experimental")
            if app.chat and app.chat.id == m[1]:
                app.unload()
            for side in (app.ear, app.mouth):
                if side.root == app.library.real(m[1]):
                    side.close()
            if app.runner.pending() and any(j["options"]["model"] == m[1] for j in app.runner.jobs.values() if j["status"] in ("en marcha", "en cola")):
                raise ValueError("Ese modelo se está usando")
            app.downloads.pause(m[1])
            app.twins.forget(app.library.path(m[1]))
            app.library.remove(m[1])
            memo.clear(app.memo)
        elif m := re.fullmatch(r"/api/memoria/([a-z0-9]{8,40})/(\d+)", path):
            app.hilo.drop(m[1], int(m[2]))
        elif m := re.fullmatch(r"/api/agentes/([^/]+)", path):
            app.agents.remove(m[1])
            memo.clear(app.memo)
        elif m := re.fullmatch(r"/api/trabajos/([\w-]+)", path):
            app.runner.remove(m[1])
        elif m := re.fullmatch(r"/api/conversaciones/([^/]+)", path):
            app.conversation(m[1]).unlink(missing_ok=True)
            app.hilo.forget(m[1])
            memo.clear(app.memo)  # las lecturas salen de las conversaciones: no debe quedar rastro de la borrada
        else:
            return self.reply(dict(error="No encontrado"), 404)
        return self.reply(dict(ok=True))

    def limit(self, body):
        return max(1, min(int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096), 16384))

    def pieces(self, body):
        """Valida los mensajes, carga el modelo y devuelve los trozos de la respuesta."""
        if self.app.agents.task:
            raise ValueError("Hay un agente trabajando. Espera a que termine o detenlo en Agentes")
        messages, tools = [], None
        choice = body.get("tool_choice") or "auto"
        if choice not in ("auto", "none"):
            raise ValueError("tool_choice solo admite auto o none")
        if body.get("tools") and choice == "auto":
            tools = read_tools(body["tools"])[0]
        for m in body["messages"]:
            messages.append(dict(m, role="system" if m["role"] == "developer" else m["role"]))
        messages = read_messages(messages)
        limit = self.limit(body)
        effort = body.get("reasoning_effort") or body.get("effort") or "low"
        if effort not in ("low", "medium", "high"):
            raise ValueError("Esfuerzo no válido")
        talk = body.get("talk")
        if talk is not None and not re.fullmatch(r"[a-z0-9]{8,40}", str(talk)):
            raise ValueError("Conversación no válida")
        chosen = sampling.check(body.get("temperature"), body.get("top_p"), body.get("seed"))
        return self.app.load(body["model"], body.get("pace"), any(m.get("images") for m in messages)).ask(messages, limit, effort, talk, chosen, tools)

    def stream(self):
        self.close_connection = True
        self.head(200, "text/event-stream; charset=utf-8", Connection="close")

    def event(self, data):
        self.wfile.write(f"data: {data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    def hear(self):
        """Audio de la ventana, en 16 bits a 16 kHz, a texto."""
        app, asked = self.app, parse_qs(urlsplit(self.path).query)
        if app.bench.running:
            raise ValueError("Se está midiendo el PC. Espera a que termine o detén la medición en Este PC")
        if (self.headers.get("Content-Type") or "") != "application/octet-stream":
            raise ValueError("Se esperaba audio")
        folder, card = app.library.ready(asked.get("modelo", [""])[0], "oido")
        app.demand(card)
        path = app.ear.save(self.rfile, int(self.headers.get("Content-Length") or 0))
        self.send(app.ear.hear(folder, path, asked.get("idioma", [""])[0] or None))

    def voice(self, body):
        """Un texto a sonido, según va."""
        app, text = self.app, body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Escribe lo que quieres escuchar")
        if len(text) > 200_000:
            raise ValueError("El texto pasa de 200.000 letras. Divídelo en partes")
        folder, card = app.library.ready(body.get("model") or "", "habla")
        app.demand(card)
        order = dict(text=text, voice=None if body.get("voice") in (None, "") else int(body["voice"]), speed=float(body.get("speed") or 1), language=body.get("language") or None)
        if body.get("sample"):  # 16 bits a 16 kHz, en base64
            data = base64.b64decode(body["sample"])
            order["sample"] = str(app.mouth.save(io.BytesIO(data), len(data)))
        return app.mouth.say(folder, order)

    def speech(self, body):
        """Como la API de OpenAI: responde con el WAV entero."""
        if body.get("response_format", "wav") not in ("wav", "pcm"):
            raise ValueError("Solo se admite response_format «wav» o «pcm»")
        voice, sound, rate = body.get("voice"), [], 0
        named = next((v["id"] for v in self.app.library.ready(body.get("model") or "", "habla")[1].get("voices", []) if str(voice).lower() in (str(v["id"]), v["name"].lower())), None)
        for data in self.voice(dict(model=body.get("model"), text=body.get("input"), voice=named, speed=body.get("speed"), language=body.get("language"))):
            if data.get("error"):
                raise ValueError(data["error"])
            if "sound" in data:
                sound.append(base64.b64decode(data["sound"]))
                rate = data["rate"]
        raw = b"".join(sound)
        if body.get("response_format") != "pcm":
            out = io.BytesIO()
            with wave.open(out, "wb") as f:
                f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
                f.writeframes(raw)
            raw = out.getvalue()
        self.head(200, "audio/wav" if body.get("response_format") != "pcm" else "application/octet-stream", len(raw))
        self.wfile.write(raw)

    def talk(self, body):
        self.send(self.pieces(body))

    def send(self, pieces):
        try:
            first = next(pieces)  # un error aquí todavía puede ser una respuesta normal
            self.stream()
            self.event(first)
            try:
                for data in pieces:
                    self.event(data)
            except ValueError as exc:  # con la respuesta empezada, el error viaja dentro de ella
                self.event(dict(error=str(exc)))
        finally:
            pieces.close()

    def completions(self, body):
        if body.get("functions"):
            raise ValueError("«functions» es el formato antiguo: usa «tools»")
        pieces, name, made = self.pieces(body), f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        base = dict(id=name, created=made, model=body["model"])

        def chunk(delta, reason=None):
            return dict(base, object="chat.completion.chunk", choices=[dict(index=0, delta=delta, finish_reason=reason)])

        def safe():
            try:
                yield from pieces
            except ValueError as exc:
                yield dict(error=str(exc))

        said, calls, done, streaming = [], [], {}, False
        try:
            for data in safe():
                if "error" in data:
                    if streaming:
                        return self.event(dict(error=dict(message=data["error"])))
                    raise ValueError(data["error"])
                if body.get("stream") and not streaming:
                    self.stream()
                    self.event(chunk(dict(role="assistant", content="")))
                    streaming = True
                if "text" in data:
                    said.append(data["text"])
                    if streaming:
                        self.event(chunk(dict(content=data["text"])))
                elif "call" in data:
                    if streaming:
                        self.event(chunk(dict(tool_calls=[dict(data["call"], index=len(calls))])))
                    calls.append(data["call"])
                elif streaming and "think" in data:
                    self.event(chunk(dict(reasoning_content=data["think"])))
                elif streaming and "done" not in data:
                    self.wfile.write(b": espera\n\n")
                    self.wfile.flush()
                done = data.get("done", done)
            reason = "tool_calls" if calls else "length" if (done.get("tokens") or 0) >= self.limit(body) else "stop"
            if streaming:
                self.event(chunk({}, reason))
                return self.event("[DONE]")
            message = dict(role="assistant", content="".join(said))
            if calls:
                message.update(content="".join(said) or None, tool_calls=calls)
            usage = dict(completion_tokens=done.get("tokens"))
            return self.reply(dict(base, object="chat.completion", choices=[dict(index=0, message=message, finish_reason=reason)], usage=usage))
        finally:
            pieces.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # en Windows permitiría dos servidores en el mismo puerto


def serve(home, port=PORT, models=None):
    server = Server(("127.0.0.1", port), type("H", (Handler,), {}))
    try:
        server.RequestHandlerClass.app = App(home, models)
    except BaseException:
        server.server_close()
        raise
    return server
