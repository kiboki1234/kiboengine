"""Modo general: cualquier modelo de texto en GGUF, aunque KiboEngine no tenga su ficha.

El cálculo lo hace llama.cpp (licencia MIT, https://github.com/ggml-org/llama.cpp), que conoce casi todas las familias y
usa tarjetas NVIDIA, AMD e Intel. KiboEngine mira el archivo y el equipo y decide el reparto: cuánta conversación cabe,
qué va a la tarjeta, si los pesos caben en la RAM o hay que leerlos del disco, y cuántos núcleos se usan.

    python -m kiboengine general MODELO.gguf          qué ajustes usaría aquí
    python -m kiboengine general --instalar           descarga llama.cpp oficial
"""

import argparse
import atexit
import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections import deque
from pathlib import Path

from . import tuning
from .core.gguf import layout
from .core.store import gguf_file
from .tools import Full

BUILD = "b13638"
SYSTEMS = {  # el paquete oficial de cada sistema y su huella
    "nt": ("win-vulkan-x64.zip", "3fcf65cb3fcf67e4d8f5aef195891af0b5f789bd2da34deddda16f36cd773b05", 31),
    "posix": ("ubuntu-vulkan-x64.tar.gz", "e5cccb60b9e434a8a45cd838684c584ea2aa761d6d855e194241283645d9095d", 29),
}
PACKAGE, DIGEST, WEIGHT = SYSTEMS["nt" if os.name == "nt" else "posix"]
OFFICIAL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-{PACKAGE}"
PROGRAM = "llama-server.exe" if os.name == "nt" else "llama-server"
MIB, GIB = 2**20, 2**30
READY = platform.machine().lower() in ("amd64", "x86_64") and sys.platform in ("win32", "linux")  # hay paquete oficial para este equipo
MISSING = "Falta llama.cpp, que ejecuta este modelo. " + ("Instálalo con: python -m kiboengine general --instalar" if READY else "Instálalo y deja llama-server en el PATH")


def own_folder():
    return tuning.place().parent / "llama.cpp"


def engine():
    """El programa de llama.cpp: el que se indique, el del instalador, el descargado o el del sistema."""
    if chosen := os.environ.get("KIBO_LLAMA"):
        return Path(chosen) if Path(chosen).is_file() else None
    for folder in (Path(__file__).parent / "_llama", own_folder()):
        if (folder / PROGRAM).is_file():
            return folder / PROGRAM
    found = shutil.which(PROGRAM)
    return Path(found) if found else None


def needed(name):
    """Lo que hace falta de su paquete para conversar: el servidor, sus bibliotecas y las licencias."""
    return name == PROGRAM or name.startswith("LICENSE") or (re.search(r"\.dll$|\.so(\.\d+)*$", name) and not re.search(r"-(bench|cli|completion|perplexity|quantize|fit-params|batched-bench)-impl|rpc", name))


def unpack(archive, folder):
    """Saca de su paquete oficial solo lo necesario, tras comprobar que es el esperado."""
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("El paquete de llama.cpp no es el esperado. No se ha instalado")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                name = Path(item.filename).name
                if not item.is_dir() and needed(name):
                    (folder / name).write_bytes(z.read(item))
    else:
        with tarfile.open(archive) as t:
            for item in t:
                name = Path(item.name).name
                if not needed(name) or not (item.isfile() or item.issym()):
                    continue
                (folder / name).unlink(missing_ok=True)
                if item.issym():
                    (folder / name).symlink_to(Path(item.linkname).name)
                else:
                    (folder / name).write_bytes(t.extractfile(item).read())
                    (folder / name).chmod(0o755 if name == PROGRAM else 0o644)
    shutil.copyfile(Path(__file__).with_name("_llama-LICENSE.txt"), folder / "LICENSE.txt")
    (folder / "VERSION.txt").write_text(f"llama.cpp {BUILD}, sin cambios\n{OFFICIAL}\n", encoding="utf-8")


def install(say=print):
    if not READY:
        raise ValueError(MISSING)
    import tempfile
    import urllib.request

    say(f"Descargando llama.cpp {BUILD} de su página oficial, {WEIGHT} MB")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / PACKAGE
        with urllib.request.urlopen(OFFICIAL, timeout=60) as r, archive.open("wb") as f:  # noqa: S310 - dirección fija
            shutil.copyfileobj(r, f)
        unpack(archive, own_folder())
    say(f"Listo en {own_folder()}")


# --- El archivo


def study(path, facts=None, sizes=None):
    """Lo que hay que saber de un GGUF para repartirlo. No lee los pesos. ``path`` es su primera parte si tiene varias."""
    if facts is None:
        path, sizes = Path(path), {}
        for i, part in enumerate(parts(path)):
            if not part.is_file():
                raise ValueError(f"Falta una parte del modelo: {part.name}")
            data, found = layout(part)
            facts = data if i == 0 else facts
            sizes.update(found)
    arch = facts.get("general.architecture")
    if not arch or facts.get("general.type", "model") != "model" or arch == "clip":
        raise ValueError("Este GGUF no es un modelo de texto. Puede ser la parte de imagen o un adaptador de otro modelo")

    def get(key, other=None):
        value = facts.get(f"{arch}.{key}")
        return other if value is None else value

    if get("pooling_type") or not any(k.startswith(("output", "token_embd")) for k in sizes):
        raise ValueError("Este modelo no conversa: sirve para buscar o clasificar textos")
    layers = int(get("block_count", 1))
    heads, kv = get("attention.head_count", 0), get("attention.head_count_kv")
    heads = max(heads) if isinstance(heads, (tuple, list)) else heads
    kv = heads if kv is None else kv
    many = kv if isinstance(kv, (tuple, list)) else [kv] * layers
    # Las familias mixtas solo guardan la conversación entera en algunas capas (en Qwen 3.6, una de cada cuatro).
    if isinstance(brief := get("attention.recurrent_layers"), (tuple, list)):
        many = [0 if r else n for n, r in zip(many, brief)]
    elif (gap := int(get("full_attention_interval", 0) or 0)) > 1:
        many = [n if (i + 1) % gap == 0 else 0 for i, n in enumerate(many)]
    each = get("embedding_length", 0) // max(1, heads or 1)
    wide = get("attention.key_length", each) + get("attention.value_length", each)
    # Otras solo recuerdan una ventana corta en casi todas las capas (Gemma 4 26B, en 25 de 30). Eso ocupa siempre lo mismo.
    short, window = get("attention.sliding_window_pattern"), int(get("attention.sliding_window", 0) or 0)
    fixed = 0
    if window and isinstance(short, (tuple, list)) and len(short) == len(many):
        near = get("attention.key_length_swa", get("attention.key_length", each)) + get("attention.value_length_swa", get("attention.value_length", each))
        fixed = sum(n for n, s in zip(many, short) if s) * near * 2 * (window + 512)
        many = [0 if s else n for n, s in zip(many, short)]
    remembers = sum(many) * wide * 2
    total = sum(sizes.values())
    experts, used = int(get("expert_count", 0) or 0), int(get("expert_used_count", 0) or 0)
    apart = sum(n for k, n in sizes.items() if "_exps." in k) if experts and used else 0
    word = total - apart + (apart * used // experts if apart else 0)
    template = facts.get("tokenizer.chat_template") or ""
    return dict(
        arch=arch, name=facts.get("general.name") or "", layers=layers, total=total, experts=experts if apart else 0, used=used, apart=apart,
        word=word, token_bytes=remembers, fixed_bytes=fixed, table=sum(n for k, n in sizes.items() if k.startswith("token_embd")), trained=int(get("context_length", 0) or 0), tools=bool(re.search(r"\btools\b", template)),
    )  # fmt: skip


def parts(path):
    """Todas las partes de un modelo repartido en varios archivos."""
    path = Path(path)
    m = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name)
    return [path.with_name(f"{m[1]}-{i:05}-of-{m[3]}.gguf") for i in range(1, int(m[3]) + 1)] if m else [path]


def plan(path):
    """Ficha para ``run.inspect``."""
    s = study(path)
    word = s["word"] / 1e9
    return dict(
        mode="general", arch=s["arch"], total_gb=round(s["total"] / 1e9, 1), per_token_gb=round(word, 2), shared_gb=round(min(2.0, 0.4 + s["token_bytes"] * 4096 / 1e9), 1), tools=s["tools"],
        reason=f"{s['arch']}: con llama.cpp, repartido por KiboEngine" + (f". {s['experts']} expertos por capa y {s['used']} por palabra" if s["experts"] else ""),
    )  # fmt: skip


# --- El reparto


# Parte de la RAM del equipo que puede ocupar un modelo que no cabe. Con 16 GB y Qwen 3.6 35B, bajar de 10 a 8 GB costó un
# 5 % de velocidad; a 6, un 15 %, y a 4, un 30 % (28 de diciembre de 2026).
SHARE = dict(tranquilo=0.3, normal=0.5, ultra=1)


def context_for(s, wished, ram, fixed=False):
    """Tokens de conversación: los pedidos, si el modelo llega y no pasan de un sexto de la RAM del equipo."""
    out = min(wished, s["trained"] or wished)
    while not fixed and out > 4096 and s["token_bytes"] * out > ram / 6:
        out //= 2
    return max(256, out)


def arrange(path, s, pc, pace="normal", context=32768, chosen=None, eyes=0, near=True):
    """Argumentos de llama-server para este modelo en este equipo. ``pc``: ``tuning.machine``, en GB. ``chosen``: ajustes propios.
    ``eyes``: bytes de la pieza que ve imágenes, si se abre con ella. ``eyes_card`` dice si va en la tarjeta.
    ``near=False`` la deja en el procesador."""
    mine = tuning.manual() if chosen is None else chosen
    # Aquí la tarjeta puede ser de cualquier marca: solo se descarta si el usuario lo pide.
    value = {**tuning.automatic(pc, pace), "tarjeta": True, **mine}
    context = context_for(s, mine.get("contexto") or context, pc["ram"] * GIB, "contexto" in mine)
    video = max(0.0, pc["vram"] - value["video_libre"] - 0.5) * GIB if value["tarjeta"] else 0
    fixed = s.get("fixed_bytes", 0)
    talk = s["token_bytes"] * context + fixed
    room = (pc["free"] - value["ram_libre"]) * GIB  # RAM que se puede llenar
    # Mirar una imagen con el procesador tardaba 16 segundos y con la tarjeta, 1 (Gemma 4 26B en una RTX 3050 Ti de 4 GB, 29 de
    # diciembre de 2026). En una tarjeta pequeña, esa pieza cabe si todos los expertos se quedan en la RAM.
    sees, bare, spare = eyes + 190 * MIB, s["total"] - s["apart"] if s["experts"] else 0, 340 * MIB
    tight, narrow = False, max(0.0, pc["vram"] - min(value["video_libre"], 0.25) - 0.5) * GIB if value["tarjeta"] else 0
    if near and eyes and bare and video < 2 * sees + bare + talk:
        lean, brief = bare - s.get("table", 0) + sees + spare + fixed, context
        while brief > 8192 and lean + s["token_bytes"] * brief > narrow:
            brief //= 2
        if tight := lean + s["token_bytes"] * brief <= narrow:
            context, talk = brief, s["token_bytes"] * brief + fixed
    eyes_card = near and bool(eyes) and (tight or video > 2 * sees)
    if eyes_card and not tight:
        video -= sees
    elif eyes and not eyes_card:
        room -= eyes
    whole = s["total"] + talk < video
    outside = 0 if whole else max(0, s["total"] - (0 if s["experts"] else max(0, video - talk)))
    fits = outside + (0 if video else talk) < room
    args = ["--model", str(path), "--ctx-size", context, "--parallel", 1, "--threads", value["hilos"], "--no-ui", "--no-slots"]
    # Lo ya leído se conserva en la propia conversación. La copia extra de llama.cpp llega a 8 GB: aquí no cabe.
    args += ["--cache-ram", 512 if pc["ram"] >= 24 else 0]
    if not value["tarjeta"]:
        args += ["--device", "none"]
    elif tight:
        args += ["--fit", "off", "--gpu-layers", "all", "--cpu-moe"]
        # La tabla de palabras, también en la RAM. Escribe a 5,6 tokens/s en vez de 9,5, pero con ella en la tarjeta de 4 GB no
        # cabían 8.192 tokens. Con la conversación en 8 bits cabían 16.384, a 10 tokens/s, y cada imagen se leía en 30 s en vez de 9.
        if bare + sees + talk + spare > narrow:
            args += ["--override-tensor", r"token_embd\.weight=CPU"]
    else:
        args += ["--fit", "on", "--fit-target", int(value["video_libre"] * 1024)]
        if s["experts"] and not whole:
            # Los expertos más usados, en la tarjeta. De los que faltan, casi todos los calcula el procesador: copiarlos a la
            # tarjeta en cada palabra escribía a 2,2 tokens/s y así, a 5,4 (Qwen3 30B, 28 de diciembre de 2026).
            args += ["--moe-cache-fit", "--moe-cache-cpu-share", 0.95]
    if not fits:
        # Reordenar los pesos exige una segunda copia en RAM. Sin ella, Windows suelta y vuelve a leer lo que haga falta.
        args += ["--no-repack", "--load-mode", "mmap"]
    # Un modelo denso usa todos sus pesos en cada palabra y siempre en el mismo orden. Si el tope deja fuera aunque sea 1 GB,
    # Windows suelta cada trozo justo antes de volver a necesitarlo y se lee casi entero del disco: Dolphin 24B pasó de 1,6 a
    # 0,3 tokens/s (29 de diciembre de 2026). Si falta poco, mejor sin tope: los demás programas ceden ese sitio.
    close = not s["experts"] and outside + talk - room < 5 * GIB
    where = "tarjeta" if whole else "RAM y tarjeta" if video and fits else "RAM" if fits else "RAM y disco"
    return [str(a) for a in args], dict(context=context, where=where, fits=fits, eyes_card=eyes_card, most=None if fits or close else int(max(2 * GIB, min(room, SHARE[pace] * pc["ram"] * GIB))))


# --- El programa

# Los programas que dibujan o graban sobre los juegos (RivaTuner, OBS…) se meten en cualquiera que use Vulkan, y alguno lo
# deja colgado al abrir la tarjeta. Aquí no hay nada que grabar: se arranca sin ellos.
BARE = {"VK_LOADER_LAYERS_DISABLE": "~implicit~", "OBS_VKCAPTURE": "0"}
NVIDIA = {**BARE, "VK_LOADER_DRIVERS_SELECT": "*nv*"}  # sin tocar el controlador de la gráfica integrada
NO_CARD = {**BARE, "VK_LOADER_DRIVERS_DISABLE": "*"}
WAYS = dict(nvidia=NVIDIA, todas=BARE, ninguna=NO_CARD)
PATIENCE = 20  # segundos: abrir una tarjeta tarda uno o dos


def hidden():
    return dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}


def opens(program, way):
    """Si llama.cpp llega a abrir las tarjetas de esta forma. Un controlador colgado no se puede esperar."""
    p = subprocess.Popen([str(program), "--list-devices"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=Path(program).parent, env={**os.environ, **WAYS[way]}, **hidden())
    try:
        return p.wait(PATIENCE) == 0
    except subprocess.TimeoutExpired:
        p.kill()  # sin esperarlo: dentro del controlador puede no cerrarse nunca
        return False


def way_in(program, card=None, driver=None):
    """La primera forma de arrancar que funciona aquí. Se recuerda mientras no cambien la tarjeta ni su controlador."""
    path = tuning.place().parent / "arranque.json"
    mark = [BUILD, str(program).replace(os.environ.get("APPDIR") or "\0", ""), card, driver]  # el AppImage se monta cada vez en otra carpeta
    try:
        known = json.loads(path.read_text(encoding="utf-8"))
        if known["equipo"] == mark and known["forma"] in WAYS:
            return known["forma"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    way = next((w for w in WAYS if (w != "nvidia" or card) and (w == "ninguna" or opens(program, w))), "ninguna")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(equipo=mark, forma=way)), encoding="utf-8")
    except OSError:
        pass
    return way


def leash(process):
    """El sistema cierra llama.cpp si KiboEngine se cierra de golpe. En Linux se cierra al salir, también con SIGTERM."""
    if os.name != "nt":
        return None
    import ctypes as ct
    from ctypes import wintypes as w

    class Basic(ct.Structure):
        _fields_ = [("a", ct.c_int64), ("b", ct.c_int64), ("flags", w.DWORD), ("c", ct.c_size_t), ("d", ct.c_size_t), ("e", w.DWORD), ("f", ct.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Extended(ct.Structure):
        _fields_ = [("basic", Basic), ("io", ct.c_uint64 * 6), ("m", ct.c_size_t * 4)]

    k = ct.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [ct.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job, info = k.CreateJobObjectW(None, None), Extended()
    info.basic.flags = 0x2000  # al soltarse el último dueño, se cierran sus procesos
    if job and k.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)):
        k.AssignProcessToJobObject(job, int(process._handle))
    return job


def ceiling(process, most):
    """Tope de RAM ocupada en Windows. Un modelo que no cabe se lee del disco como un archivo más y, sin tope, llena toda la
    memoria. Lo que pasa del tope queda en la memoria que Windows puede dar a otros programas en cualquier momento."""
    if os.name != "nt" or not most:
        return
    import ctypes as ct
    from ctypes import wintypes as w

    k = ct.WinDLL("kernel32", use_last_error=True)
    k.SetProcessWorkingSetSizeEx.argtypes = [w.HANDLE, ct.c_size_t, ct.c_size_t, w.DWORD]
    k.SetProcessWorkingSetSizeEx(int(process._handle), 64 * MIB, int(most), 0x2 | 0x4)  # el máximo es firme; el mínimo, no


REASONS = (
    (r"unknown model architecture: '([^']+)'", "La versión de llama.cpp que usa KiboEngine todavía no conoce la familia «{0}»"),
    (r"failed to allocate|unable to allocate|bad_alloc|ErrorOutOf(Device|Host)Memory|out of memory", "No hay memoria suficiente. Cierra otros programas o baja «Memoria de cada chat» en Este PC"),
    (r"invalid magic|corrupted|not within the file bounds", "El archivo está incompleto o dañado. Descárgalo otra vez"),
    (r"missing tensor|wrong number of tensors|wrong shape", "Al archivo le faltan partes del modelo o es de una versión antigua"),
)


class GeneralChat:
    """Una conversación con llama.cpp. Tiene la misma forma que las de ``dialog.py``."""

    def __init__(self, root, context, tell, pace="normal", gentle=True, eyes=None, near=True):
        import psutil

        program = engine()
        if program is None:
            raise ValueError(MISSING)
        path = gguf_file(root)
        self.facts, self.tell, self.halt, self.used, self.link = study(path), tell, False, 0, None
        self.tail, self.layers = deque(maxlen=200), None
        card = tuning.read_gpu()
        self.way = way_in(program, card and card["name"], card and card["driver"])
        pc = tuning.machine(card or {}, path.parent)
        if self.way == "ninguna":
            pc["vram"] = 0
        args, self.setup = arrange(path, self.facts, pc, pace, context, **(dict(eyes=Path(eyes).stat().st_size, near=near) if eyes else {}))
        if eyes:
            args += ["--mmproj", str(eyes), "--mmproj-offload" if self.setup.get("eyes_card") else "--no-mmproj-offload"]
            if (sheet := path.parent / "chat_template.jinja").is_file() and not self.facts["tools"]:
                self.facts["tools"] = bool(re.search(r"\btools\b", sheet.read_text(encoding="utf-8")))
                args += ["--chat-template-file", str(sheet)]
        self.card = "--device" not in args and self.way != "ninguna"
        self.context, self.pace, self.key = self.setup["context"], pace, secrets.token_hex(16)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        calm = gentle and pace != "ultra"
        self.process = subprocess.Popen(
            [str(program), *args, "--host", "127.0.0.1", "--port", str(self.port)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", cwd=program.parent, env={**os.environ, **WAYS[self.way], "LLAMA_ARG_OFFLINE": "1", "LLAMA_API_KEY": self.key}, **hidden(),
        )  # fmt: skip
        self.job = leash(self.process)
        ceiling(self.process, self.setup.get("most"))
        atexit.register(self.close)
        if calm:
            psutil.Process(self.process.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        threading.Thread(target=self.listen, daemon=True).start()
        try:
            self.wait()
        except BaseException:
            self.close()
            raise

    def listen(self):
        import sys

        for line in self.process.stdout:
            self.tail.append(line)
            if m := re.search(r"offloaded (\d+)/(\d+) layers", line):
                self.layers = int(m[1]), int(m[2])
            print(line, end="", file=sys.stderr, flush=True)

    def wait(self):
        begin = time.monotonic()
        while True:
            if len(self.tail) < 2 and time.monotonic() - begin > 90:
                raise ValueError("llama.cpp no responde al abrirse. Reinicia el PC y vuelve a probar")
            if self.process.poll() is not None:
                time.sleep(0.2)
                raise ValueError(self.why())
            try:
                link = self.connect(5)
                link.request("GET", "/health")
                if link.getresponse().status == 200:
                    return
            except OSError:
                pass
            finally:
                link.close()
            time.sleep(0.25)

    def why(self):
        text = "".join(self.tail)
        for pattern, say in REASONS:
            if m := re.search(pattern, text, re.IGNORECASE):
                return say.format(*m.groups())
        if self.process.poll() in (-4, 132, 0xC000001D):  # instrucción que el procesador no conoce
            return "Esta copia de llama.cpp se compiló para otro procesador. Instala la oficial"
        last = next((x.strip() for x in reversed(self.tail) if re.search(r"error|failed", x, re.IGNORECASE)), "")
        return "llama.cpp se cerró" + (f": {last[:300]}" if last else ". Puede faltar memoria")

    def connect(self, timeout=None):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def ask(self, messages, limit, effort, sampling, tools):
        body = dict(
            messages=[wire(m) for m in messages], max_tokens=limit, stream=True, return_progress=True, timings_per_token=True, cache_prompt=True, temperature=0,
            reasoning_format="auto", chat_template_kwargs=dict(enable_thinking=effort != "low", reasoning_effort=effort),
        )  # fmt: skip
        if sampling:
            body.update(temperature=sampling["temperature"], top_p=sampling["top_p"], top_k=0, min_p=0)
            if sampling["seed"] is not None:
                body["seed"] = sampling["seed"] % 2**32
        if tools:
            body["tools"] = tools
        self.link = link = self.connect()
        link.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        reply = link.getresponse()
        if reply.status != 200:
            raise problem(reply.read())
        return reply

    def answer(self, messages, limit, effort, talk=None, sampling=None, tools=None):
        """Un elemento por token, como los demás modos: ``("text"|"think"|"call", …)`` o ``None``."""
        if tools and not self.facts["tools"]:
            raise ValueError("Este modelo no aprendió a usar herramientas. Prueba con gpt-oss, Gemma 4 o Qwen")
        self.halt, calls, count, ended = False, {}, 0, False
        try:
            for line in self.ask(messages, limit, effort, sampling, tools):
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    ended = True
                    break
                data = json.loads(line)
                if "error" in data:
                    raise problem(json.dumps(data))
                if step := data.get("prompt_progress"):
                    self.tell(reading=100 * step["processed"] // max(1, step["total"]))
                pieces = []
                for choice in data.get("choices") or ():
                    delta = choice.get("delta") or {}
                    for key, kind in (("reasoning_content", "think"), ("content", "text")):
                        if delta.get(key):
                            pieces.append((kind, delta[key]))
                    for part in delta.get("tool_calls") or ():
                        call = calls.setdefault(part.get("index", 0), dict(id="", name="", arguments=""))
                        call["id"] = part.get("id") or call["id"]
                        for k, v in (part.get("function") or {}).items():
                            call[k] = call[k] + v if k == "arguments" else v or call[k]
                times = data.get("timings") or {}
                if times:
                    self.used = times.get("cache_n", 0) + times.get("prompt_n", 0) + times.get("predicted_n", 0)
                new = max(len(pieces), times.get("predicted_n", 0) - count)
                for i in range(new):  # llama.cpp puede juntar varios tokens en un envío
                    count += 1
                    yield pieces[i] if i < len(pieces) else None
                if self.halt:
                    return
            if not ended and not self.halt:
                raise RuntimeError(self.why() if self.process.poll() is not None else "llama.cpp cortó la respuesta")
            for i, call in sorted(calls.items()):
                function = dict(name=call["name"], arguments=call["arguments"] or "{}")
                yield "call", dict(id=call["id"] or f"call_{i}", type="function", function=function)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            if self.halt:
                return
            if self.process.poll() is not None:
                raise RuntimeError(self.why()) from exc
            raise
        finally:
            link, self.link = self.link, None
            if link:
                link.close()  # si la respuesta no había acabado, llama.cpp deja de escribir

    def stop(self):
        self.halt = True
        link = self.link
        if link and link.sock:
            try:
                link.sock.shutdown(socket.SHUT_RDWR)  # también corta una lectura larga
            except OSError:
                pass

    def close(self):
        atexit.unregister(self.close)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(8)
            except subprocess.TimeoutExpired:
                self.process.kill()  # no se espera: un controlador colgado puede retenerlo

    def memory(self):
        import psutil

        try:
            return psutil.Process(self.process.pid).memory_info().rss
        except psutil.Error:
            return 0

    def where(self):
        place = f"{self.layers[0]} de {self.layers[1]} capas en la tarjeta" if self.layers and self.layers[0] else "GPU y CPU" if self.card else "CPU"
        place += ". La tarjeta no responde a llama.cpp" if self.way == "ninguna" and tuning.read_gpu() else ""
        return f"Modo {self.pace}, motor general. {place}" + ("" if self.setup["fits"] else ". No cabe en la RAM: lee del disco")

    def room(self):
        return dict(used=self.used, context=self.context)


def wire(m):
    """Un mensaje en el formato de la API, con los datos de las herramientas como texto."""
    out = {k: m[k] for k in ("role", "content", "tool_call_id", "reasoning_content") if m.get(k) is not None}
    out.setdefault("content", "")
    if m.get("images"):  # las imágenes, antes que la pregunta
        parts = [dict(type="image_url", image_url=dict(url=i)) for i in m["images"]]
        out["content"] = [*parts, dict(type="text", text=out["content"])] if out["content"] else parts
    if m.get("tool_calls"):
        out["tool_calls"] = []
        for c in m["tool_calls"]:
            value = c["function"].get("arguments")
            value = value if isinstance(value, str) else json.dumps(value or {}, ensure_ascii=False)
            out["tool_calls"].append(dict(id=c["id"], type="function", function=dict(name=c["function"]["name"], arguments=value)))
    return out


def problem(raw):
    try:
        error = json.loads(raw)["error"]
        kind, text = error.get("type", ""), error.get("message", "")
    except (ValueError, KeyError, AttributeError, TypeError):
        kind, text = "", str(raw)[:300]
    if kind == "exceed_context_size_error" or "context size" in text.lower():
        return Full("La conversación ya no cabe en la memoria del modelo")
    return RuntimeError(f"llama.cpp no pudo responder: {text}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine general", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", type=Path)
    p.add_argument("--instalar", action="store_true")
    p.add_argument("--pace", choices=("tranquilo", "normal", "ultra"), default="normal")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--prompt")
    p.add_argument("--max-tokens", type=int, default=512)
    a = p.parse_args(argv)
    try:
        if a.instalar:
            return install()
        if not a.model:
            p.error("Falta el modelo")
        path = gguf_file(a.model)
        if path is None:
            raise ValueError("Ahí no hay ningún archivo .gguf")
        s = study(path)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    args, setup = arrange(path, s, tuning.machine(models=path.parent), a.pace, a.context)
    if not a.prompt:
        print(f"{s['name'] or path.stem} ({s['arch']}): {s['total'] / 1e9:.1f} GB, y cada palabra usa {s['word'] / 1e9:.1f} GB")
        print(f"Aquí iría en {setup['where']}, con {setup['context']} tokens de conversación")
        print("llama-server " + " ".join(args))
        print(f"Programa: {engine() or MISSING}")
        return None
    from .api import Engine

    with Engine(a.model, pace=a.pace, context=a.context) as e:
        reply = e.chat(a.prompt, max_tokens=a.max_tokens)
        for text in reply:
            print(text, end="", flush=True)
        print(f"\n{reply.stats}")
    return None


if __name__ == "__main__":
    main()
