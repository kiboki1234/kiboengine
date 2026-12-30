"""Conversación con un modelo grande de expertos en la terminal.

    python -m kiboengine.swarm_chat models/gpt-oss-120b

El modelo recuerda todo lo anterior sin volver a leerlo: cada mensaje solo procesa lo nuevo.
Órdenes: /nuevo, /archivo RUTA, /estado, /ayuda y /salir. Ctrl+C detiene una respuesta.
"""

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

from .swarm import MIB, PACES, chat, next_turn, open_model, other_running, settings
from .tools import Full

HELP = """  /archivo RUTA   añade un archivo de texto a tu próximo mensaje
  /nuevo          empieza otra conversación
  /estado         memoria y velocidad
  /salir          termina
  Ctrl+C          detiene la respuesta en curso"""


class Conversation:
    """Turnos encadenados sobre la memoria del modelo. ``opening`` da los tokens del primer turno.

    ``following`` da los de los demás. Sin él se usa el formato de gpt-oss.
    """

    def __init__(self, model, tokenizer, opening, stops, following=None):
        self.following = following
        self.model, self.tok, self.opening, self.stops = model, tokenizer, opening, set(stops)
        self.stop = False
        self.clear()

    def clear(self):
        self.model.reset()
        self.tokens = []  # todo lo que el modelo ha visto o dicho
        self.pending = None  # último token dicho que aún no ha pasado por el modelo

    def restart(self, ids):
        """Empieza otra conversación, ``ids``. Conserva lo que empiece igual que la anterior y devuelve lo que falta por leer."""
        from .gemma import spans
        from .memo import STEP

        most = min(len(ids) - 2, self.model.pos if hasattr(self.model, "rewind") else 0)
        same = next((i for i, (a, b) in enumerate(zip(ids[: max(0, most)], self.tokens, strict=False)) if a != b), min(max(0, most), len(self.tokens)))
        same = next((a for a, b in spans(ids) if a < same < b), same) // 64 * 64  # una imagen no se parte, y con múltiplos de 64 salen los mismos bits
        # Un texto largo se lee desde el principio: así se guarda en el disco, o se recupera de él.
        if same and len(ids) - same <= STEP and self.model.rewind(same):
            self.tokens, self.pending = list(ids[:same]), None
            return ids[same:]
        self.clear()
        return ids

    def special(self, name):
        return self.tok.token_to_id(name)

    def turn(self, text):
        """Tokens nuevos para este mensaje."""
        plain = self.tok.encode(text, add_special_tokens=False).ids
        if not self.tokens:
            return self.opening(text)
        carry = [self.pending] if self.pending is not None and self.pending not in self.stops else []
        if self.following:
            return [*carry, *self.following(text)]
        word = lambda name: self.tok.encode(name, add_special_tokens=False).ids  # noqa: E731
        start, end, message = (self.special(n) for n in ("<|start|>", "<|end|>", "<|message|>"))
        return [*carry, end, start, *word("user"), message, *plain, end, start, *word("assistant")]

    def ask(self, text, limit, on_ready=lambda: None, pick=None, ids=None):
        """Genera la respuesta token a token. ``stop`` la detiene tras el token en curso. ``pick`` elige cada palabra.

        ``ids`` son los tokens que leer, ya preparados, en lugar de ``text``.
        """
        self.stop = False
        step = self.model.best if pick is None else lambda tokens: pick(self.model.forward(tokens))
        ids = self.turn(text) if ids is None else ids
        room = self.model.context - self.model.pos - len(ids)
        if room < 1:
            raise Full("No cabe en la memoria de la conversación")
        if self.pending is not None:
            self.tokens.pop()  # se vuelve a contar dentro de ids, o era la marca de fin
        self.pending = None
        token = self.model.prefill(ids, step) if hasattr(self.model, "prefill") else step(ids)
        self.tokens += ids
        on_ready()
        for _ in range(min(limit, room)):
            self.tokens.append(token)
            self.pending = token
            yield token
            if token in self.stops or self.stop:
                return
            following = step([token])
            self.pending, token = None, following


class Screen:
    """Muestra solo la respuesta final. El razonamiento previo se indica sin escribirlo."""

    def __init__(self, tok, show=False):
        self.tok, self.show = tok, show
        self.marks = {tok.token_to_id(n): n for n in ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>")}
        self.header, self.body, self.channel, self.shown = None, [], "", ""
        self.thinking = False

    def add(self, token):
        mark = self.marks.get(token)
        if mark == "<|channel|>":
            self.header = []
        elif mark == "<|message|>":
            self.channel = self.tok.decode(self.header or []).strip()
            self.header, self.body, self.shown = None, [], ""
            self.thinking = self.channel != "final"
            if self.thinking and not self.show:
                write("(pensando…) ")
        elif mark:
            self.header = None
            self.channel = ""
        elif self.header is not None:
            self.header.append(token)
        elif self.channel == "final" or self.show:
            self.body.append(token)
            text = self.tok.decode(self.body)
            if not text.endswith("\ufffd"):
                write(text[len(self.shown) :])
                self.shown = text


class Plain:
    """Escribe todo lo que dice el modelo, para familias sin canales."""

    def __init__(self, tok, show=False):
        self.tok, self.body, self.shown = tok, [], ""

    def add(self, token):
        self.body.append(token)
        text = self.tok.decode(self.body)
        if not text.endswith("\ufffd"):
            write(text[len(self.shown) :])
            self.shown = text


def write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def read_file(name):
    path = Path(name.strip().strip('"')).expanduser()
    if not path.is_file():
        raise ValueError(f"No encuentro {path}")
    if path.stat().st_size > 20 * MIB:
        raise ValueError("El archivo pasa de 20 MB")
    data = path.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError("Solo se admiten archivos de texto (txt, md, csv, código…)")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", "replace")
    return path.name, text


def main(argv=None):
    import psutil
    from tokenizers import Tokenizer

    from .papers import papers
    from .tokens import stop_ids

    p = argparse.ArgumentParser(prog="kiboengine.swarm_chat", description=__doc__.split("\n")[0])
    p.add_argument("model", type=Path)
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low")
    p.add_argument("--limit", type=int, default=2048, help="Tokens como máximo por respuesta")
    p.add_argument("--context", type=int, default=32768, help="Tokens que puede recordar")
    p.add_argument("--threads", type=int)
    p.add_argument("--gpu-mib", type=int)
    p.add_argument("--pace", choices=list(PACES), default="normal", help="Cuánto del equipo usar: tranquilo, normal o ultra")
    p.add_argument("--full-speed", action="store_true", help="Lo mismo que --pace ultra")
    p.add_argument("--show-thinking", action="store_true")
    a = p.parse_args(argv)
    if other := other_running():
        raise SystemExit(f"KiboEngine ya está abierto en {other}. Ciérralo antes: dos modelos no caben en la RAM.")
    options = settings(a.model, "ultra" if a.full_speed else a.pace, a.gpu_mib)
    options.update(context=a.context, threads=a.threads or options["threads"])
    threads = options["threads"]
    tok = Tokenizer.from_file(str(papers(a.model) / "tokenizer.json"))
    write(f"Cargando {a.model.name}…\n")
    with open_model(a.model, look=1, **options) as model:
        where = f"GPU con {len(model.gpu.slots)} expertos y CPU" if model.gpu else "GPU y CPU" if getattr(model, "card", None) else "CPU"
        write(f"Listo: {where}, {threads} hilos. Escribe tu mensaje, o /ayuda.\n")

        def opening(text):
            return tok.encode(chat(a.model, text, a.effort), add_special_tokens=False).ids

        def following(text):
            return tok.encode(next_turn(a.model, text, a.effort), add_special_tokens=False).ids

        harmony = model.family.harmony
        talk = Conversation(model, tok, opening, stop_ids(a.model), None if harmony else following)
        attached, speed = [], None

        def progress(done, total):
            write(f"\r(leyendo {100 * done // total} %) ")

        model.progress = progress

        def interrupt(*_):
            if talk.stop or not busy[0]:
                raise KeyboardInterrupt
            talk.stop = True

        busy, using = [False], threading.Lock()

        def idle():
            """Mientras el chat espera, devuelve RAM si otro programa la necesita."""
            while True:
                time.sleep(1)
                with using:
                    model.relieve()

        threading.Thread(target=idle, daemon=True).start()
        signal.signal(signal.SIGINT, interrupt)
        while True:
            try:
                text = input("\nTú: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            order, _, rest = text.partition(" ")
            if order == "/salir":
                break
            if order == "/ayuda":
                write(HELP + "\n")
                continue
            if order == "/nuevo":
                with using:
                    talk.clear()
                attached.clear()
                write("Conversación nueva.\n")
                continue
            if order == "/estado":
                write(f"Memoria: {model.pos} de {model.context} tokens. RAM del programa: {psutil.Process().memory_info().rss // MIB} MiB. ")
                write(f"RAM libre: {psutil.virtual_memory().available // MIB} MiB. Última velocidad: {speed or '-'} tokens/s\n")
                continue
            if order == "/archivo":
                try:
                    name, body = read_file(rest)
                except (ValueError, OSError) as exc:
                    write(f"{exc}\n")
                    continue
                count = len(tok.encode(body, add_special_tokens=False).ids)
                left = model.context - model.pos
                if count + 500 > left:
                    write(f"{name} tiene {count} tokens y solo quedan {left}. No se añadió.\n")
                    continue
                attached.append(f"Archivo {name}:\n{body}")
                write(f"{name}: {count} tokens. Ahora escribe tu pregunta sobre él.\n")
                continue
            if order.startswith("/"):
                write("Orden desconocida. Usa /ayuda.\n")
                continue
            message = "\n\n".join([*attached, text])
            screen, marks = (Screen if harmony else Plain)(tok, a.show_thinking), []
            using.acquire()
            busy[0] = True
            try:
                begin = time.perf_counter()
                for token in talk.ask(message, a.limit, lambda: write("\r" + " " * 24 + "\rKibo: ")):
                    marks.append(time.perf_counter())
                    screen.add(token)
                attached.clear()
                if len(marks) > 1:
                    speed = round((len(marks) - 1) / (marks[-1] - marks[0]), 2)
                note = "detenida, " if talk.stop else ""
                write(f"\n[{note}{len(marks)} tokens, leer {marks[0] - begin:.0f} s, {speed or '-'} tokens/s]\n")
                if model.pos > 0.9 * model.context:
                    write("Queda poca memoria en esta conversación. Usa /nuevo cuando quieras.\n")
            except ValueError as exc:
                write(f"\n{exc}. Usa /nuevo para empezar otra.\n")
            except KeyboardInterrupt:
                write("\nInterrumpido. La conversación se reinicia.\n")
                talk.clear()
            finally:
                busy[0] = False
                using.release()
        using.acquire()  # el hilo de espera ya no toca el modelo
    write("\nHasta luego.\n")


if __name__ == "__main__":
    main()
