"""Proceso que tiene cargado un modelo de texto. Habla con el servidor por líneas JSON.

Entrada: {"messages": [...], "limit": n, "effort": "low"}  o  {"stop": true}
Salida:  {"ready": ...}, {"reading": %}, {"think": "..."}, {"text": "..."}, {"done": {...}} y {"error": "..."}
"""

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path

import psutil

from .. import tuning
from ..hilo import ASK, Hilo, compose, pieces, recent, stamp, transcript

MIB = 2**20


class Pieces:
    """Convierte tokens en trozos de texto sin partir caracteres."""

    def __init__(self, tok):
        self.tok = tok
        self.clear()

    def clear(self):
        self.ids, self.shown = [], ""

    def add(self, token):
        self.ids.append(token)
        text = self.tok.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        new, self.shown = text[len(self.shown) :], text
        return new


class Channels:
    """Separa razonamiento y respuesta en el formato de gpt-oss."""

    def __init__(self, tok):
        names = ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>", "<|call|>")
        self.marks = {tok.token_to_id(n): n for n in names}
        self.tok, self.pieces, self.header, self.channel = tok, Pieces(tok), None, None

    def add(self, token):
        mark = self.marks.get(token)
        if mark == "<|channel|>":
            self.header = []
        elif mark == "<|message|>":
            self.channel, self.header = self.tok.decode(self.header or []).strip(), None
            self.pieces.clear()
        elif mark:
            self.header = self.channel = None
        elif self.header is not None:
            self.header.append(token)
        elif self.channel is not None and (text := self.pieces.add(token)):
            return ("text" if self.channel == "final" else "think"), text
        return None


class Tags:
    """Separa <think>…</think>, que usan otras familias."""

    def __init__(self, tok, prompt=""):
        # Algunas plantillas ya escriben la etiqueta de apertura y el modelo solo escribe la de cierre.
        opened = prompt.rstrip().endswith("<think>")
        self.pieces, self.thinking, self.buffer, self.started = Pieces(tok), opened, "", opened
        self.spoken = False

    def add(self, token):
        self.buffer += self.pieces.add(token)
        if not self.started:
            word = self.buffer.lstrip()
            if "<think>".startswith(word) and word != "<think>":
                return None  # aún puede ser la etiqueta
            self.started = True
            if word.startswith("<think>"):
                self.thinking, self.buffer = True, word[7:]
        if self.thinking:
            before, end, after = self.buffer.partition("</think>")
            if end:
                self.thinking, self.buffer = False, after
                return ("think", before) if before else None
            tail = next((n for n in range(8, 0, -1) if self.buffer.endswith("</think>"[:n])), 0)
            out, self.buffer = self.buffer[: len(self.buffer) - tail], self.buffer[len(self.buffer) - tail :]
            return ("think", out) if out else None
        out, self.buffer = self.buffer, ""
        if not self.spoken:
            out = out.lstrip()
        self.spoken = self.spoken or bool(out)
        return ("text", out) if out else None


class Thoughts:
    """Separa razonamiento y respuesta en el formato de Gemma 4: <|channel>thought … <channel|>."""

    def __init__(self, tok):
        self.open, self.shut = tok.token_to_id("<|channel>"), tok.token_to_id("<channel|>")
        self.pieces, self.thinking, self.spoken, self.head = Pieces(tok), False, False, ""

    def add(self, token):
        if token in (self.open, self.shut):
            self.thinking, self.head = token == self.open, ""
            self.pieces.clear()
            return None
        out = self.pieces.add(token)
        if self.thinking and self.head is not None:  # la primera línea solo es el nombre del canal
            self.head += out
            if "\n" not in self.head:
                return None
            out, self.head = self.head.split("\n", 1)[1], None
        if not self.thinking and not self.spoken:
            out = out.lstrip()
            self.spoken = bool(out)
        return ("think" if self.thinking else "text", out) if out else None


def plain(messages):
    return [(m["role"], m["content"].strip()) for m in messages]


class SwarmChat:
    """Modelos de expertos: la conversación sigue en memoria y cada mensaje solo procesa lo nuevo."""

    def __init__(self, root, context, tell, pace="normal", memo=None, hilo=None):
        from ..swarm import open_model, settings
        from ..swarm_chat import Conversation
        from ..tokens import stop_ids

        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        wished = tuning.manual().get("contexto")
        context = min(wished or context, (cfg.get("text_config") or cfg).get("max_position_embeddings") or context)
        if cfg.get("model_type") == "qwen3_5":  # la conversación ocupa memoria de la tarjeta, y cada capa que no cabe frena
            context = min(context, 8192)
        self.pace, self.model = pace, open_model(root, context=context, look=1, memo=memo, **settings(root, pace))
        # La conversación puede crecer hasta un sexto de la RAM del equipo.
        room = psutil.virtual_memory().total / 6
        while not wished and self.model.context > 2048 and self.model.memory_bytes(self.model.context) > room:
            self.model.context //= 2
        self.model.progress = lambda done, total: tell(reading=100 * done // total)
        self.tell, self.halted = tell, False
        self.hilo = Hilo(hilo) if hilo else None
        self.notes, self.covered = "", 0  # lo que resume el principio de la conversación que hay en memoria
        self.last = None  # (mensajes, conversación, esfuerzo) de la última respuesta, para ordenarla después
        self.root, self.tok = root, load_tokenizer(root)
        self.harmony = self.model.family.harmony
        self.seen, self.request, self.effort = None, [], "low"
        self.talk = Conversation(self.model, self.tok, self.opening, stop_ids(root), None if self.harmony else self.following)
        self.using = threading.Lock()
        threading.Thread(target=self.idle, daemon=True).start()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def opening(self, _):
        from ..swarm import chat

        return self.encode(chat(self.root, self.request[-1]["content"], self.effort, self.request[:-1]))

    def following(self, text):
        from ..swarm import next_turn

        return self.encode(next_turn(self.root, text, self.effort))

    def idle(self):
        while True:
            time.sleep(1)
            with self.using:
                self.model.relieve()

    # --- El hilo de las conversaciones largas

    def size(self, text):
        return len(self.encode(text))

    def split(self, messages):
        """(instrucciones del sistema del principio, el resto)."""
        n = next((i for i, m in enumerate(messages) if m["role"] != "system"), len(messages))
        return messages[:n], messages[n:]

    def weigh(self, view):
        return sum(self.size(m["content"]) + 8 for m in view) + 64

    def arrange(self, messages, limit, talk):
        """Lo que leerá el modelo: todo si cabe; si no, notas de lo antiguo y los últimos mensajes enteros."""
        if self.hilo is None:
            return messages, "", 0
        rules, rest = self.split(messages)
        covered = self.hilo.covered(talk, rest)
        room = self.model.context - min(limit, 1024, self.model.context // 4)
        while True:
            view, notes = compose(self.hilo, talk, rest, covered)
            if self.weigh([*rules, *view]) <= room or covered >= len(rest) - 1:
                return [*rules, *view], notes, covered
            self.tell(ordering=True)
            end = max(covered + 1, min(recent(rest, self.size, self.keep()), len(rest) - 1))
            while end < len(rest) - 1 and rest[end]["role"] != "user":
                end += 1
            try:
                self.order(rest, end, talk, covered, lambda: self.halted)
            finally:
                self.tell(ordering=False)
            covered = end

    def keep(self):
        """Tokens de los últimos mensajes que se conservan enteros al ordenar."""
        return min(4096, self.model.context // 5)

    def write(self, text, most, stop):
        """Lo que responde el modelo a ``text``, sin su razonamiento."""
        out, view = [], Channels(self.tok) if self.harmony else Thoughts(self.tok) if self.model.family.kind == 2 else Tags(self.tok)
        for token in self.talk.ask(text, most):
            piece = view.add(token)
            if piece and piece[0] == "text":
                out.append(piece[1])
            if stop():
                raise Interrupted()
        return "".join(out)

    def order(self, rest, end, talk, covered, stop, live=False):
        """Resume ``rest[:end]`` en el grafo. ``live``: la conversación entera sigue en la memoria del modelo."""
        effort, self.effort = self.effort, "low"
        try:
            if live:
                self.hilo.learn(talk, rest, end, self.write(ASK, 900, stop))
                return
            # Por tandas que quepan. Cada una lee las notas que dejó la anterior.
            context, notes = self.model.context, self.hilo.notes(talk, self.model.context)  # letras: un cuarto de la memoria
            most = max(64, int(0.8 * (context - self.size(ASK) - min(900, context // 4) - 2 * self.size(notes))))
            ids, text = [], transcript(rest[covered:end])
            for piece in pieces(text):
                size = self.size(piece)
                if not ids or ids[-1][0] + size > most:
                    ids.append([0, []])
                ids[-1][0] += size
                ids[-1][1].append(piece)
            said = []
            for _, parts in ids:
                before = "\n".join(filter(None, (notes, *said)))[-context:]
                asked = (f"Notas de antes:\n{before}\n\n" if before else "") + "Conversación:\n" + "\n".join(parts) + "\n\n" + ASK
                self.talk.clear()
                self.request = [dict(role="user", content=asked)]
                said.append(self.write(asked, 900, stop))
            self.hilo.learn(talk, rest, end, "\n".join(said))
        finally:
            self.effort = effort
            self.talk.clear()
            self.seen = None

    def tidy(self, stop):
        """Tras responder: si la conversación ocupa mucho, la ordena mientras el usuario lee. ``stop``: llegó otro mensaje."""
        if self.hilo is None or self.last is None or self.seen is None or self.model.pos < 0.75 * self.model.context:
            return
        messages, talk = self.last
        rules, rest = self.split(messages)
        end = recent(rest, self.size, self.keep())
        with self.using:
            covered = self.hilo.covered(talk, rest)
            progress = self.model.progress
            try:
                if end > covered:
                    room = self.model.context - self.model.pos - self.size(ASK) - 64
                    self.order(rest, end, talk, covered, stop, live=room > 900)
                self.warm(rules, rest, talk, stop)
            except Interrupted:
                self.talk.clear()
                self.seen = None
            finally:
                self.model.progress = progress

    def warm(self, rules, rest, talk, stop):
        """Lee ya las notas y los últimos mensajes: el próximo mensaje los recupera del disco."""
        from ..swarm import chat

        if getattr(self.model, "memo", None) is None:
            return

        def progress(*_):
            if stop():
                raise Interrupted()

        mark = "KIBO-SIGUIENTE"
        view, _ = compose(self.hilo, talk, [*rest, dict(role="user", content="")], self.hilo.covered(talk, rest))
        text = chat(self.root, mark, self.effort, [*rules, *view[:-1]]).split(mark)[0]
        self.model.progress = progress
        self.talk.clear()
        self.model.prefill(self.encode(text), self.model.best)
        self.talk.clear()
        self.seen = None

    def answer(self, messages, limit, effort, talk=None):
        with self.using:
            self.halted, whole = False, messages
            talk = talk or "api " + stamp(self.split(messages)[1][:1])
            messages, notes, covered = self.arrange(messages, limit, talk)
            follows = self.seen is not None and plain(whole[:-1]) == self.seen and effort == self.effort and notes == self.notes
            if follows and self.hilo and self.model.pos + self.size(messages[-1]["content"]) + min(limit, 1024) > self.model.context:
                follows = False  # se vuelve a leer sin los razonamientos, que ya no hacen falta
            self.notes, self.covered = notes, covered
            self.request, self.effort = messages, effort
            if not follows:
                self.talk.clear()
            self.seen = None
            said, thought, gemma = [], False, self.model.family.kind == 2
            opened = self.model.family.kind == 4 and effort != "low"  # la plantilla ya abre el razonamiento
            view = Channels(self.tok) if self.harmony else Thoughts(self.tok) if gemma else Tags(self.tok, "<think>" if opened else "")
            for token in self.talk.ask(messages[-1]["content"], limit):
                piece = view.add(token)
                if piece and piece[0] == "text":
                    said.append(piece[1])
                thought = thought or bool(piece and piece[0] == "think")
                yield piece
            # Google pide no dejar en la conversación lo que Gemma pensó: el siguiente mensaje la lee de nuevo sin ello.
            if not (gemma and thought):
                self.last = [*whole, dict(role="assistant", content="".join(said))], talk
                self.seen = plain(self.last[0])

    def stop(self):
        self.halted = self.talk.stop = True

    def where(self):
        name = f"Modo {self.pace}. "
        if self.model.gpu:
            return f"{name}GPU y CPU, {len(self.model.gpu.slots)} expertos en la GPU"
        return name + ("GPU y CPU" if getattr(self.model, "card", None) else "CPU")

    def room(self):
        return dict(used=self.model.pos, context=self.model.context, covered=self.covered)


class Interrupted(Exception):
    """Llegó otro mensaje: lo que se estaba ordenando puede esperar."""


class UniversalChat:
    """Modelos sin ficha: cada mensaje vuelve a leer la conversación, que cuesta como una palabra más."""

    def __init__(self, root, context, tell):
        from ..tokens import stop_ids
        from ..universal import Universal

        self.model, self.root, self.tok = Universal(root), root, load_tokenizer(root)
        self.stops, self.halt, self.used = stop_ids(root), False, 0
        self.context = min(context, getattr(self.model.model.config, "max_position_embeddings", None) or context)

    def answer(self, messages, limit, effort):
        from ..swarm import chat

        try:
            text = chat(self.root, messages[-1]["content"], effort, messages[:-1])
            ids = self.tok.encode(text, add_special_tokens=False).ids
        except FileNotFoundError:  # modelo base, sin plantilla de conversación
            text = ""
            ids = self.tok.encode(messages[-1]["content"]).ids
        if len(ids) >= self.context:
            raise ValueError("La conversación ya no cabe en la memoria del modelo")
        self.halt, view = False, Tags(self.tok, text)
        for token in self.model.generate(ids, min(limit, self.context - len(ids)), self.stops):
            self.used = len(ids)
            yield view.add(token)
            if self.halt:
                return

    def stop(self):
        self.halt = True

    def where(self):
        s = self.model.summary()
        return f"{s['gpu']['blocks']} bloques en GPU, {s['ram']['blocks']} en RAM y {s['disco']['blocks']} en SSD"

    def room(self):
        return dict(used=self.used, context=self.context)


def load_tokenizer(root):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(root / "tokenizer.json"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--mode", choices=("enjambre", "universal"), required=True)
    p.add_argument("--pace", default="normal")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--hilo", type=Path, help="Archivo con lo resumido de las conversaciones largas")
    p.add_argument("--memo", type=Path, help="Carpeta de las lecturas guardadas")
    a = p.parse_args(argv)
    # Solo JSON por la salida: lo que escriban las bibliotecas va al registro.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    source = os.fdopen(os.dup(0), "r", encoding="utf-8")
    # En Windows, consultar la entrada mientras otro hilo la lee bloquea el proceso entero.
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    lock = threading.Lock()

    def tell(**data):
        with lock:
            out.write(json.dumps(data, ensure_ascii=False) + "\n")
            out.flush()

    try:
        if a.mode == "enjambre":
            chat = SwarmChat(a.model, a.context, tell, a.pace, a.memo, a.hilo)
        else:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
            chat = UniversalChat(a.model, a.context, tell)
    except Exception as exc:  # noqa: BLE001 - se explica en la ventana
        tell(error=f"No se pudo cargar: {exc}")
        raise SystemExit(1) from exc
    wanted = queue.Queue()

    def listen():
        for line in source:
            order = json.loads(line)
            if order.get("stop"):
                chat.stop()
            else:
                wanted.put(order)
        os._exit(0)  # el servidor se cerró

    threading.Thread(target=listen, daemon=True).start()
    tell(ready=True, where=chat.where())
    while True:
        if wanted.empty() and hasattr(chat, "tidy"):
            try:
                chat.tidy(lambda: not wanted.empty())
            except Exception:  # noqa: BLE001 - ordenar es una ayuda: si falla, la conversación sigue
                import traceback

                traceback.print_exc()
                chat.talk.clear()
                chat.seen = None
        order = wanted.get()
        try:
            start, marks = time.perf_counter(), []
            for piece in chat.answer(order["messages"], order["limit"], order.get("effort", "low"), *((order.get("talk"),) if a.mode == "enjambre" else ())):
                marks.append(time.perf_counter())
                if piece:
                    tell(**{piece[0]: piece[1]})
            span = marks[-1] - marks[0] if marks else 0
            tell(
                done=dict(
                    tokens=len(marks),
                    first_s=round(marks[0] - start, 1) if marks else None,
                    speed=round((len(marks) - 1) / span, 2) if span else None,
                    ram_mib=psutil.Process().memory_info().rss // MIB,
                    **chat.room(),
                )
            )
        except Exception as exc:  # noqa: BLE001 - un mensaje fallido no cierra el modelo
            import traceback

            traceback.print_exc()
            if isinstance(chat, SwarmChat):
                chat.talk.clear()
                chat.seen = None
            tell(error="Detenido" if isinstance(exc, Interrupted) else str(exc) or type(exc).__name__)


if __name__ == "__main__":
    main()
