"""Una conversación con un modelo de texto: plantilla, razonamiento aparte y memoria entre mensajes.

La usan por igual la aplicación (``app/worker.py``) y las que integran el motor (``api.py``).
"""

import json
import re
import threading
import uuid

import psutil

from . import mirar, tuning
from .families import read_config
from .hilo import ASK, Hilo, compose, pieces, recent, stamp, transcript
from .papers import papers
from .sampling import sampler
from .tools import Full, TagCalls, from_gemma, from_json, harmless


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


# ----- Conversaciones con herramientas ----------------------------------------------------------------


class ChannelCalls:
    """Las peticiones de gpt-oss: un mensaje dirigido a ``functions.nombre`` con los datos en JSON."""

    def __init__(self, tok):
        names = ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>", "<|call|>")
        self.marks = {tok.token_to_id(n): n for n in names}
        self.tok, self.pieces = tok, Pieces(tok)
        self.head, self.channel, self.to, self.args = [], None, None, []

    def add(self, token):
        mark = self.marks.get(token)
        if mark == "<|channel|>":
            self.head.append(token)
        elif mark == "<|message|>":
            head = self.tok.decode(self.head, skip_special_tokens=False).replace("<|constrain|>", " ")
            to = re.search(r"to=([^\s<]+)", head)
            self.to, self.args = to and to[1].removeprefix("functions."), []
            self.channel = (re.search(r"<\|channel\|>\s*(\w+)", head) or ["", ""])[1]
            self.pieces.clear()
        elif mark:
            to, self.to, self.head, self.channel = self.to, None, [], None
            if to:
                return [("call", from_json(to, self.tok.decode(self.args)))]
        elif self.channel is None:
            self.head.append(token)
        elif self.to:
            self.args.append(token)
        elif text := self.pieces.add(token):
            return [("text" if self.channel == "final" else "think", text)]
        return []

    def rest(self):
        return []


class ThoughtCalls:
    """Las de Gemma 4: <|tool_call>call:nombre{…}<tool_call|>."""

    def __init__(self, tok, prompt):
        self.tok, self.view, self.args = tok, Thoughts(tok), None
        self.open, self.shut = tok.token_to_id("<|tool_call>"), tok.token_to_id("<tool_call|>")
        if prompt.endswith("<|channel>thought\n"):  # la plantilla ya abrió el razonamiento
            self.view.thinking, self.view.head = True, None

    def add(self, token):
        if token == self.open:
            self.args = []
        elif token == self.shut and self.args is not None:
            text, self.args = self.tok.decode(self.args, skip_special_tokens=False), None
            self.view.pieces.clear()
            return [("call", from_gemma(text))]
        elif self.args is not None:
            self.args.append(token)
        elif piece := self.view.add(token):
            return [piece]
        return []

    def rest(self):
        return []


class TextCalls:
    """Las de Qwen y otros: <tool_call>…</tool_call>."""

    def __init__(self, tok, prompt):
        self.view, self.calls = Tags(tok, prompt), TagCalls()

    def add(self, token):
        piece = self.view.add(token)
        if not piece or piece[0] != "text":
            return [piece] if piece else []
        return list(self.calls.add(piece[1]))

    def rest(self):
        return list(self.calls.rest())


def with_tools(root, messages, tools):
    if tools and not accepts_tools(root):
        raise ValueError(f"{root.name} no aprendió a usar herramientas. Prueba con gpt-oss, Gemma 4 o Qwen")
    return bool(tools) or any(m["role"] == "tool" or m.get("tool_calls") for m in messages)


def accepts_tools(root):
    from .swarm import template

    try:
        return bool(re.search(r"\btools\b", template(root)[0]))
    except FileNotFoundError:
        return False


def arguments(call):
    """Los datos de una petición de la API, como diccionario. Vacío si no se entienden."""
    value = call["function"].get("arguments")
    return value if isinstance(value, dict) else from_json("", value or "").arguments or {}


def shape(messages):
    """La conversación en un formato que se puede comparar: escribir el JSON de otra forma no la cambia."""

    def one(c):
        value = arguments(c)
        return c["function"]["name"], json.dumps(value, sort_keys=True) if value else str(c["function"].get("arguments") or "{}")

    return [(m["role"], (m.get("content") or "").strip(), tuple(map(one, m.get("tool_calls") or ())), m.get("tool_call_id"), tuple(m.get("images") or ())) for m in messages]


def native(messages, harmony, marks):
    """Los mensajes como los esperan las plantillas de los modelos."""
    out, names = [], {}
    for m in messages:
        text = m.get("content") or ""
        if m["role"] == "tool":
            out.append(dict(role="tool", tool_call_id=m["tool_call_id"], name=names.get(m["tool_call_id"], ""), content=harmless(text, marks)))
            continue
        new = dict(role=m["role"], content=text)
        thought = m.get("reasoning_content") if m["role"] == "assistant" else None
        if thought:
            new["thinking" if harmony else "reasoning_content"] = thought
        if calls := m.get("tool_calls"):
            names.update({c["id"]: c["function"]["name"] for c in calls})
            new["tool_calls"] = [dict(id=c["id"], type="function", function=dict(name=c["function"]["name"], arguments=arguments(c))) for c in calls]
            if harmony and thought:
                new["content"] = ""  # su plantilla no admite las dos cosas
        out.append(new)
    if not harmony:
        return out
    # gpt-oss pide las herramientas de una en una: cada petición va con su resultado detrás.
    apart = []
    for m in out:
        calls = m.get("tool_calls") or ()
        if len(calls) < 2:
            if m["role"] != "tool" or not any(m is x for x in apart):
                apart.append(m)
            continue
        for i, c in enumerate(calls):
            apart.append(dict(m if i == 0 else dict(role="assistant", content=""), tool_calls=[c]))
            apart += [x for x in out if x["role"] == "tool" and x["tool_call_id"] == c["id"]]
    return apart


def results(root, messages, effort, tools, harmony, marks):
    """Lo que la plantilla escribe entre la última petición de herramientas y lo siguiente que dirá el modelo."""
    from .swarm import render

    mark, last = f"KIBO-{uuid.uuid4().hex}", len(messages)
    while messages[last - 1]["role"] == "tool":
        last -= 1
    blank = [m if i < last else dict(m, content=mark) for i, m in enumerate(messages)]
    a, b = (render(root, native(x, harmony, marks), effort, tools) for x in (blank, messages))
    at, close = a.index(mark), "<|call|>" if harmony else "<tool_call|>" if "<tool_call|>" in a else "</tool_call>"
    if a[:at] != b[:at]:
        raise ValueError("La plantilla del modelo no permite encadenar resultados")
    return b[a.rindex(close, 0, at) + (0 if harmony else len(close)) :]


def inner_marks(tok):
    """Marcas internas del modelo que un resultado no debe poder escribir."""
    known = [t for t in tok.get_added_tokens_decoder().values() if len(t.content) > 2]
    return [t.content for t in known if t.special or "tool" in t.content or "think" in t.content]


class SwarmChat:
    """Modelos de expertos: la conversación sigue en memoria y cada mensaje solo procesa lo nuevo."""

    sight = None  # lo que mira las imágenes, si el motor puede leerlas

    def __init__(self, root, context, tell, pace="normal", memo=None, hilo=None, gentle=True):
        from .swarm import open_model, settings
        from .swarm_chat import Conversation
        from .tokens import stop_ids

        cfg = read_config(root)
        wished = tuning.manual().get("contexto")
        context = min(wished or context, (cfg.get("text_config") or cfg).get("max_position_embeddings") or context)
        if cfg.get("model_type") == "qwen3_5":  # la conversación ocupa memoria de la tarjeta, y cada capa que no cabe frena
            context = min(context, 8192)
        self.pace, self.model = pace, open_model(root, context=context, look=1, memo=memo, **settings(root, pace, gentle=gentle))
        # La conversación puede crecer hasta un sexto de la RAM del equipo.
        room = psutil.virtual_memory().total / 6
        while not wished and self.model.context > 2048 and self.model.memory_bytes(self.model.context) > room:
            self.model.context //= 2
        self.model.progress = lambda done, total: tell(reading=100 * done // total)
        self.tell, self.halted = tell, False
        self.hilo = Hilo(hilo) if hilo else None
        self.notes, self.covered = "", 0  # lo que resume el principio de la conversación que hay en memoria
        self.trail = None  # lo mismo que ``seen`` en una conversación con herramientas
        self.last = None  # (mensajes, conversación, esfuerzo) de la última respuesta, para ordenarla después
        self.root, self.tok = root, load_tokenizer(root)
        self.harmony, self.marks = self.model.family.harmony, inner_marks(self.tok)
        self.seen, self.request, self.effort = None, [], "low"
        self.talk = Conversation(self.model, self.tok, self.opening, stop_ids(root), None if self.harmony else self.following)
        found = mirar.own(root) if hasattr(self.model, "show") else None
        self.sight = mirar.Sight(self.model, self.tok, found, tell) if found else None
        self.using, self.closed = threading.Lock(), threading.Event()
        threading.Thread(target=self.idle, daemon=True).start()

    def encode(self, text):
        if self.sight and self.sight.mark in text:
            return self.sight.encode(text, lambda part: self.tok.encode(part, add_special_tokens=False).ids if part else [])
        return self.tok.encode(text, add_special_tokens=False).ids

    def opening(self, _):
        from .swarm import chat

        return self.encode(chat(self.root, self.request[-1]["content"], self.effort, self.request[:-1]))

    def following(self, text):
        from .swarm import next_turn

        return self.encode(next_turn(self.root, text, self.effort))

    def idle(self):
        while not self.closed.wait(1):
            with self.using:
                if not self.closed.is_set():
                    self.model.relieve()
                    if self.sight:
                        self.sight.idle()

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
        from .swarm import chat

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

    def act(self, messages, limit, effort, sampling, tools):
        """Una respuesta que puede pedir herramientas. Si llegan sus resultados, solo se leen ellos."""
        from .swarm import render

        with self.using:
            self.halted, self.seen, self.last, trail, self.trail = False, None, None, self.trail, None
            self.notes, self.covered = "", 0
            count = next((i for i, m in enumerate(reversed(messages)) if m["role"] != "tool"), 0)
            same = trail and trail["tools"] == tools and trail["effort"] == effort and self.talk.tokens
            before, ids, text, whole = shape(messages[: -(count or 1)]), None, "", messages
            if self.sight:
                messages = self.sight.place(messages)
            if same and before == trail["said"]:
                if count and trail["calls"] == count:
                    text = results(self.root, messages, effort, tools, self.harmony, self.marks)
                elif not count and not trail["calls"] and not trail["thought"] and not self.harmony:
                    text = self.next_text(messages[-1]["content"], effort)
                ids = self.encode(text) if text else None
                if ids and self.model.pos + len(ids) + min(limit, 1024) > self.model.context:
                    ids = None  # se lee de nuevo, sin los razonamientos que ya no hacen falta
            if ids is None:
                if self.sight:
                    self.sight.forget()
                text = render(self.root, native(messages, self.harmony, self.marks), effort, tools)
                ids = self.talk.restart(self.encode(text))
            gemma = self.model.family.kind == 2
            view = ChannelCalls(self.tok) if self.harmony else ThoughtCalls(self.tok, text) if gemma else TextCalls(self.tok, text)
            said, calls, thought = [], [], bool(same and count and trail["thought"])
            for token in self.talk.ask("", limit, pick=sampler(sampling), ids=ids):
                parts = view.add(token)
                if token in self.talk.stops:
                    parts = [*parts, *view.rest()]
                for kind, what in parts:
                    said += [what] if kind == "text" else []
                    calls += [what] if kind == "call" else []
                    thought = thought or kind == "think"
                parts = [(kind, what.message() if kind == "call" else what) for kind, what in parts]
                yield parts[0] if parts else None
                yield from parts[1:]
            if self.talk.pending in self.talk.stops:
                reply = dict(role="assistant", content="".join(said), tool_calls=[c.message() for c in calls])
                self.trail = dict(said=shape([*whole, reply]), calls=len(calls), thought=gemma and thought, tools=tools, effort=effort)

    def batch(self, requests, limit, effort, sampling=None, at_once=None):
        """Responde a varias listas de mensajes, ``at_once`` en cada tanda, o las que convengan. Da (cuál, sus trozos, si se cortó) según terminan."""
        from . import juntas
        from .swarm import Lost, render

        with self.using:
            self.halted, self.seen, self.last, self.trail = False, None, None, None
            self.notes, self.covered = "", 0
            self.talk.clear()
            first = 0
            while first < len(requests):
                views, prompts, pictures = [], [], []
                for messages in requests[first : first + (at_once or juntas.MOST)]:
                    if prompts and at_once is None and len(prompts) >= juntas.how_many(self.model, max(map(len, prompts))):
                        break
                    if self.sight:
                        messages = self.sight.place(messages)
                        pictures += self.sight.images
                    text = render(self.root, native(messages, self.harmony, self.marks), effort, None)
                    gemma = self.model.family.kind == 2
                    views.append(ChannelCalls(self.tok) if self.harmony else ThoughtCalls(self.tok, text) if gemma else TextCalls(self.tok, text))
                    prompts.append(self.encode(text))
                    if len(prompts[-1]) >= self.model.context:
                        raise Full("Una de las preguntas no cabe en la memoria de la conversación")
                picks = [sampler(sampling) for _ in prompts] if sampler(sampling) else None
                for again in (True, False):
                    try:
                        said = juntas.answer(self.model, prompts, limit, self.talk.stops, picks, lambda: self.halted)
                        break
                    except Lost:  # la tarjeta falló: se repite entero en el procesador
                        self.talk.clear()
                        if not again:
                            raise
                if self.sight:
                    self.sight.images = pictures
                    self.sight.forget()
                for i, (view, tokens) in enumerate(zip(views, said, strict=True)):
                    parts = [part for token in tokens for part in (*view.add(token), *(view.rest() if token in self.talk.stops else ()))]
                    yield first + i, parts, len(tokens), tokens[-1] not in self.talk.stops
                first += len(prompts)
                if self.halted:
                    return

    def next_text(self, text, effort):
        from .swarm import next_turn

        return next_turn(self.root, text, effort)

    def answer(self, messages, limit, effort, talk=None, sampling=None, tools=None):
        if with_tools(self.root, messages, tools) or any(m.get("images") for m in messages):
            yield from self.act(messages, limit, effort, sampling, tools)
            return
        with self.using:
            self.halted, whole, self.trail = False, messages, None
            talk = talk or "api " + stamp(self.split(messages)[1][:1])
            messages, notes, covered = self.arrange(messages, limit, talk)
            follows = self.seen is not None and plain(whole[:-1]) == self.seen and effort == self.effort and notes == self.notes
            if follows and self.hilo and self.model.pos + self.size(messages[-1]["content"]) + min(limit, 1024) > self.model.context:
                follows = False  # se vuelve a leer sin los razonamientos, que ya no hacen falta
            self.notes, self.covered = notes, covered
            self.request, self.effort = messages, effort
            ids = None if follows else self.talk.restart(self.opening(None))
            self.seen = None
            said, thought, gemma = [], False, self.model.family.kind == 2
            opened = self.model.family.opens and effort != "low"  # la plantilla ya abre el razonamiento
            view = Channels(self.tok) if self.harmony else Thoughts(self.tok) if gemma else Tags(self.tok, "<think>" if opened else "")
            for token in self.talk.ask(messages[-1]["content"], limit, pick=sampler(sampling), ids=ids):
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

    def close(self):
        """Suelta la RAM, la tarjeta y los archivos. La respuesta en curso tiene que haber terminado."""
        self.closed.set()
        with self.using:
            if self.sight:
                self.sight.close()
            self.model.close()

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
        from .tokens import stop_ids
        from .universal import Universal

        self.model, self.root, self.tok = Universal(root), root, load_tokenizer(root)
        self.stops, self.halt, self.used = stop_ids(root), False, 0
        self.context = min(context, getattr(self.model.model.config, "max_position_embeddings", None) or context)

    def answer(self, messages, limit, effort, talk=None, sampling=None, tools=None):
        from .swarm import render

        acts = with_tools(self.root, messages, tools)
        try:
            text = render(self.root, native(messages, False, inner_marks(self.tok)) if acts else messages, effort, tools)
            ids = self.tok.encode(text, add_special_tokens=False).ids
        except FileNotFoundError:  # modelo base, sin plantilla de conversación
            text = ""
            ids = self.tok.encode(messages[-1]["content"]).ids
        if len(ids) >= self.context:
            raise Full("La conversación ya no cabe en la memoria del modelo")
        self.halt, view = False, TextCalls(self.tok, text) if acts else Tags(self.tok, text)
        for token in self.model.generate(ids, min(limit, self.context - len(ids)), self.stops, sampler(sampling)):
            self.used = len(ids)
            parts = view.add(token) if acts else [view.add(token)]
            if acts and token in self.stops:
                parts += view.rest()
            parts = [(x[0], x[1].message() if x[0] == "call" else x[1]) for x in parts if x]
            yield parts[0] if parts else None
            yield from parts[1:]
            if self.halt:
                return

    def stop(self):
        self.halt = True

    def close(self):
        close = getattr(self.model, "close", None)
        if close:
            close()

    def where(self):
        s = self.model.summary()
        return f"{s['gpu']['blocks']} bloques en GPU, {s['ram']['blocks']} en RAM y {s['disco']['blocks']} en SSD"

    def room(self):
        return dict(used=self.used, context=self.context)


def load_tokenizer(root):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(papers(root) / "tokenizer.json"))
