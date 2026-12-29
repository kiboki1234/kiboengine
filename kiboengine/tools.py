"""Herramientas: describirlas para el modelo, entender cuáles pide y ejecutarlas.

El modelo nunca ejecuta nada. Escribe una petición en el formato con que lo entrenaron y aquí se traduce
siempre a lo mismo: ``Call``, con el nombre y los datos. Las descripciones usan el formato de la API de OpenAI.
"""

from __future__ import annotations

import inspect
import json
import re
import types
import typing
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from . import mirar


class Full(ValueError):
    """La conversación no cabe en la memoria del modelo."""


NAME = re.compile(r"[A-Za-z_][\w-]{0,63}")
KINDS = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", tuple: "array", set: "array", dict: "object"}


@dataclass
class Call:
    """Una herramienta que pide el modelo. ``arguments`` es ``None`` si lo que escribió no se entiende."""

    name: str
    arguments: dict | None
    raw: str = ""
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    result: str | None = None
    error: str | None = None
    images: list = field(default_factory=list)  # las que enseña la herramienta al modelo

    def message(self):
        text = self.raw if self.arguments is None else json.dumps(self.arguments, ensure_ascii=False)
        return dict(id=self.id, type="function", function=dict(name=self.name, arguments=text))


@dataclass
class Tool:
    """Una función con su descripción y su riesgo.

    ``ask``: ``True`` si siempre pide permiso, ``False`` si nunca, ``None`` si depende de quien la usa, o una función
    que recibe los datos y lo decide. ``granted`` recibe los datos cuando se da el permiso.
    """

    function: Callable
    card: dict
    ask: bool | Callable | None = None
    granted: Callable | None = None

    @property
    def name(self):
        return self.card["function"]["name"]

    def __call__(self, **data):
        return self.function(**data)

    def needs(self, data):
        return self.ask(data) if callable(self.ask) else self.ask


def tool(function, ask=None, granted=None):
    """``Tool`` a partir de una función de Python con tipos y documentación."""
    return Tool(function, describe(function), ask, granted)


# ----- Describir --------------------------------------------------------------------------------------


def _kind(hint):
    """Esquema JSON de una anotación de Python."""
    if hint is inspect.Parameter.empty or hint is typing.Any:
        return dict(type="string")
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        real = [a for a in args if a is not type(None)]
        if len(real) == 1:
            return dict(_kind(real[0]), nullable=True)
        raise ValueError(f"el tipo {hint} mezcla varios: usa uno solo")
    if origin is typing.Literal:
        if not all(isinstance(a, str) for a in args):
            raise ValueError("Literal solo admite textos")
        return dict(type="string", enum=list(args))
    if origin is typing.Annotated:
        return dict(_kind(args[0]), **({"description": args[1]} if isinstance(args[1], str) else {}))
    base = origin or hint
    if base not in KINDS:
        raise ValueError(f"no se admite el tipo {hint}. Usa str, int, float, bool, list, dict o Literal")
    out = dict(type=KINDS[base])
    if out["type"] == "array":
        out["items"] = _kind(args[0]) if args else dict(type="string")
    return out


def describe(function):
    """Descripción de una función de Python: su nombre, sus tipos y su texto de documentación.

    Una línea ``dato: explicación`` en la documentación describe ese dato.
    """
    name = getattr(function, "__name__", "")
    if not NAME.fullmatch(name):
        raise ValueError(f"Una herramienta necesita un nombre normal, y esta se llama «{name}»")
    if inspect.iscoroutinefunction(function):
        raise ValueError(f"{name} es asíncrona. Pasa una función normal")
    doc = inspect.getdoc(function) or ""
    if not doc:
        raise ValueError(f"{name} no tiene documentación. El modelo la necesita para saber cuándo usarla")
    hints = typing.get_type_hints(function, include_extras=True)
    fields, needed = {}, []
    for p in inspect.signature(function).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY):
            raise ValueError(f"{name}: el dato {p.name} debe tener nombre propio, sin * ni /")
        try:
            fields[p.name] = _kind(hints.get(p.name, p.annotation))
        except ValueError as exc:
            raise ValueError(f"{name}, dato {p.name}: {exc}") from None
        if p.default is p.empty:
            needed.append(p.name)
        elif isinstance(p.default, (str, int, float, bool)):
            fields[p.name]["default"] = p.default
    said = []
    for line in doc.splitlines():
        m = re.match(r"\s*[`*-]*\s*(\w+)[`*]*\s*(?:\([^)]*\))?:\s+(.+)", line)
        if m and m[1] in fields:
            fields[m[1]].setdefault("description", m[2].strip())
        elif line.strip().rstrip(":").lower() not in ("args", "arguments", "datos", "parámetros"):
            said.append(line.strip())
    about = " ".join(filter(None, said))
    return dict(type="function", function=dict(name=name, description=about, parameters=dict(type="object", properties=fields, required=needed)))


def _simple(spec):
    """Quita de un esquema lo que las plantillas de los modelos no saben escribir."""
    if not isinstance(spec, dict):
        return {}
    spec = dict(spec)
    for key in ("anyOf", "oneOf"):
        options = [x for x in spec.get(key) or [] if x.get("type") != "null"]
        if spec.get(key) and len(options) == 1:
            nullable = len(options) < len(spec.pop(key))
            spec = {**options[0], **spec, **(dict(nullable=True) if nullable else {})}
    if isinstance(spec.get("type"), list):
        real = [t for t in spec["type"] if t != "null"]
        if len(real) < len(spec["type"]):
            spec["nullable"] = True
        spec["type"] = real[0] if real else "string"
    if isinstance(spec.get("properties"), dict):
        spec["properties"] = {k: _simple(v) for k, v in spec["properties"].items()}
    if isinstance(spec.get("items"), dict):
        spec["items"] = _simple(spec["items"])
    spec.setdefault("type", "object" if "properties" in spec else "string")
    return spec


def read_tools(tools):
    """Valida ``tools``: funciones de Python o descripciones de OpenAI. Devuelve (descripciones, ``Tool`` por nombre)."""
    cards, functions = [], {}
    if not isinstance(tools, (list, tuple)):
        raise ValueError("tools debe ser una lista")
    for one in tools:
        if isinstance(one, Tool) or callable(one):
            made = one if isinstance(one, Tool) else tool(one)
            card = made.card
            functions[made.name] = made
        else:
            about = one.get("function") if isinstance(one, dict) and one.get("type", "function") == "function" else None
            if not isinstance(about, dict) or not NAME.fullmatch(str(about.get("name"))):
                raise ValueError("Cada herramienta es una función o {«type»: «function», «function»: {«name», «description», «parameters»}}")
            shape = about.get("parameters") or dict(type="object", properties={})
            if not isinstance(shape, dict) or not isinstance(shape.get("properties") or {}, dict):
                raise ValueError(f"Los parámetros de {about['name']} no son un esquema JSON")
            card = dict(type="function", function=dict(name=about["name"], description=str(about.get("description") or ""), parameters=_simple(shape)))
        cards.append(card)
    names = [c["function"]["name"] for c in cards]
    if len(set(names)) < len(names):
        raise ValueError("Hay dos herramientas con el mismo nombre")
    return cards, functions


# ----- Entender lo que pide el modelo -----------------------------------------------------------------


def _object(text):
    try:
        value = json.loads(text) if text.strip() else {}
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def from_json(name, text):
    return Call(name, _object(text), text)


QUOTE = '<|"|>'


def from_gemma(text):
    """``call:nombre{dato:<|"|>texto<|"|>,otro:3}``, el formato de Gemma 4."""
    m = re.match(r"\s*call:\s*([\w.-]+)\s*", text)
    if not m:
        return Call("", None, text)
    at = m.end()

    def skip():
        nonlocal at
        while at < len(text) and text[at].isspace():
            at += 1

    def quoted():
        nonlocal at
        mark = QUOTE if text.startswith(QUOTE, at) else '"'
        end = text.index(mark, at + len(mark))
        out, at = text[at + len(mark) : end], end + len(mark)
        return out

    def value():
        nonlocal at
        skip()
        if text.startswith(QUOTE, at) or text.startswith('"', at):
            return quoted()
        if text.startswith("{", at):
            return pairs()
        if text.startswith("[", at):
            at, out = at + 1, []
            skip()
            while not text.startswith("]", at):
                out.append(value())
                comma("]")
            at += 1
            return out
        end = re.compile(r"[,}\]]").search(text, at)
        word, at = text[at : end.start()].strip(), end.start()
        try:
            return json.loads(word)
        except ValueError:
            return word

    def comma(close):
        nonlocal at
        skip()
        if text.startswith(",", at):
            at += 1
            skip()
        elif not text.startswith(close, at):
            raise ValueError("falta una coma")

    def pairs():
        nonlocal at
        if not text.startswith("{", at):
            raise ValueError("falta una llave")
        at, out = at + 1, {}
        skip()
        while not text.startswith("}", at):
            if text.startswith(QUOTE, at) or text.startswith('"', at):
                key = quoted()
                skip()
            else:
                end = text.index(":", at)
                key, at = text[at:end].strip(), end
            if not text.startswith(":", at):
                raise ValueError("faltan dos puntos")
            at += 1
            out[key] = value()
            comma("}")
        at += 1
        return out

    try:
        return Call(m[1], pairs() if at < len(text) else {}, text)
    except (ValueError, AttributeError, IndexError, RecursionError):
        return Call(m[1], None, text)


def from_tags(text):
    """Lo que Qwen escribe entre <tool_call> y </tool_call>: un objeto JSON o etiquetas, según la versión."""
    if m := re.match(r"\s*<function=([^>\s]+)>(.*)", text, re.S):
        found = re.findall(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", m[2], re.S)
        return Call(m[1], dict(found), text)
    data = _object(text)
    if not data or not isinstance(data.get("name"), str):
        name = re.search(r'"name"\s*:\s*"([^"]+)"', text)
        return Call(name[1] if name else "", None, text)
    args = data.get("arguments", {})
    return Call(data["name"], args if isinstance(args, dict) else _object(args) if isinstance(args, str) else None, text)


class TagCalls:
    """Separa del texto lo que va entre <tool_call> y </tool_call>, aunque llegue partido."""

    OPEN, SHUT = "<tool_call>", "</tool_call>"

    def __init__(self):
        self.held, self.inside, self.called = "", False, False

    def add(self, text):
        self.held += text
        if self.called and not self.inside:
            self.held = self.held.lstrip()  # los saltos entre una petición y otra no son respuesta
        while True:
            mark = self.SHUT if self.inside else self.OPEN
            before, found, after = self.held.partition(mark)
            if not found:
                break
            self.held = after
            if self.inside:
                self.called, self.held = True, after.lstrip()
                yield "call", from_tags(before)
            elif before.strip():
                yield "text", before
            self.inside = not self.inside
        if not self.inside:
            tail = next((n for n in range(len(self.OPEN) - 1, 0, -1) if self.held.endswith(self.OPEN[:n])), 0)
            out, self.held = self.held[: len(self.held) - tail], self.held[len(self.held) - tail :]
            if out:
                yield "text", out

    def rest(self):
        """Lo que quedó al terminar: una petición sin cerrar también cuenta."""
        out, self.held = self.held, ""
        if self.inside and out.strip():
            yield "call", from_tags(out)
        elif out and not self.inside:
            yield "text", out


def from_message(call):
    """``Call`` a partir de una petición en el formato de la API."""
    text = call["function"]["arguments"]
    return Call(call["function"]["name"], _object(text), text, call["id"])


def read_messages(asked):
    """Valida una conversación en el formato de la API de OpenAI. Las herramientas pedidas y sus resultados deben encajar."""
    out, waiting = [], {}
    for m in asked:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("Cada mensaje es un diccionario con «role» (system, user, assistant o tool) y «content»")
        role, text, calls = m["role"], m.get("content"), m.get("tool_calls")
        if text is None and role == "assistant" and calls:
            text = ""
        images = list(m.get("images") or ())
        if isinstance(text, list):
            text, more = mirar.split(text)
            images += more
        if not isinstance(text, str):
            raise ValueError("«content» debe ser un texto o una lista de partes")
        new = dict(role=role, content=text)
        if images:
            if role != "user":
                raise ValueError("Solo los mensajes del usuario llevan imágenes")
            if len(images) > mirar.MOST or not all(isinstance(i, str) and i.startswith(mirar.START) for i in images):
                raise ValueError(f"Hasta {mirar.MOST} imágenes por mensaje, como data:image/…;base64,…")
            new["images"] = images
        if role == "tool":
            if m.get("tool_call_id") not in waiting:
                raise ValueError("Un mensaje tool necesita el «tool_call_id» de una petición anterior sin resultado")
            new["tool_call_id"] = m["tool_call_id"]
            del waiting[m["tool_call_id"]]
        elif waiting:
            raise ValueError(f"Falta el resultado de {', '.join(waiting.values())}")
        if role == "assistant":
            if isinstance(m.get("reasoning_content"), str):
                new["reasoning_content"] = m["reasoning_content"]
            if calls:
                try:
                    new["tool_calls"] = [
                        dict(id=str(c["id"]), type="function", function=dict(name=str(c["function"]["name"]), arguments=c["function"].get("arguments") or "{}"))
                        for c in calls
                    ]
                except (KeyError, TypeError, AttributeError):
                    raise ValueError("«tool_calls» no tiene el formato de la API de OpenAI") from None
                waiting = {c["id"]: c["function"]["name"] for c in new["tool_calls"]}
        out.append(new)
    if waiting:
        raise ValueError(f"Falta el resultado de {', '.join(waiting.values())}")
    if not out or out[-1]["role"] not in ("user", "tool") or (out[-1]["role"] == "user" and not out[-1]["content"].strip() and "images" not in out[-1]):
        raise ValueError("El último mensaje debe ser del usuario, o el resultado de una herramienta")
    return out


# ----- Ejecutar ---------------------------------------------------------------------------------------


def _fit(value, spec):
    """Ajusta un dato a su tipo cuando la conversión no deja dudas: algunos modelos escriben «3» en vez de 3."""
    kind = spec.get("type")
    if isinstance(value, str) and kind in ("integer", "number", "boolean", "array", "object"):
        try:
            value = json.loads(value.strip().lower() if kind == "boolean" else value)
        except ValueError:
            pass
    good = dict(string=str, integer=int, number=(int, float), boolean=bool, array=list, object=dict).get(kind)
    if value is None and (spec.get("nullable") or "default" in spec):
        return None
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    if kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if good and (not isinstance(value, good) or (isinstance(value, bool) and kind != "boolean")):
        raise ValueError(f"debe ser de tipo {kind}")
    if spec.get("enum") and value not in spec["enum"]:
        raise ValueError(f"debe ser uno de estos: {', '.join(map(str, spec['enum']))}")
    if kind == "array" and isinstance(spec.get("items"), dict):
        value = [_fit(x, spec["items"]) for x in value]
    return value


def check_call(call, cards):
    """Datos listos para la función. Lanza ``ValueError`` con una explicación que el modelo pueda usar para corregirse."""
    shapes = {c["function"]["name"]: c["function"]["parameters"] for c in cards}
    if not call.name:
        raise ValueError(f"La petición no se entiende. Las herramientas que hay: {', '.join(shapes)}")
    if call.name not in shapes:
        raise ValueError(f"No existe la herramienta «{call.name}». Las que hay: {', '.join(shapes)}")
    if call.arguments is None:
        raise ValueError("Los datos no se entienden. Escribe un objeto JSON válido")
    fields, out = shapes[call.name].get("properties") or {}, {}
    if extra := [k for k in call.arguments if k not in fields]:
        raise ValueError(f"Datos que no existen: {', '.join(extra)}. Los que hay: {', '.join(fields) or 'ninguno'}")
    if lost := [k for k in shapes[call.name].get("required") or [] if k not in call.arguments]:
        raise ValueError(f"Faltan datos: {', '.join(lost)}")
    for key, value in call.arguments.items():
        try:
            out[key] = _fit(value, fields[key])
        except ValueError as exc:
            raise ValueError(f"El dato {key} {exc}") from None
    return out


def written(value, most):
    """El resultado como texto, recortado si es muy largo."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= most else f"{text[:most]}\n[Recortado: el resultado tiene {len(text)} caracteres]"


def harmless(text, marks):
    """Rompe las marcas internas del modelo que vengan en un resultado: un archivo o una web no deben poder hablar por el usuario."""
    for mark in marks:
        if mark in text:
            text = text.replace(mark, f"{mark[0]} {mark[1:]}")
    return text
