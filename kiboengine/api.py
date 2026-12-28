"""El motor para otras aplicaciones, sin ventana ni servidor.

    from kiboengine import Engine

    with Engine("models/gpt-oss-20b") as engine:
        for text in engine.chat("Explícame qué es un agujero negro"):
            print(text, end="", flush=True)

``Engine`` y ``Reply`` son la parte estable: lo demás del paquete puede cambiar entre versiones.
"""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from . import sampling

PACES = "tranquilo", "normal", "ultra"
EFFORTS = "low", "medium", "high"


def _messages(asked):
    if isinstance(asked, str):
        asked = [dict(role="user", content=asked)]
    out = []
    for m in asked:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str):
            raise ValueError("Cada mensaje es un diccionario con «role» (system, user o assistant) y «content», que es un texto")
        out.append(dict(role=m["role"], content=m["content"]))
    if not out or out[-1]["role"] != "user" or not out[-1]["content"].strip():
        raise ValueError("El último mensaje debe ser del usuario")
    return out


class Reply:
    """Una respuesta mientras se escribe. Al recorrerla da trozos de texto, sin el razonamiento.

    ``pieces()`` da también el razonamiento. ``text`` y ``thinking`` esperan a que termine.
    """

    def __init__(self, source, limit, full):
        self._source, self._limit, self._cut = source, limit, False
        self._full, self._limited = full, False
        self._said, self._thought = [], []
        self._start, self._first, self._last, self._count = time.perf_counter(), None, None, 0
        self.done = False

    def pieces(self) -> Iterator[tuple[str, str]]:
        """Parejas ``("think" o "text", trozo)`` en el orden en que se escriben."""
        while not self.done:
            if self._cut:
                raise RuntimeError("Esta respuesta se cortó: el motor recibió otra pregunta o se cerró")
            try:
                piece = next(self._source)
            except StopIteration:
                self.done = True
                self._limited = self._count >= self._limit or self._full(self._count)
                return
            except BaseException:
                self._cut = True
                raise
            self._last = time.perf_counter()
            self._first = self._first or self._last
            self._count += 1
            if piece:
                (self._said if piece[0] == "text" else self._thought).append(piece[1])
                yield piece

    def __iter__(self) -> Iterator[str]:
        return (text for kind, text in self.pieces() if kind == "text")

    def _finish(self):
        for _ in self.pieces():
            pass

    def _drop(self):
        """Libera el motor. Lanza ``RuntimeError`` si otro hilo está recorriendo la respuesta ahora mismo."""
        if self.done or self._cut:
            return
        try:
            self._source.close()
        except ValueError:
            raise RuntimeError("El motor está respondiendo en otro hilo. Atiende una pregunta cada vez") from None
        self._cut = True

    @property
    def text(self) -> str:
        self._finish()
        return "".join(self._said)

    @property
    def thinking(self) -> str:
        self._finish()
        return "".join(self._thought)

    def __str__(self):
        return self.text

    @property
    def stats(self) -> dict:
        """Tokens escritos, segundos hasta el primero, tokens por segundo y si se cortó por ``max_tokens`` o ``context``."""
        span = self._last - self._first if self._count > 1 else 0
        return dict(
            tokens=self._count,
            first_s=round(self._first - self._start, 2) if self._first else None,
            speed=round((self._count - 1) / span, 2) if span else None,
            limited=self._limited,
        )


class Engine:
    """Un modelo de texto cargado. Atiende una pregunta cada vez.

    ``model``         carpeta del modelo, con sus archivos originales.
    ``context``       tokens que puede ocupar una conversación. Baja solo si no caben en la RAM.
    ``pace``          cuánto del equipo usa: "tranquilo", "normal" o "ultra". La respuesta es la misma.
    ``cache_dir``     carpeta donde guardar los textos largos ya leídos, para no volver a leerlos.
    ``low_priority``  cede el procesador a los demás programas. Cambia la prioridad de todo tu proceso.
    ``on_progress``   función que recibe el porcentaje mientras lee la entrada.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        context: int = 32768,
        pace: str = "normal",
        cache_dir: str | Path | None = None,
        low_priority: bool = False,
        on_progress: Callable[[int], None] | None = None,
    ):
        from .dialog import SwarmChat, UniversalChat
        from .run import inspect

        if pace not in PACES:
            raise ValueError(f"pace debe ser uno de estos: {', '.join(PACES)}")
        if isinstance(context, bool) or not isinstance(context, int) or context < 256:
            raise ValueError("context debe ser un número entero, de 256 o más")
        self.model = Path(model).expanduser().resolve()
        plan = inspect(self.model)
        self.mode = plan["mode"]
        self._reply, self._turn, self._closed = None, threading.Lock(), False

        def tell(**data):
            if on_progress and "reading" in data:
                on_progress(data["reading"])

        if self.mode == "enjambre":
            self._chat = SwarmChat(self.model, context, tell, pace, cache_dir and Path(cache_dir), gentle=low_priority)
        elif self.mode == "universal":
            try:
                self._chat = UniversalChat(self.model, context, tell)
            except ImportError as exc:
                raise ImportError(f"{self.model.name} es un modelo denso y necesita PyTorch: pip install 'kiboengine[crear]' ({exc})") from exc
        else:
            raise ValueError(f"{self.model.name} no es un modelo de texto. Engine solo admite texto por ahora")

    def chat(
        self,
        messages: str | list[dict],
        *,
        max_tokens: int = 4096,
        effort: str = "low",
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> Reply:
        """Responde a un texto o a una lista de mensajes ``{"role", "content"}``.

        Si la lista continúa la conversación anterior, solo se lee lo nuevo. ``temperature=0`` elige siempre
        la palabra más probable. ``effort`` es cuánto razona antes, en los modelos que razonan.
        """
        messages = _messages(messages)
        if effort not in EFFORTS:
            raise ValueError(f"effort debe ser uno de estos: {', '.join(EFFORTS)}")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens debe ser un número entero, de 1 o más")
        chosen = sampling.check(temperature, top_p, seed)
        with self._turn:
            if self._closed:
                raise RuntimeError("El motor está cerrado")
            if self._reply:
                self._reply._drop()
            self._reply = Reply(self._chat.answer(messages, max_tokens, effort, None, chosen), max_tokens, self._filled)
            return self._reply

    def _filled(self, written):
        room = self._chat.room()
        return room["used"] + (1 if self.mode == "enjambre" else written) >= room["context"]

    def stop(self) -> None:
        """Detiene la respuesta en curso tras la palabra que se está escribiendo. Se puede llamar desde otro hilo."""
        if chat := self._chat:
            chat.stop()

    @property
    def info(self) -> dict:
        """Qué hace el motor ahora: modo, dónde calcula y cuánta conversación tiene en memoria."""
        if self._closed:
            raise RuntimeError("El motor está cerrado")
        room = self._chat.room()
        return dict(model=self.model.name, mode=self.mode, where=self._chat.where(), context=room["context"], used=room["used"])

    def close(self) -> None:
        """Suelta la memoria. También ocurre al salir de ``with``."""
        with self._turn:
            if self._closed:
                return
            if self._reply:
                self._reply._drop()
            self._closed, chat = True, self._chat
            self._chat = self._reply = None
            chat.close()
            del chat
            gc.collect()  # el modelo y su conversación se nombran entre sí: sin esto la RAM tardaría en volver

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_) -> None:
        self.close()
