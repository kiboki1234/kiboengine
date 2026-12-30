"""Proceso que tiene cargado un modelo de texto. Habla con el servidor por líneas JSON.

Entrada: {"messages": [...], "limit": n, "effort": "low", "sampling": {...}, "tools": [...]}  o  {"stop": true}
Salida:  {"ready": ...}, {"reading": %}, {"think": "..."}, {"text": "..."}, {"call": {...}}, {"done": {...}} y {"error": "..."}
"""

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path

import psutil

from ..dialog import Interrupted, SwarmChat, UniversalChat
from ..mirar import Seeing, own
from ..tools import Full

MIB = 2**20


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--mode", choices=("enjambre", "universal", "general"), required=True)
    p.add_argument("--pace", default="normal")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--hilo", type=Path, help="Archivo con lo resumido de las conversaciones largas")
    p.add_argument("--memo", type=Path, help="Carpeta de las lecturas guardadas")
    p.add_argument("--ojos", action="store_true", help="Se abre ya con la parte que ve imágenes")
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
        if a.mode in ("enjambre", "general"):

            def make():
                if a.mode == "enjambre":
                    return SwarmChat(a.model, a.context, tell, a.pace, a.memo, a.hilo)
                from ..general import GeneralChat

                return GeneralChat(a.model, a.context, tell, a.pace)

            chat = Seeing(make, a.model, a.context, tell, a.pace, ready=a.ojos and not (a.mode == "enjambre" and own(a.model)))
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
        if hasattr(chat, "process"):
            chat.close()  # llama.cpp es otro programa: no se cierra solo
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
            for piece in chat.answer(order["messages"], order["limit"], order.get("effort", "low"), order.get("talk"), order.get("sampling"), order.get("tools")):
                marks.append(time.perf_counter())
                if piece:
                    tell(**{piece[0]: piece[1]})
            span = marks[-1] - marks[0] if marks else 0
            tell(
                done=dict(
                    tokens=len(marks),
                    first_s=round(marks[0] - start, 1) if marks else None,
                    speed=round((len(marks) - 1) / span, 2) if span else None,
                    ram_mib=(psutil.Process().memory_info().rss + (chat.memory() if hasattr(chat, "memory") else 0)) // MIB,
                    **chat.room(),
                )
            )
        except Exception as exc:  # noqa: BLE001 - un mensaje fallido no cierra el modelo
            import traceback

            traceback.print_exc()
            if isinstance(getattr(chat, "chat", None), SwarmChat):
                chat.talk.clear()
                chat.seen = chat.trail = None
            full = dict(full=True) if isinstance(exc, Full) else {}
            tell(error="Detenido" if isinstance(exc, Interrupted) else str(exc) or type(exc).__name__, **full)


if __name__ == "__main__":
    main()
