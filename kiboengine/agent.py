"""Un agente completo en la terminal: lee y cambia archivos, ejecuta órdenes, busca en internet y sigue un plan.

    python -m kiboengine agente models/gpt-oss-20b --carpeta D:/Proyecto
    python -m kiboengine agente models/gpt-oss-20b --carpeta D:/Proyecto --tarea "Resume las notas en un archivo"
    python -m kiboengine agente MODELO --mcp "npx -y @modelcontextprotocol/server-memory"

Pide permiso antes de cambiar algo, ejecutar una orden o abrir un sitio web nuevo.
En la conversación: /nuevo empieza otra, /salir termina y Ctrl+C detiene la tarea en curso.
"""

import argparse
import shlex
from pathlib import Path

NEVER = {"ejecutar_comando", "ejecutar_python"}  # cada orden es distinta: el permiso no vale para la siguiente


def toolbox(carpeta, *, cambiar=True, ordenes=True, internet=True, preguntar=None, ocr=None, detenida=None, ver=False):
    """Las herramientas de un agente que trabaja en ``carpeta``, según lo que se le deje hacer. ``ocr``: carpeta de Unlimited-OCR. ``ver``: si el modelo ve imágenes."""
    from . import kit

    tools = [*kit.archivos(carpeta, cambiar=cambiar), *kit.datos(carpeta), kit.calcular, kit.calcular_fecha, kit.plan(), *kit.notas(carpeta)[not cambiar :]]
    if ver:
        tools += kit.vista(carpeta)
    if ocr:
        tools += kit.lector(carpeta, ocr, detenida)
    if ordenes:
        tools += kit.terminal(carpeta)
    if internet:
        tools += kit.internet()
    return [*tools, kit.preguntar(preguntar)] if preguntar else tools


class Permits:
    """Pregunta en la terminal y recuerda los «siempre» de esta sesión."""

    def __init__(self, ask=input, always=None):
        self.ask, self.always = ask, always or set()

    def __call__(self, call):
        from .kit.permiso import visible

        if call.name in self.always:
            return True
        print(f"\n\n  PERMISO para {call.name}")
        for key, value in (call.arguments or {}).items():
            lines = visible(str(value)).splitlines() or [""]
            print(f"    {key}: {lines[0]}" + "".join(f"\n      {x}" for x in lines[1:]))
        once = call.name in NEVER
        try:
            said = self.ask(f"  ¿Lo permites? (s = sí, n = no{'' if once else ', t = sí a todas las de este tipo'}) ").strip().lower()
        except EOFError:
            return False
        if said == "t" and not once:
            self.always.add(call.name)
        return said in ("s", "si", "sí") or (said == "t" and not once)


def show(run):
    """Escribe cada paso a medida que ocurre."""
    from .kit.permiso import visible

    writing = thinking = False
    for kind, what in run.events():
        if kind == "think":
            if not thinking:
                print("\n  (pensando…)", end="", flush=True)
            thinking = True
            continue
        thinking = False
        if kind == "call":
            data = ", ".join(f"{k}={v!r}" for k, v in (what.arguments or {}).items())
            print(f"\n  · {what.name}({data if len(data) < 160 else data[:157] + '…'})", end="", flush=True)
            writing = False
        elif kind == "result":
            lines = [x for x in visible(what.result).splitlines() if x.strip()] or ["(vacío)"]
            if what.name == "actualizar_plan" and not what.error:
                print("".join(f"\n      {x}" for x in lines), end="", flush=True)
            else:
                print(f"\n      {lines[0][:150]}" + (f"  … {len(lines) - 1} líneas más" if len(lines) > 1 else ""), end="", flush=True)
        else:
            print(what if writing else f"\n\nAgente: {what.lstrip()}", end="", flush=True)
            writing = True
    print("\n\n[Paró antes de terminar: llegó al límite de pasos o de tokens. Escribe «sigue» para continuar]" if run.limited else "")


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine agente", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--carpeta", type=Path, default=Path.cwd(), help="Dónde trabaja. Por defecto, la carpeta actual")
    p.add_argument("--tarea", help="Hace esta tarea y termina")
    p.add_argument("--solo-leer", action="store_true", help="Sin cambiar archivos ni ejecutar órdenes")
    p.add_argument("--sin-internet", action="store_true")
    p.add_argument("--ocr", type=Path, metavar="CARPETA", help="Carpeta de Unlimited-OCR, para leer fotos y PDF escaneados")
    p.add_argument("--mcp", action="append", default=[], metavar="ORDEN", help="Orden que abre un servidor MCP. Se puede repetir")
    p.add_argument("--pasos", type=int, default=25, help="Herramientas seguidas antes de parar")
    p.add_argument("--esfuerzo", choices=("low", "medium", "high"), default="low", help="Cuánto razona")
    p.add_argument("--ritmo", choices=("tranquilo", "normal", "ultra"), default="normal")
    a = p.parse_args(argv)
    from . import kit
    from .api import Engine
    from .mirar import eyes
    from .tuning import place

    if not a.carpeta.is_dir():
        p.error(f"No existe la carpeta {a.carpeta}")
    question = None if a.tarea else lambda q: input(f"\n\n  El agente pregunta: {q}\n  Respuesta: ")
    tools = toolbox(a.carpeta, cambiar=not a.solo_leer, ordenes=not a.solo_leer, internet=not a.sin_internet, preguntar=question, ocr=a.ocr, ver=eyes(a.model) is not None)
    servers = []
    try:
        for order in a.mcp:
            servers.append(kit.Mcp(*shlex.split(order.replace("\\", "/")), carpeta=a.carpeta))
            tools += servers[-1].tools
            print(f"MCP {servers[-1].name}: {len(servers[-1].tools)} herramientas")
        print(f"Cargando {a.model.name}…", flush=True)
        read = [0]

        def progress(percent):
            if percent // 25 > read[0]:
                print(".", end="", flush=True)
            read[0] = percent // 25

        rules = [dict(role="system", content=f"{kit.GUIA}\nCarpeta de trabajo: {a.carpeta.resolve()}")]
        with Engine(a.model, pace=a.ritmo, low_priority=True, cache_dir=place().parent / "lecturas-agente", on_progress=progress) as engine:
            print(f"{engine.info['where']}. {len(tools)} herramientas en {a.carpeta.resolve()}")
            messages, permits = rules, Permits()
            while asked := a.tarea or input("\nTú: ").strip():
                if asked == "/salir":
                    break
                if asked == "/nuevo":
                    messages = rules
                    print("Conversación nueva")
                    continue
                try:
                    run = engine.run([*messages, dict(role="user", content=asked)], tools, max_steps=a.pasos, confirm=permits, effort=a.esfuerzo)
                    show(run)
                    messages = run.messages
                except KeyboardInterrupt:
                    print("\n[Detenido. Lo que ya se hizo no se deshace]")
                except ValueError as exc:
                    print(f"\n[{exc}. Escribe /nuevo para empezar otra conversación]")
                if a.tarea:
                    break
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        for s in servers:
            s.close()


if __name__ == "__main__":
    main()
