"""python -m kiboengine abre la aplicación. Con un nombre delante, hace una sola cosa: run, general, agente, ajustes, imagen, video-grande, video, 3d, voz o hablar."""

import sys
from importlib import import_module
from importlib.util import find_spec

COMMANDS = {
    "app": "app.desktop",
    "run": "run",
    "general": "general",
    "agente": "agent",
    "ajustes": "tuning",
    "imagen": "image.qwen",
    "video-grande": "video.large",
    "video": "video.cli",
    "3d": "shape.cli",
    "voz": "voz",
    "hablar": "sonido",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    name = argv.pop(0) if argv and not argv[0].startswith("-") else "app"
    if name not in COMMANDS:
        raise SystemExit(f"No existe «{name}». Se puede usar: {', '.join(COMMANDS)}")
    if name == "app" and "--servidor" not in argv and find_spec("PIL") is None:
        raise SystemExit("Aquí solo está instalado el motor. Para abrir la aplicación: pip install \"kiboengine[app]\"")
    return import_module(f".{COMMANDS[name]}", "kiboengine").main(argv)


if __name__ == "__main__":
    main()
