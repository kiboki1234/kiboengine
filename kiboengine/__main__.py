"""python -m kiboengine abre la aplicación. Con un nombre delante, hace una sola cosa: run, ajustes, imagen, video-grande, video o 3d."""

import sys
from importlib import import_module

COMMANDS = {
    "app": "app.desktop",
    "run": "run",
    "ajustes": "tuning",
    "imagen": "image.qwen",
    "video-grande": "video.large",
    "video": "video.cli",
    "3d": "shape.cli",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    name = argv.pop(0) if argv and not argv[0].startswith("-") else "app"
    if name not in COMMANDS:
        raise SystemExit(f"No existe «{name}». Se puede usar: {', '.join(COMMANDS)}")
    return import_module(f".{COMMANDS[name]}", "kiboengine").main(argv)


if __name__ == "__main__":
    main()
