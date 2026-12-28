"""Una conversación en la terminal con el motor de KiboEngine, sin la aplicación.

    python ejemplos/conversar.py models/gpt-oss-20b
"""

import sys

from kiboengine import Engine


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python ejemplos/conversar.py CARPETA_DEL_MODELO")
    print("Cargando el modelo…", flush=True)
    with Engine(sys.argv[1], low_priority=True) as engine:
        print(f"{engine.info['where']}. Escribe tu mensaje, o una línea vacía para salir.")
        messages = []
        while asked := input("\nTú: ").strip():
            messages.append(dict(role="user", content=asked))
            reply = engine.chat(messages)
            print("\nModelo: ", end="", flush=True)
            for text in reply:
                print(text, end="", flush=True)
            messages.append(dict(role="assistant", content=reply.text))
            s = reply.stats
            print(f"\n\n[{s['tokens']} tokens, {s['speed'] or '-'} por segundo, {s['first_s']} s hasta empezar]")


if __name__ == "__main__":
    main()
