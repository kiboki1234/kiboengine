"""Un agente que responde preguntas sobre los archivos de una carpeta. Solo lee: no cambia ni borra nada.

    python ejemplos/agente_carpeta.py models/gpt-oss-20b CARPETA "¿Cuándo vence el contrato?"

El agente completo, que también cambia archivos y ejecuta órdenes, es ``python -m kiboengine agente``.
"""

import sys

from kiboengine import Engine
from kiboengine.kit import GUIA, archivos, calcular, datos


def dias_de_pago(cliente: str) -> int:
    """Da los días de plazo que tiene un cliente para pagar.

    cliente: nombre del cliente
    """
    return {"Panadería Luna": 30}.get(cliente, 15)  # aquí irían tus propias funciones


def main():
    if len(sys.argv) < 4:
        raise SystemExit('Uso: python ejemplos/agente_carpeta.py CARPETA_DEL_MODELO CARPETA_CON_ARCHIVOS "pregunta"')
    model, folder, asked = sys.argv[1:4]
    tools = [*archivos(folder), *datos(folder), calcular, dias_de_pago]
    with Engine(model, low_priority=True) as engine:
        run = engine.run([dict(role="system", content=GUIA), dict(role="user", content=asked)], tools)
        for kind, what in run.events():
            if kind == "call":
                print(f"  · {what.name} {what.arguments}", flush=True)
            elif kind == "text":
                print(what, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
