"""Prueba con un modelo real: ¿recuerda una conversación después de resumirla?

    python scripts/probar_memoria.py --output artifacts/memoria/prueba

Lee una conversación con datos concretos, la resume en el grafo, la saca de la memoria del modelo y le hace cuatro
preguntas. Cada dato que aparece bien en la respuesta cuenta un punto.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from kiboengine.app.worker import SwarmChat  # noqa: E402

MODELS = ("gemma-4-26B-A4B-it-qat-q4_0-gguf", "gpt-oss-20b")
H=[]
def d(u,a): H.extend([dict(role="user",content=u),dict(role="assistant",content=a)])
R="Conviene documentar cada paso, hacer una copia de seguridad antes de tocar nada y probar primero en un entorno aparte para no interrumpir el servicio. "
d("Hola, soy Marta. Trabajo en Rutas del Sur, una empresa de reparto de Guayaquil, y quiero una aplicación que ordene las entregas de 14 camiones. Respóndeme siempre con frases cortas.","Hola, Marta. Entendido: frases cortas. Para ordenar entregas de 14 camiones haría falta la lista de direcciones, los horarios y la capacidad de cada camión. "+R*2)
d("Cada camión carga como máximo 3.200 kilos, menos el camión 7, que solo carga 1.850. Los pedidos salen del archivo D:\\pedidos\\diario.csv.","Anotado. El camión 7 necesita una regla aparte. "+R*3)
d("¿Qué base de datos me recomiendas?","Para un solo equipo, SQLite. Si varias personas escriben a la vez, PostgreSQL. "+R*3)
d("Van a usarla cinco personas a la vez. Entonces PostgreSQL. El servidor es 192.168.10.45 y la entrega del proyecto es el 14 de marzo.","Queda decidido PostgreSQL en 192.168.10.45, con entrega el 14 de marzo. "+R*3)
d("¿Con qué método se calculan las rutas?","Empezaría con ahorros de Clarke y Wright, que es rápido, y lo mejoraría con intercambios 2-opt. "+R*3)
d("Bien, usemos ese. Cambiaron el servidor: ahora es 192.168.10.80. Falta que me den la clave de la API de mapas, se la pedí a Julio.","Actualizado: servidor 192.168.10.80. Queda pendiente la clave de la API de mapas, que debe dar Julio. "+R*3)
d("El almacén abre a las 6:30 y ningún camión puede volver después de las 19:00.","Lo añado como restricciones de horario. "+R*3)
d("¿Puedes explicarme qué es 2-opt?","Toma una ruta, quita dos tramos y los vuelve a unir al revés. Si la ruta queda más corta, guarda el cambio. Repite hasta que nada mejora. "+R*2)

# (pregunta, datos que deben salir, datos ya cambiados que no deben salir)
ASKED = (
    ("¿En qué servidor va la base de datos y cuánto puede cargar el camión 7?", ("192.168.10.80", "1.850|1850|1,850|1 850"), ("192.168.10.45",)),
    ("¿Qué tengo pendiente y a quién se lo pedí?", ("clave", "Julio"), ()),
    ("¿Cuál es la fecha de entrega, a qué hora abre el almacén y de qué archivo salen los pedidos?", ("14 de marzo", "6:30", "diario.csv"), ()),
    ("¿Qué método de rutas elegimos y cómo se llama mi empresa?", ("Clarke", "Rutas del Sur"), ()),
)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--only", nargs="*", default=MODELS)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    results = []
    for name in a.only:
        if not (a.models / name / "config.json").exists():
            print(f"Falta {name}", flush=True)
            continue
        print(f"\n===== {name}", flush=True)
        c = SwarmChat(a.models / name, 4096, lambda **k: None, "normal", a.output / "lecturas", a.output / f"{name}.sqlite")
        talk, rest, start = "prueba0001", [dict(m) for m in H], time.time()

        def ask(question):
            rest.append(dict(role="user", content=question))
            begin = time.time()
            said = "".join(x[1] for x in c.answer(rest, 200, "low", talk) if x and x[0] == "text").strip()
            rest.append(dict(role="assistant", content=said))
            print(f"\n>>> {question}\n{said}\n[{time.time() - begin:.0f} s]", flush=True)
            return said, round(time.time() - begin, 1)

        ask("Gracias. ¿Me repites en una frase qué hace 2-opt?")
        written, real = [], c.write

        def write(*args):
            written.append(real(*args))
            return written[-1]

        c.write, begin = write, time.time()
        end = len(H) - 2
        c.order(rest, end, talk, 0, lambda: False, live=True)
        ordered = round(time.time() - begin, 1)
        size = c.size("".join(m["content"] for m in rest[:end])), c.size(c.hilo.notes(talk))
        print(f"\n--- Lo que escribió al resumir, {ordered} s\n{written[0]}\n\n--- Notas: de {size[0]} a {size[1]} tokens\n{c.hilo.notes(talk)}", flush=True)
        right = total = wrong = 0
        answers = []
        for question, good, bad in ASKED:
            said, seconds = ask(question)
            plain = said.replace("\u202f", " ").replace("\u00a0", " ").lower()
            hits = [any(x.lower() in plain for x in g.split("|")) for g in good]
            right, total, wrong = right + sum(hits), total + len(hits), wrong + sum(x.lower() in plain for x in bad)
            answers.append(dict(question=question, said=said, seconds=seconds, hits=hits))
        print(f"\n*** {name}: {right} de {total} datos bien, {wrong} datos viejos. {time.time() - start:.0f} s en total", flush=True)
        results.append(dict(model=name, right=right, total=total, stale=wrong, order_s=ordered, tokens=size, written=written, notes=c.hilo.notes(talk), answers=answers))
        (a.output / "memoria.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        c.model.close()


if __name__ == "__main__":
    main()
