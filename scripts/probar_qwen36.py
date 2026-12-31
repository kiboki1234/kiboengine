"""Qwen 3.6 en el núcleo propio, como se usa de verdad: charla, razonamiento, herramientas, parar a medias y una imagen."""

import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from probar_imagenes import draw  # noqa: E402

from kiboengine import Engine  # noqa: E402

root = Path(sys.argv[1])
out = ROOT / "artifacts" / "qwen36" / time.strftime("%Y%m%d-%H%M%S")
photos, rows = draw(out / "fotos"), []


def note(name, good, **data):
    rows.append(dict(prueba=name, bien=bool(good), **data))
    (out / "resultado.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'BIEN' if good else 'MAL '} {name}: {json.dumps(data, ensure_ascii=False)[:500]}", flush=True)


def attempt(name, work):
    t = time.perf_counter()
    try:
        good, data = work()
        note(name, good, segundos=round(time.perf_counter() - t, 1), **data)
    except Exception as exc:
        traceback.print_exc()
        note(name, False, error=f"{type(exc).__name__}: {exc}")


with Engine(root, pace="ultra") as e:
    print(e.info, flush=True)
    talk = [dict(role="user", content="Me llamo Lucía y mi número favorito es el 47. Salúdame en una frase.")]

    def first():
        r = e.chat(talk, max_tokens=80)
        talk.append(r.message)
        return "Luc" in r.text, dict(texto=r.text, **r.stats)

    def second():
        talk.append(dict(role="user", content="¿Cuál es mi número favorito, más tres? Solo el número."))
        r = e.chat(talk, max_tokens=60)
        talk.append(r.message)
        return "50" in r.text, dict(texto=r.text, **r.stats)

    def thought():
        r = e.chat("Tengo 3 cajas con 12 huevos cada una y se rompen 5. ¿Cuántos quedan? Solo el número.", max_tokens=1200, effort="high")
        return "31" in r.text and r.thinking, dict(texto=r.text, penso=len(r.thinking), **r.stats)

    def tools():
        asked = []

        def precio(producto: str) -> str:
            """Precio de un producto de la tienda.

            producto: nombre del producto
            """
            asked.append(producto)
            return {"arroz": "1,35 dólares el kilo", "leche": "0,95 dólares el litro"}.get(producto.lower().strip(), "no existe")

        r = e.run("¿Cuánto cuestan 2 kilos de arroz y 1 litro de leche en total? Consulta los precios.", tools=[precio], max_tokens=600)
        return "3,65" in r.text or "3.65" in r.text, dict(texto=r.text, pidio=asked)

    def halt():
        source = iter(e.chat("Escribe un cuento de diez párrafos.", max_tokens=400))
        said = "".join(next(source) for _ in range(12))
        source.close()
        r = e.chat("Di solo la palabra: listo", max_tokens=20)
        return "listo" in r.text.lower(), dict(antes=said, texto=r.text)

    def picture():
        r = e.chat("¿Cuántos círculos y cuántos cuadrados hay, y de qué color? Responde en una línea.", images=[photos / "figuras.png"], max_tokens=80)
        low = r.text.lower()
        return any(w in low for w in ("3", "tres")) and any(w in low for w in ("2", "dos")), dict(texto=r.text, **r.stats)

    def again():
        r = e.chat("¿Cuál es la capital de Ecuador? Solo el nombre.", max_tokens=20)
        return "Quito" in r.text, dict(texto=r.text, info=str(e.info), **r.stats)

    for name, work in (("charla 1", first), ("charla 2, recuerda", second), ("razona", thought), ("herramientas", tools), ("parar y seguir", halt), ("imagen", picture), ("texto tras la imagen", again)):
        attempt(name, work)
print(f"\n{sum(r['bien'] for r in rows)} de {len(rows)} bien.\nListo. Resultados en", out)
