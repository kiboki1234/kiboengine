"""Cuánto tarda Gemma 4 en mirar una foto con la tarjeta y con el procesador, y si ven lo mismo. No cambia nada del PC."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from kiboengine import Engine  # noqa: E402

MODEL = ROOT / "models" / "gemma-4-26B-A4B-it-qat-q4_0-gguf"
SIZES = (376, 184), (900, 600)


def measure(engine):
    """Mira dos fotos con la tarjeta y con el procesador. Devuelve las medidas."""
    out, noise, seen = [], Image.effect_noise((900, 600), 90).convert("RGB"), {}
    engine.chat([dict(role="user", content="Di hola.")], images=[noise.resize(SIZES[0])], max_tokens=8, temperature=0)  # deja el modelo como al usarlo
    chat = engine._chat.chat
    eyes, card = chat.sight.eyes, chat.model.card
    with chat.using:  # que nada más use el modelo mientras se mide
        desk = card.crew.desk_bytes
        for name, room, turns in (("tarjeta", desk, 4), ("procesador", 0, 1)):
            eyes.rest()
            eyes.error, card.crew.desk_bytes = "", room
            for size in SIZES:
                for turn in range(turns):
                    begin = time.perf_counter()
                    got = eyes.look(noise.resize(size))
                    row = dict(como=name, foto=size, casillas=len(got), vuelta=turn, total=round(time.perf_counter() - begin, 3), tarjeta=bool(eyes.bench), error=eyes.error, **{k: round(v, 3) for k, v in eyes.times.items()})
                    first = seen.setdefault(size, got)
                    row["diferencia"] = float(abs(got - first).max() / abs(first).max())
                    out.append(row)
                    print({k: v for k, v in row.items() if v != ""}, flush=True)
        eyes.rest()
        eyes.error, card.crew.desk_bytes = "", desk
    path = ROOT / "artifacts" / time.strftime("vista-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    with Engine(MODEL, pace="ultra", context=8192) as engine:
        measure(engine)
    print("\nListo.")


if __name__ == "__main__":
    main()
