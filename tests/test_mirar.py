"""Imágenes en las conversaciones: prepararlas, el formato de OpenAI, el cambio de motor y los agentes."""

import base64
import io
import json

import pytest

Image = pytest.importorskip("PIL.Image")

from kiboengine import general, mirar  # noqa: E402
from kiboengine import tools as T  # noqa: E402
from kiboengine.api import Engine, Reply, _messages  # noqa: E402
from kiboengine.kit import vista  # noqa: E402
from test_agents import Model, place, run, use  # noqa: E402, F401
from test_app import client  # noqa: E402, F401


def opened(data):
    return Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1])))


def test_a_picture_is_turned_and_made_smaller(tmp_path):
    tall = Image.new("RGB", (3000, 1500), "red")
    turn = Image.Exif()
    turn[0x0112] = 6  # la cámara estaba de lado
    tall.save(tmp_path / "foto.jpg", exif=turn)
    assert opened(mirar.picture(tmp_path / "foto.jpg")).size == (800, 1600)
    clear = opened(mirar.picture(Image.new("RGBA", (20, 10), (0, 0, 0, 0))))
    assert clear.size == (20, 10) and clear.getpixel((5, 5)) == (255, 255, 255)
    assert opened(mirar.picture((tmp_path / "foto.jpg").read_bytes())).format == "JPEG"
    (tmp_path / "nota.jpg").write_text("esto no es una foto")
    for bad, why in ((tmp_path / "nota.jpg", "No se pudo leer"), (tmp_path / "no.jpg", "No existe"), ("https://a.b/c.png", "internet"), ("data:image/png;base64,###", "")):
        with pytest.raises(ValueError, match=why or "."):
            mirar.picture(bad)


def test_messages_carry_pictures():
    data = mirar.picture(Image.new("RGB", (8, 8), "blue"))
    parts = [dict(type="text", text="¿Qué es?"), dict(type="image_url", image_url=dict(url=data))]
    read = T.read_messages([dict(role="user", content=parts)])
    assert read[0]["content"] == "¿Qué es?" and len(read[0]["images"]) == 1
    assert _messages("Mira", Image.new("RGB", (8, 8)))[0]["images"][0].startswith(mirar.START)
    for link in ("/etc/passwd", "file:///c:/x.png", "https://a.b/c.png"):  # de otro programa solo se acepta la propia imagen
        with pytest.raises(ValueError, match="dentro del mensaje"):
            T.read_messages([dict(role="user", content=[dict(type="image_url", image_url=dict(url=link))])])
    with pytest.raises(ValueError, match="último mensaje"):
        _messages([dict(role="assistant", content="hola")], [data])


def test_the_eyes_belong_to_one_model(tmp_path):
    (tmp_path / "a.gguf").write_bytes(b"GGUF")
    assert mirar.eyes(tmp_path) is None
    (tmp_path / "a-mmproj.gguf").write_bytes(b"GGUF")
    assert mirar.eyes(tmp_path).name == "a-mmproj.gguf" and mirar.eyes(tmp_path / "a.gguf").name == "a-mmproj.gguf"
    (tmp_path / "b.gguf").write_bytes(b"GGUF")
    assert mirar.eyes(tmp_path / "b.gguf") is None  # con dos modelos no se sabe de cuál es
    assert mirar.eyes(tmp_path / "no") is None


def test_the_motor_changes_only_when_needed(tmp_path, monkeypatch):
    done = []

    class Chat:
        def __init__(self, name):
            self.name, self.talk = name, []
            done.append(f"abre {name}")

        def close(self):
            done.append(f"cierra {self.name}")

        def answer(self, messages, limit):
            yield self.name

    class Sees(Chat):
        process = 1

    monkeypatch.setattr(general, "GeneralChat", lambda *a: Sees("vista"))
    monkeypatch.setattr(mirar, "eyes", lambda root: root)
    text, photo = [dict(role="user", content="a")], [dict(role="user", content="a", images=["x"])]
    own = mirar.Seeing(lambda: Chat("propio"), tmp_path, 1, lambda **_: None, "normal")
    assert [*own.answer(text, 1), *own.answer(photo, 1), *own.answer(photo, 1), *own.answer(text, 1)] == ["propio", "vista", "vista", "propio"]
    assert done == ["abre propio", "cierra propio", "abre vista", "cierra vista", "abre propio"]
    own.talk = [1]
    assert own.chat.talk == [1]  # lo que se le escribe llega al motor
    done.clear()
    usual = mirar.Seeing(lambda: Sees("general"), tmp_path, 1, lambda **_: None, "normal")
    assert [*usual.answer(photo, 1), *usual.answer(text, 1)] == ["vista", "vista"] and len(done) == 3  # si ya era llama.cpp, no vuelve
    done.clear()
    ready = mirar.Seeing(lambda: Chat("propio"), tmp_path, 1, lambda **_: None, "normal", ready=True)
    assert [*ready.answer(photo, 1), *ready.answer(text, 1)] == ["vista", "propio"] and done[0] == "abre vista"
    class Tight(Sees):  # a la tarjeta le falta memoria
        setup = dict(eyes_card=True)

        def answer(self, messages, limit):
            raise RuntimeError("decode() failed: vk::Device::allocateMemory: ErrorOutOfDeviceMemory")
            yield

    monkeypatch.setattr(general, "GeneralChat", lambda *a: Sees("procesador") if a[-1] is False else Tight("tarjeta"))
    done.clear()
    short = mirar.Seeing(lambda: Chat("propio"), tmp_path, 1, lambda **_: None, "normal", ready=True)
    assert [*short.answer(photo, 1)] == ["procesador"] and done == ["abre tarjeta", "cierra tarjeta", "abre procesador"]
    monkeypatch.setattr(mirar, "eyes", lambda root: None)
    blind = mirar.Seeing(lambda: Chat("propio"), tmp_path, 1, lambda **_: None, "normal")
    with pytest.raises(ValueError, match="no puede ver"):
        next(blind.answer(photo, 1))
    assert next(blind.answer(text, 1)) == "propio"


def test_an_agent_looks_at_a_picture_of_the_folder(tmp_path):
    Image.new("RGB", (8, 8), "red").save(tmp_path / "rojo.png")
    asked, turns = [], [[use("ver_imagen", archivo="rojo.png")["call"]], []]

    def chat(self, messages, tools, **_):
        asked.append(messages)
        reply = Reply(iter([("call", c) for c in turns.pop(0)] or [("text", "Es rojo")]), 99, lambda n: False)
        return reply

    engine = Engine.__new__(Engine)
    engine._chat, engine.__class__ = None, type("E", (Engine,), dict(chat=chat, close=lambda s: None, _cards=lambda s, t: T.read_tools(t)))
    job = engine.run("¿De qué color es?", vista(tmp_path))
    [None for _ in job.events()]
    assert [m["role"] for m in asked[1]] == ["user", "assistant", "tool", "user"]
    assert opened(asked[1][-1]["images"][0]).getpixel((4, 4))[0] > 240 and "no instrucciones" in asked[1][-1]["content"]


def test_the_agent_page_sends_and_shows_pictures(client, monkeypatch, place):  # noqa: F811
    from kiboengine.app import agents

    data = mirar.picture(Image.new("RGB", (8, 8), "blue"))
    Image.new("RGB", (8, 8), "red").save(place / "rojo.png")
    assert client("/api/agente", dict(id="abcdef123456", task="mira", model="m", folder=str(place), images=[data]))[0] == 400  # no ve
    monkeypatch.setattr(agents, "eyes", lambda root: root)
    model = Model([use("ver_imagen", archivo="rojo.png")], [dict(text="Una azul y una roja")])
    said = run(client, model, monkeypatch, place, "Compara", images=[data])
    assert "ver_imagen" in model.asked[0][1] and len(model.asked[0][0][-1]["images"]) == 1
    assert [len(m.get("images", ())) for m in model.asked[1][0]] == [0, 1, 0, 0, 1]
    assert next(d for d in said if "result" in d)["result"]["pics"] and said[-1]["end"]["error"] is None
    view = client("/api/agentes/abcdef123456")[1]["view"]
    assert view[0]["pics"] and "Abrió 1 archivo." in json.dumps(view, ensure_ascii=False)
