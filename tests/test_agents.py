"""Los agentes de la aplicación: pasos, permisos, preguntas, detener y continuar. El modelo está escrito de antemano."""

import json
import time

import pytest

from kiboengine import tools as T
from kiboengine.app import agents
from test_app import client, until  # noqa: F401

NAME = "abcdef123456"


class Model:
    """Hace de modelo cargado: cada turno es una lista de sucesos, o una función de los mensajes que recibe."""

    id, state = "m", "listo"

    def __init__(self, *turns):
        self.turns, self.asked, self.stopped = list(turns), [], False

    def ask(self, messages, limit, effort, talk, sampling, tools):
        self.asked.append((messages, [c["function"]["name"] for c in tools]))
        for data in self.turns.pop(0):
            yield data
        yield dict(done=dict(tokens=10, speed=5.0))

    def stop(self):
        self.stopped = True


def use(name, **args):
    return dict(call=dict(id=f"c{time.perf_counter_ns()}", type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False))))


@pytest.fixture
def place(tmp_path):
    folder = tmp_path / "trabajo"
    folder.mkdir()
    (folder / "nota.txt").write_text("El canon es de 850 dólares.\n", encoding="utf-8")
    return folder


def run(client, model, monkeypatch, place, task="Hazlo", answers=(), **more):  # noqa: F811
    monkeypatch.setattr(client.app, "load", lambda *_: model)
    said, answers = [], list(answers)
    for line in client.events("/api/agente", dict(dict(id=NAME, task=task, model="m", folder=str(place)), **more)):
        said.append(json.loads(line))
        if "ask" in said[-1]:
            assert client("/api/agente/responder", dict(n=said[-1]["ask"]["n"], value=answers.pop(0)))[0] == 200
    assert not answers
    return said


def test_an_agent_works_step_by_step_and_is_saved(client, monkeypatch, place):  # noqa: F811
    model = Model([dict(think="miro"), use("leer_archivo", archivo="nota.txt")], [dict(reading=50), dict(text="Son 850"), dict(text=" dólares")])
    said = run(client, model, monkeypatch, place, "¿Cuánto es el canon?")
    assert [next(iter(d)) for d in said] == ["think", "call", "result", "reading", "text", "text", "end"]
    assert "850" in said[2]["result"]["result"] and said[-1]["end"]["saved"] and said[-1]["end"]["error"] is None
    names = model.asked[0][1]
    assert "leer_archivo" in names and not {"editar_archivo", "ejecutar_python", "buscar_web", "guardar_nota"} & set(names)  # por defecto, solo leer
    assert model.asked[1][0][0]["role"] == "system" and str(place) in model.asked[1][0][0]["content"]
    assert client("/api/agentes")[1][0]["title"] == "¿Cuánto es el canon?"
    kept = client(f"/api/agentes/{NAME}")[1]
    assert "messages" not in kept and [next(iter(v)) for v in kept["view"]] == ["me", "think", "call", "text", "note"] and kept["view"][3]["text"] == "Son 850 dólares" and "Abrió 1 archivo." in kept["view"][4]["note"]
    only = run(client, Model([use("ver_carpeta")], [dict(text="Hay una nota")]), monkeypatch, place, id="abcdef999999")[-1]["end"]["note"]
    assert "No abrió ningún archivo" in only
    look = use("mirar_archivos", archivos=["nota.txt", "otra.txt", "."])
    assert "Abrió 1 archivo." in run(client, Model([look], [dict(text="Una nota")]), monkeypatch, place, id="abcdef999999")[-1]["end"]["note"]
    client("/api/agentes/abcdef999999", method="DELETE")
    # La tarea continúa con todo lo anterior.
    model.turns = [[dict(text="Sí")]]
    run(client, model, monkeypatch, place, "¿Seguro?")
    assert [m["role"] for m in model.asked[-1][0]] == ["system", "user", "assistant", "tool", "assistant", "user"]
    client(f"/api/agentes/{NAME}", method="DELETE")
    assert client("/api/agentes")[1] == [] and client.app.agents.view() is None


def test_nothing_changes_without_permission(client, monkeypatch, place):  # noqa: F811
    change = lambda new: use("editar_archivo", archivo="nota.txt", buscar="850", reemplazar=new)  # noqa: E731
    said = run(client, Model([change("900")], [dict(text="No pude")]), monkeypatch, place, answers=["no"], can="cambiar")
    ask = next(d["ask"] for d in said if "ask" in d)
    assert ask["kind"] == "permiso" and ask["args"]["reemplazar"] == "900" and not ask["once"]
    assert "850" in (place / "nota.txt").read_text(encoding="utf-8") and next(d for d in said if "result" in d)["result"]["error"] == "No autorizada"
    # «Siempre» vale para las siguientes de la misma tarea, y deja de valer al cambiar lo que puede hacer.
    back = use("editar_archivo", archivo="nota.txt", buscar="900", reemplazar="950")
    run(client, Model([change("900")], [back], [dict(text="Hecho")]), monkeypatch, place, answers=["siempre"], can="cambiar")
    assert "950" in (place / "nota.txt").read_text(encoding="utf-8")
    again = use("editar_archivo", archivo="nota.txt", buscar="950", reemplazar="1")
    run(client, Model([again], [dict(text="Bien")]), monkeypatch, place, answers=["no"], can="todo")
    # Un programa se pregunta cada vez, aunque alguien responda «siempre».
    code = lambda: use("ejecutar_python", codigo="print(6 * 7)")  # noqa: E731
    said = run(client, Model([code()], [code()], [dict(text="42")]), monkeypatch, place, answers=["siempre", "si"], can="todo")
    assert [d["result"]["error"] for d in said if "result" in d] == ["No autorizada", None] and "42" in [d for d in said if "result" in d][1]["result"]["result"]


def test_what_is_asked_is_shown_as_it_is(client, monkeypatch, place):  # noqa: F811
    said = run(client, Model([use("ejecutar_comando", orden="echo hola\x1b[2K\u202e" + "x" * 9000)], [dict(text="Vale")]), monkeypatch, place, answers=["no"], can="todo")
    shown = next(d["ask"] for d in said if "ask" in d)["args"]["orden"]
    assert "\x1b" not in shown and "\u202e" not in shown and len(shown) > 9000  # entera y sin disfraces


def test_the_agent_can_ask_the_user(client, monkeypatch, place):  # noqa: F811
    model = Model([use("preguntar_al_usuario", pregunta="¿De qué año?")], [dict(text="De 2026")])
    said = run(client, model, monkeypatch, place, answers=["2026"])
    assert next(d["ask"] for d in said if "ask" in d) == dict(kind="pregunta", text="¿De qué año?", n=1) and model.asked[1][0][-1]["content"] == "2026"


def test_a_task_can_be_stopped_and_continued(client, monkeypatch, place):  # noqa: F811
    model = Model([use("borrar_archivo", archivo="nota.txt")])
    monkeypatch.setattr(client.app, "load", lambda *_: model)
    body = dict(id=NAME, task="Borra la nota", model="m", folder=str(place), can="cambiar")
    said = []
    for line in client.events("/api/agente", body):
        said.append(json.loads(line))
        if "ask" in said[-1]:
            assert client("/api/estado")[1]["agent"]["waiting"] and client("/api/agente", dict(body, id="fedcba654321"))[0] == 400
            assert client("/api/chat", dict(model="m", messages=[dict(role="user", content="hola")]))[0] == 400
            assert client(f"/api/agentes/{NAME}", method="DELETE")[0] == 400
            client("/api/agente/parar", {})
    assert (place / "nota.txt").exists() and "Detenida" in said[-1]["end"]["note"] and said[-1]["end"]["error"] is None
    T.read_messages([*json.loads(client.app.agents.path(NAME).read_text(encoding="utf-8"))["messages"], dict(role="user", content="sigue")])
    model.turns = [[dict(text="Sigo")]]
    assert run(client, model, monkeypatch, place, "sigue")[-1]["end"]["saved"]


def test_closing_the_window_stops_the_task(client, monkeypatch, place):  # noqa: F811
    monkeypatch.setattr(client.app, "load", lambda *_: Model([use("borrar_archivo", archivo="nota.txt")]))
    with client.raw("/api/agente", dict(id=NAME, task="Borra", model="m", folder=str(place), can="cambiar")) as r:
        while b'"ask"' not in r.readline():
            pass
    until(lambda: client.app.agents.task is None, 20)
    assert (place / "nota.txt").exists()


def test_errors_do_not_leave_a_task_behind(client, monkeypatch, place):  # noqa: F811
    end = run(client, Model([dict(error="Falta memoria")]), monkeypatch, place)[-1]["end"]
    assert end == dict(note="", error="Falta memoria", saved=False) and client("/api/agentes")[1] == [] and client.app.agents.task is None
    good = dict(id=NAME, task="x", model="m", folder=str(place))
    for wrong in (dict(folder=""), dict(folder="no/existe"), dict(folder=place.anchor), dict(task=" "), dict(id="../x"), dict(can="todo!"), dict(effort="x")):
        assert client("/api/agente", {**good, **wrong})[0] == 400
    assert client("/api/agente/responder", dict(n=1, value="si"))[0] == 400


def test_a_full_memory_drops_old_results(client, monkeypatch, place):  # noqa: F811
    (place / "largo.txt").write_text("palabra " * 600, encoding="utf-8")
    read = lambda: [use("leer_archivo", archivo="largo.txt")]  # noqa: E731
    model = Model(read(), read(), read(), [dict(error="No cabe", full=True)], [dict(text="Listo")])
    said = run(client, model, monkeypatch, place)
    assert said[-1]["end"]["error"] is None and "recortado" in model.asked[-1][0][3]["content"]


def test_the_folder_window_is_only_for_windows(monkeypatch):
    if agents.os.name != "nt":
        with pytest.raises(ValueError):
            agents.pick()
    assert "TopMost" in agents.PICK and '"' not in agents.PICK
