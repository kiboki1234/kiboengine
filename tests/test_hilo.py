"""Conversaciones largas: se resumen, se encuentran y se borran."""

import json
import time

import pytest

from kiboengine.hilo import Hilo, compose, pieces, read_notes, recent, words

SAID = """**OBJETIVO** | Montar una tienda de café en Quito
- DECISIÓN | Usar PostgreSQL porque ya lo conocen
HECHO | servidor | dirección | 10.0.4.17
HECHO | presupuesto | máximo | 4.500 dólares
PENDIENTE | Pedir el certificado del dominio
Esto es un comentario que no sigue el formato"""


def talk_of(n):
    out = [dict(role="user", content="Hola, quiero montar una tienda de café en Quito. El servidor está en 10.0.4.17 y el presupuesto máximo es de 4.500 dólares.")]
    out.append(dict(role="assistant", content="De acuerdo. Usaremos PostgreSQL porque ya lo conocen. Falta pedir el certificado del dominio."))
    for i in range(n):
        out.append(dict(role="user", content=f"Pregunta {i} sobre los proveedores de la zona {i}"))
        out.append(dict(role="assistant", content=f"El proveedor de la zona {i} entrega los martes. Su código es ZX-{i}77."))
    return out


@pytest.fixture
def hilo(tmp_path):
    return Hilo(tmp_path / "memoria" / "hilo.sqlite")


def test_what_the_model_writes_becomes_a_graph(hilo):
    assert [k for k, _ in read_notes(SAID)] == ["OBJETIVO", "DECISION", "HECHO", "HECHO", "PENDIENTE"]
    old = talk_of(20)
    hilo.learn("charla01", old, 30, SAID)
    notes = hilo.notes("charla01")
    assert "servidor — dirección: 10.0.4.17" in notes and notes.startswith("Objetivo:") and "Pendiente:" in notes
    # Lo nuevo sobre lo mismo sustituye, lo repetido no se duplica y lo resuelto deja de estar pendiente.
    hilo.learn("charla01", old, 40, "HECHO | Servidor | Dirección | 10.0.9.99\nHECHO | presupuesto | máximo | 4.500 dólares\nRESUELTO | certificado del dominio")
    notes = hilo.notes("charla01")
    assert "10.0.9.99" in notes and "10.0.4.17" not in notes and notes.count("4.500") == 1 and "Pendiente" not in notes
    assert hilo.covered("charla01", old) == 40
    assert hilo.covered("otra0001", old) == 0
    hilo.learn("charla02", old, 10, "un texto libre, sin formato")
    assert "un texto libre" in hilo.notes("charla02")


def test_old_messages_are_found_exactly_and_fast(hilo):
    old = talk_of(400)
    hilo.learn("charla01", old, 700, SAID)
    found = hilo.search("charla01", "¿Cuál era el código del proveedor de la zona 123?")
    assert any("ZX-12377" in p["text"] for p in found)
    assert any("10.0.4.17" in p["text"] for p in hilo.search("charla01", "¿qué dirección tenía el servidor?"))
    assert hilo.search("charla01", "¿y eso por qué?") == [] and hilo.search("charla01", '"; DROP TABLE fact; --') == []
    assert sum(len(p["text"]) for p in hilo.search("charla01", "proveedor zona código martes")) <= 1800
    start = time.perf_counter()
    for _ in range(20):
        hilo.search("charla01", "código del proveedor de la zona 321")
    assert (time.perf_counter() - start) / 20 < 0.1
    view, notes = compose(hilo, "charla01", [*old[:700], dict(role="user", content="dame la dirección del servidor")], 700)
    assert len(view) == 1 and notes in view[0]["content"] and "copiados tal cual" in view[0]["content"]


def test_editing_the_past_starts_again_and_deleting_leaves_nothing(hilo):
    old = talk_of(5)
    hilo.learn("charla01", old, 8, SAID)
    hilo.learn("charla02", old, 8, SAID)
    changed = [dict(old[0], content="Otra cosa"), *old[1:]]
    assert hilo.covered("charla01", changed) == 0 and hilo.facts("charla01") == []
    fact = hilo.facts("charla02")[0]["id"]
    hilo.drop("charla01", fact)  # de otra conversación: no hace nada
    assert len(hilo.facts("charla02")) == 5
    hilo.drop("charla02", fact)
    assert len(hilo.facts("charla02")) == 4
    hilo.forget("charla02")
    data = b"".join(p.read_bytes() for p in hilo.path.parent.iterdir())
    assert b"PostgreSQL" not in data and b"10.0.4.17" not in data and b"postgresql" not in data


def test_pieces_and_recent_messages():
    text = "Una frase corta. " * 200 + "x" * 3000
    assert "".join(pieces(text)).replace(" ", "") == text.replace(" ", "") and max(map(len, pieces(text))) <= 700
    old = talk_of(10)
    first = recent(old, len, 300)
    assert old[first]["role"] == "user" and 0 < first < len(old)
    assert recent(old, len, 10) < len(old) and recent(old, len, 10**9) == 0
    assert words("¿Dónde está el servidor de Quito-2?") == ["servidor", "quito-2"]


class Tok:
    """Un token por palabra."""

    def __init__(self):
        self.known, self.back = {}, []

    def encode(self, text, **_):
        for w in text.split():
            if w not in self.known:
                self.known[w] = len(self.back)
                self.back.append(w)
        return type("E", (), dict(ids=[self.known[w] for w in text.split()]))

    def decode(self, ids, **_):
        return " ".join(self.back[i] for i in ids)

    def token_to_id(self, _):
        return None


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """SwarmChat con un modelo que responde lo que se le dice y cuenta su memoria."""
    from types import SimpleNamespace as N

    from kiboengine import dialog

    c = object.__new__(dialog.SwarmChat)
    model = N(context=900, pos=0, family=N(kind=1, opens=False), memo=None, gpu=None, progress=None)
    c.model, c.tok, c.root, c.harmony = model, Tok(), tmp_path, False
    c.told, c.heard, c.halted, c.asked = [], [], False, 0
    c.tell = lambda **d: c.told.append(d)
    c.hilo = Hilo(tmp_path / "hilo.sqlite")
    c.notes, c.covered, c.last, c.seen, c.request, c.effort = "", 0, None, None, [], "low"
    import threading

    c.using = threading.Lock()

    class Talk:
        stop = False

        def clear(self):
            model.pos = 0

        def restart(self, ids):
            self.clear()

        def ask(self, text, limit, pick=None, ids=None):
            whole = " ".join(m["content"] for m in c.request) if model.pos == 0 else text
            c.heard.append(whole)
            model.pos += len(whole.split())
            if model.pos >= model.context:
                raise ValueError("No cabe")
            say = SAID.replace("\n", "\n") if "OBJETIVO | qué" in text else "respuesta número cinco"
            c.asked += "OBJETIVO | qué" in text
            for line in say.split("\n"):
                for t in c.tok.encode(line.replace(" ", "\u00a0")).ids:
                    model.pos += 1
                    yield t

    c.talk, c.opening = Talk(), lambda _: []
    monkeypatch.setattr(dialog.Pieces, "add", lambda self, t: c.tok.back[t].replace("\u00a0", " ") + "\n")
    return c


def test_a_long_chat_goes_on_when_the_memory_fills(chat):
    history = []
    for i in range(60):
        history.append(dict(role="user", content=f"mensaje {i} clave K{i}K " + "relleno " * 30))
        said = "".join(p[1] for p in chat.answer(history, 64, "low", "charla01") if p)
        history.append(dict(role="assistant", content=said))
        if i % 2:
            chat.tidy(lambda: False)
    assert chat.asked >= 2 and 0 < chat.covered < len(history)
    assert chat.model.pos < chat.model.context
    # Lo primero ya no está en la memoria del modelo, pero al preguntar por ello vuelve.
    history.append(dict(role="user", content="¿qué decía la clave K3K del mensaje?"))
    list(chat.answer(history, 64, "low", "charla01"))
    assert "mensaje 3 clave K3K" in chat.heard[-1]
    assert "10.0.4.17" in " ".join(m["content"] for m in chat.request)


def test_reopening_a_chat_that_no_longer_fits(chat):
    history = [dict(role="system", content="Responde siempre en verso")]
    for i in range(30):
        history += [dict(role="user", content=f"dato {i} " + "relleno " * 40), dict(role="assistant", content="vale " * 20)]
    history.append(dict(role="user", content="sigamos"))
    out = [p for p in chat.answer(history, 64, "low", "charla09") if p]
    assert out and dict(ordering=True) in chat.told and chat.told[-1] == dict(ordering=False)
    assert chat.request[0] == history[0] and "Notas de la parte anterior" in chat.request[1]["content"]
    asked = chat.asked
    list(chat.answer([*history, dict(role="assistant", content="".join(p[1] for p in out)), dict(role="user", content="más")], 64, "low", "charla09"))
    assert chat.asked == asked  # lo resumido no se vuelve a resumir


def test_ordering_steps_aside_for_a_new_message(chat):
    history = [dict(role="user", content="relleno " * 600)]
    said = "".join(p[1] for p in chat.answer(history, 64, "low", "charla03") if p)
    history += [dict(role="assistant", content=said), dict(role="user", content="relleno " * 80)]
    list(chat.answer(history, 64, "low", "charla03"))
    chat.tidy(lambda: True)
    assert chat.hilo.covered("charla03", chat.last[0]) == 0 and chat.seen is None
    json.dumps(chat.told)


# Lo que escribió gpt-oss-20b de verdad: olvidó la fecha de entrega.
OSS = """OBJETIVO | ordenar entregas de 14 camiones
DECISION | usar PostgreSQL en 192.168.10.80
HECHO | servidor | 192.168.10.80
HECHO | número de camiones | 14
HECHO | capacidad camión 7 | 1.850 kg
HECHO | archivo pedidos | D:\\pedidos\\diario.csv
HECHO | horario | apertura 6:30, cierre 19:00
PENDIENTE | recibir clave API de mapas
RESUELTO | decisión de usar PostgreSQL"""
REAL = [
    ("Trabajo en Rutas del Sur, una empresa de reparto, y quiero ordenar las entregas de 14 camiones.", "Haría falta la lista de entregas y los horarios."),
    ("El camión 7 solo carga 1.850 kilos. Los pedidos salen del archivo D:\\pedidos\\diario.csv.", "Anotado."),
    ("Entonces PostgreSQL. El servidor es 192.168.10.45 y la entrega del proyecto es el 14 de marzo.", "Queda decidido PostgreSQL."),
    ("Cambiaron el servidor: ahora es 192.168.10.80. Falta la clave de la API de mapas, se la pedí a Julio.", "Actualizado."),
    ("El almacén abre a las 6:30.", "Lo añado."),
]


def test_a_date_the_model_forgot_is_not_lost(hilo):
    old = [dict(role=r, content=t) for pair in REAL for r, t in zip(("user", "assistant"), pair, strict=True)]
    hilo.learn("charla01", old, len(old), OSS)
    notes = hilo.notes("charla01")
    assert "14 de marzo" in notes and "clave API de mapas" in notes
    assert "Datos:" in notes and "servidor: 192.168.10.80" in notes
    assert "192.168.10.45" not in notes  # la dirección antigua no vuelve
    asked = "¿Cuál es la fecha de entrega, a qué hora abre el almacén y de qué archivo salen los pedidos?"
    text = " ".join(p["text"] for p in hilo.search("charla01", asked))
    assert "14 de marzo" in text and "6:30" in text and "diario.csv" in text
    hilo.learn("charla01", old, len(old), "HECHO | servidor | 192.168.10.99\nHECHO | servidor | lo administra Julio")
    facts = [f["value"] for f in hilo.facts("charla01") if f["subject"] == "servidor"]
    assert facts == ["192.168.10.99", "lo administra Julio"]
