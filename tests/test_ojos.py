"""Gemma 4 lee las imágenes con el motor propio: mismas puntuaciones que transformers, y sin mezclar unas con otras."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")
torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

import tiny_gemma  # noqa: E402
from test_gemma import fake  # noqa: E402, F401

from kiboengine import general, mirar  # noqa: E402
from kiboengine.dialog import SwarmChat  # noqa: E402
from kiboengine.gemma import SIGHT, spans  # noqa: E402
from kiboengine.gemma_vision import GemmaVision, shape  # noqa: E402
from kiboengine.swarm import open_model  # noqa: E402

R = np.random.default_rng(3)
IDS = R.integers(3, 320, 150).tolist()
BLOCKS = [(10, 28), (60, 79)]
CELLS = [R.normal(0, 1, (b - a, 256)).astype(np.float32) for a, b in BLOCKS]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ojos")
    model = tiny_gemma.reference(tiny_gemma.write(folder))
    return folder, model, tiny_gemma.talking(folder)


def shown(m):
    ids = list(IDS)
    for (a, b), x in zip(BLOCKS, CELLS, strict=True):
        ids[a:b] = m.show(hashlib.sha256(x.tobytes()).digest(), x)
    return ids


@pytest.mark.parametrize("chunk", [None, 20, 64])
def test_same_scores_as_transformers(tiny, chunk):
    folder, model, _ = tiny
    n = len(IDS)
    x = model.model.embed_tokens(torch.tensor([IDS])).detach().clone()
    q, k = torch.arange(n)[:, None], torch.arange(n)[None]
    full = k <= q
    near = full & (k > q - 24)
    for (a, b), cells in zip(BLOCKS, CELLS, strict=True):
        x[0, a:b] = torch.tensor(cells)
        near[a:b, a:b] = True  # solo en las capas de ventana corta
    mask = {n: torch.where(m, 0.0, torch.finfo(torch.float32).min)[None, None] for n, m in (("full_attention", full), ("sliding_attention", near))}
    with torch.no_grad():
        want = model(inputs_embeds=x, attention_mask=mask, use_cache=False).logits[0].numpy()[119:]
    with open_model(folder, context=256, cache_mib=0, threads=3, look=1) as m:
        ids = shown(m)
        assert spans(ids) == BLOCKS and min(ids[10:28]) >= SIGHT
        got = np.stack([m.prefill(ids[:120], m.forward, chunk), *(m.forward([t]) for t in ids[120:])])
    assert np.abs(got[0] - want[0]).max() < 1e-4 * np.abs(want).max()
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max() and (got.argmax(-1) == want.argmax(-1)).all()


def test_what_was_read_is_not_mixed(tiny, tmp_path):
    """Lo guardado en el disco distingue dos imágenes con el mismo texto."""
    import time

    long = [*IDS, *IDS, *IDS]
    out = []
    for memo in (None, tmp_path, tmp_path):
        with open_model(tiny[0], context=512, cache_mib=0, threads=3, look=1, memo=memo) as m:
            for cells in CELLS:
                m.reset()
                ids = list(long)
                ids[250 : 250 + len(cells)] = m.show(hashlib.sha256(cells.tobytes()).digest(), cells)  # a caballo entre dos tramos
                out.append((m.prefill(ids, m.forward).tobytes(), m.recalled))
                time.sleep(0.5)
    assert out[0][0] == out[2][0] == out[4][0] != out[1][0] == out[3][0] == out[5][0]
    assert not out[2][1] and out[4][1] >= 256 and out[5][1] >= 256


def test_the_card_makes_room_and_takes_it_back(tiny, fake):  # noqa: F811
    import ctypes

    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tiny[0], context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        ids, slots, reserve = shown(m), m.card.slots, m.card.reserve
        want = m.prefill(ids[:120], m.forward)
        for t in ids[120:]:
            m.forward([t])
        assert slots and m.card.items
        m.card.lend(m.card.spare() + 3 * m.expert_bytes)
        assert m.card.slots == slots - m.card.lent < slots and m.card.slots == len(m.card.items) + len(m.card.free)
        m.reset()
        assert np.abs(m.prefill(ids[:120], m.forward) - want).max() < 1e-4 * np.abs(want).max()
        m.card.lend(0)
        assert m.card.reserve == reserve and m.card.slots >= slots - 1 and not m.card.loan


def test_it_sees_the_same_as_transformers(tiny, fake):  # noqa: F811
    """En el procesador y en la tarjeta. Si la tarjeta falla a medias, lo termina el procesador."""
    import ctypes

    folder, _, look = tiny
    photo = Image.fromarray(R.integers(0, 256, (480, 384, 3), np.uint8))
    want = look(photo)
    with open_model(folder, context=256, cache_mib=0, threads=3) as m:
        eyes = GemmaVision(m, mirar.own(folder))
        got = eyes.look(photo)
        assert got.shape == want.shape == (80, 256) and np.abs(got - want).max() < 1e-4 * np.abs(want).max()
        eyes.close()
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(folder, context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        eyes, reserve = GemmaVision(m, mirar.own(folder)), m.card.reserve
        assert np.abs(eyes.look(photo) - want).max() < 1e-4 * np.abs(want).max() and eyes.bench and m.card.loan == eyes.bench.size
        desk = m.card.crew.desk_bytes
        for size in ((336, 480), (48, 48), (960, 624)):  # y con la mesa pequeña, por tandas
            small, seen = Image.fromarray(R.integers(0, 256, (size[1], size[0], 3), np.uint8)), []
            for room in (desk, 1024 + 100 * 9800, 0):
                eyes.rest()
                eyes.error, m.card.crew.desk_bytes = "", room
                seen.append(eyes.look(small))
                assert bool(eyes.bench) == bool(room) and all(np.abs(x - seen[0]).max() < 1e-4 * np.abs(seen[0]).max() for x in seen)
        eyes.error, m.card.crew.desk_bytes = "", desk
        eyes.look(small)
        used = eyes.bench
        assert used.size < 2**20 * 40 and np.abs(eyes.look(photo) - want).max() < 1e-4 * np.abs(want).max() and eyes.bench is used
        eyes.rest()
        assert not eyes.bench and not m.card.loan and m.card.reserve == reserve
        fake[0].fake_set(7, ctypes.c_double(0))
        assert eyes.look(photo).tobytes() == got.tobytes() and eyes.error and not eyes.bench
        eyes.close()


@pytest.mark.parametrize("size, cells", [((376, 184), 72), ((900, 1200), 266), ((48, 48), 81), ((9000, 60), None), ((60, 9000), None), ((1600, 1600), None)])
def test_sizes(size, cells):
    w, h = shape(*size, 48)
    assert w % 48 == h % 48 == 0 and 0 < w * h // 48**2 <= 280 and (cells is None or w * h // 48**2 == cells)


@pytest.mark.parametrize("at", [1, 63, 64, 100, 128, 139])
def test_it_keeps_what_two_conversations_share(tiny, at):
    """Al empezar otra conversación con las mismas instrucciones solo se lee lo que cambia, y sale lo mismo."""
    from kiboengine.swarm_chat import Conversation

    a, b = R.integers(5, 320, 140).tolist(), R.integers(5, 320, 200).tolist()
    b[:at], b[at] = a[:at], a[at] % 300 + 6
    with open_model(tiny[0], context=512, cache_mib=0, threads=3, look=1) as m:
        want = m.prefill(b, m.forward)
        m.reset()
        talk = Conversation(m, None, None, ())
        list(talk.ask("", 9, ids=a))
        rest = talk.restart(b)
        assert len(rest) == 200 - at // 64 * 64 and m.pos == len(talk.tokens) == at // 64 * 64
        assert m.prefill(rest, m.forward).tobytes() == want.tobytes()


def test_what_no_longer_fits_the_window_is_read_again(tiny):
    with open_model(tiny[0], context=256, cache_mib=0, threads=3, look=1) as m:
        m.prefill(IDS, m.forward)
        assert not m.rewind(151) and not m.rewind(0) and m.pos == 150
        m.memory[0].base = 80  # como tras una conversación larga
        assert not m.rewind(100) and m.pos == 150 and m.rewind(128) and m.pos == 128


def test_the_card_follows_the_change(tiny, fake):  # noqa: F811
    import ctypes

    out = []
    for before in (False, True):
        fake[0].fake_set(-1, ctypes.c_double(0))
        with open_model(tiny[0], context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
            a, b = IDS, [*IDS[:64], *IDS[70:120]]
            if before:
                m.prefill(a, m.forward)
                for t in a[:60]:
                    m.forward([t])
                assert m.card.done == 210 and m.rewind(64)
            out.append(np.stack([m.prefill(b[64 * before :], m.forward), *(m.forward([t]) for t in a[:30])]))
            assert m.card, m.gpu_error
    assert np.abs(out[0] - out[1]).max() < 1e-3 * np.abs(out[0]).max()


@pytest.fixture
def looks(monkeypatch):
    seen, look = [], GemmaVision.look
    monkeypatch.setattr(GemmaVision, "look", lambda self, image: (seen.append(image.size), look(self, image))[1])
    return seen


def colour(red):
    return mirar.picture(Image.new("RGB", (336, 480), (red, 0, 0)))  # 70 casillas


def say(chat, *messages, limit=6):
    parts = [p for p in chat.answer(list(messages), limit, "low") if p]
    return "".join(x for _, x in parts)


def test_a_conversation_with_pictures(tiny, looks, monkeypatch):
    told = []
    chat = SwarmChat(tiny[0], 512, lambda **k: told.append(k))
    try:
        ask = dict(role="user", content="mira")
        plain = say(chat, ask)
        assert not looks
        a, b = (dict(ask, images=[colour(r)]) for r in (10, 200))
        first, second = say(chat, a), say(chat, b)
        assert dict(eyes=True) in told and len(looks) == 2
        assert say(chat, a) == first and say(chat, ask) == plain
        # Las casillas están en su sitio, entre las dos marcas.
        reads, run = [], chat.model.run
        monkeypatch.setattr(chat.model, "run", lambda t: (reads.append(list(t)), run(t))[1])
        assert say(chat, b) == second
        (i, j), = spans(reads[0])
        assert j - i == 70 and reads[0][i - 1] == 5 and reads[0][j] == 6
        # El turno siguiente solo lee lo nuevo, si la respuesta terminó.
        chat.talk.stops = set(range(320))
        said = say(chat, b)
        reads.clear()
        say(chat, b, dict(role="assistant", content=said), dict(role="user", content="y ahora", images=[colour(10)]))
        assert len(reads[0]) < 120 and len(spans(reads[0])) == 1
        # Otra foto con las mismas instrucciones: no se vuelven a leer.
        rules = dict(role="system", content="Lee la etiqueta y responde solo con el precio. " * 2)
        chat.talk.clear()
        want = say(chat, rules, a)
        say(chat, rules, b)
        reads.clear()
        assert say(chat, rules, a) == want and len(reads[0]) < 160 and chat.model.pos > 180
        chat.sight.REST = -1
        chat.sight.idle()
    finally:
        chat.close()


def test_if_it_cannot_look_llama_does_everything(tiny, monkeypatch):
    class Other:
        process, setup = 1, {}

        def __init__(self, *_):
            pass

        def answer(self, messages, *_, **__):
            yield "text", "otro motor"

        def close(self):
            pass

    tries = []

    def broken(self, image):
        tries.append(1)
        raise OSError("disco")

    monkeypatch.setattr(GemmaVision, "look", broken)
    monkeypatch.setattr(general, "GeneralChat", Other)
    chat = mirar.Seeing(lambda: SwarmChat(tiny[0], 512, lambda **_: None), tiny[0], 512, lambda **_: None, "normal")
    ask = dict(role="user", content="mira", images=[colour(10)])
    assert say(chat, ask) == "otro motor" and say(chat, ask) == "otro motor" and len(tries) == 1 and chat.blind == "disco"
    assert say(chat, dict(role="user", content="hola")) != "otro motor"  # sin imágenes vuelve el propio
    chat.close()


def test_which_models_it_reads(tiny, tmp_path):
    assert mirar.own(tiny[0]).name == "model-mmproj.gguf" and mirar.own(tmp_path) is None
    for field, there in (("clip.projector_type", True), ("clip.vision.projector_type", True), ("otro", False)):
        folder = tmp_path / field
        folder.mkdir()
        tiny_gemma.write(folder)
        tiny_gemma.talking(folder, field=field)
        assert bool(mirar.own(folder)) == there
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="gpt_oss")))
    assert mirar.own(tmp_path) is None


def test_many_pictures_at_once(tiny, looks):
    """La misma respuesta que de una en una, y por la librería."""
    from kiboengine import Engine

    rules = "Lee la etiqueta y responde solo con el precio. " * 2
    photos = [Image.new("RGB", (336, 480), (r, 0, 0)) for r in (10, 90, 200)]
    with Engine(tiny[0], context=512) as engine:
        ask = lambda image: engine.chat([dict(role="system", content=rules), dict(role="user", content="mira")], images=[image], max_tokens=6)  # noqa: E731
        want = [ask(p).text for p in photos]
        for at_once in (1, 2, 4, None):
            got = list(engine.batch("mira", images=photos, system=rules, max_tokens=6, at_once=at_once))
            assert [a.text for a in got] == want and all(1 <= a.tokens <= 6 for a in got), at_once
        assert ask(photos[1]).text == want[1]  # después se conversa como siempre
        assert [str(a) for a in engine.batch(["hola", "mira"], max_tokens=4)] == [engine.chat(t, max_tokens=4).text for t in ("hola", "mira")]
        assert list(engine.batch([])) == []
        for wrong in (dict(at_once=0), dict(images=photos), dict(max_tokens=0), dict(effort="x")):
            with pytest.raises(ValueError):
                engine.batch(["a", "b"], **wrong)
        source = engine.batch("mira", images=photos, max_tokens=3, at_once=1)
        next(source)
        source.close()  # se puede dejar a medias
        assert engine.chat("hola", max_tokens=4).text is not None
