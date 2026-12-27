"""Lecturas guardadas: reutilizarlas da los mismos bits que leerlo todo, también con archivos dañados."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.5")

from kiboengine import memo
from kiboengine.swarm import open_model


def models(tmp_path_factory, name):
    folder = tmp_path_factory.mktemp(name)
    if name == "gemma":
        pytest.importorskip("gguf")
        import tiny_gemma

        tiny_gemma.write(folder)
        return folder, 460
    from test_swarm import fixture

    fixture(folder)
    return folder, 240


@pytest.mark.parametrize("name", ["oss", "gemma"])
def test_saved_reading_gives_the_same_bits(tmp_path_factory, tmp_path, monkeypatch, name):
    monkeypatch.setattr(memo, "STEP", 64)
    monkeypatch.setattr("kiboengine.swarm.STEP", 64)
    root, size = models(tmp_path_factory, name)
    words = json.loads((root / "config.json").read_text())
    words = (words.get("text_config") or words)["vocab_size"]
    text = np.random.default_rng(3).integers(3, words, size).tolist()
    half = 300 if name == "gemma" else 150
    other = [*text[:half], *text[:80]]  # el mismo principio y otro final
    limit = dict(context=512 if name == "gemma" else 256, cache_mib=1, threads=2)

    def ask(m, tokens, count=6):
        m.reset()
        out = [m.prefill(tokens, m.forward).tobytes()]
        return out + [m.forward([t]).tobytes() for t in range(5, 5 + count)]

    with open_model(root, **limit) as m:
        want = ask(m, text), ask(m, other)
        assert m.prefill([1, 2, 3], m.forward) is not None and m.recalled == 0
        m.reset()
        assert m.prefill(text, m.forward, 128).tobytes() == want[0][0]  # da igual cómo se parta
    folder = tmp_path / "lecturas"

    def wait(m, count):
        import time

        end = time.time() + 20
        while m.memo.saved < count and time.time() < end:
            time.sleep(0.01)
        assert m.memo.saved == count

    with open_model(root, memo=folder, **limit) as m:
        assert ask(m, text) == want[0] and m.recalled == 0
        wait(m, size // 64)
        assert ask(m, text) == want[0] and m.recalled == (size - 2) // 64 * 64
        assert ask(m, other) == want[1] and m.recalled == half // 64 * 64
        extra = len(other) // 64 - half // 64
        wait(m, size // 64 + extra)
    names = sorted(folder.glob("*.kv"))
    assert len(names) == size // 64 + extra and not list(folder.glob("*.tmp"))
    with open_model(root, memo=folder, **limit) as m:  # en otra sesión, y con un tramo dañado
        assert ask(m, text) == want[0] and m.recalled == (size - 2) // 64 * 64
        third = m.memo.path(m.memo.names(text)[2])
        data = bytearray(third.read_bytes())
        data[100] ^= 1
        third.write_bytes(data)
        assert ask(m, text) == want[0] and m.recalled == 2 * 64
        wait(m, 1)
        assert ask(m, text) == want[0] and m.recalled == (size - 2) // 64 * 64
        m.memo.limit = 5 * m.memo.size
        ask(m, text[::-1][:200])
        wait(m, 4)
        assert len(list(folder.glob("*.kv"))) <= 5  # lo más antiguo deja su sitio
    assert memo.usage(folder)[1] <= 5
    memo.clear(folder)
    assert memo.usage(folder) == (0, 0) and memo.allowed(folder)
    memo.allow(folder, False)
    assert not memo.allowed(folder)


def test_reused_blocks_are_never_shared():
    """Un bloque vuelve a usarse solo cuando ya nadie lo mira, ni siquiera a través de una vista."""
    from kiboengine.core.cache import Pool

    pool, rng, alive = Pool(2**24), np.random.default_rng(0), []
    for step in range(400):
        a = pool.take((int(rng.integers(300, 900)), 1024))
        a[:] = step
        alive.append((step, a if step % 3 else a.reshape(2, -1)[1:] if len(a) % 2 == 0 else a[5:9]))
        del a
        while len(alive) > 5:
            alive.pop(int(rng.integers(0, len(alive))))
        assert all((v == s).all() for s, v in alive)
    assert len(pool.blocks) < 40 and pool.held <= 2**24
    alive.clear()
    twice = []

    def grab(mark):
        for _ in range(200):
            a = pool.take((400, 1024))
            a[:] = mark
            twice.append(bool((a == mark).all()))

    import threading

    work = [threading.Thread(target=grab, args=(k,)) for k in range(4)]
    [t.start() for t in work], [t.join() for t in work]
    assert all(twice) and len(twice) == 800
    have = len(pool.blocks)
    first = pool.take(pool.blocks[0].shape)
    assert first.base is not None and len(pool.blocks) == have
