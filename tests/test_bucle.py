"""El bucle nativo toma las mismas decisiones que Python y devuelve las ranuras cuando se las piden."""

import ctypes

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")

import tiny_hybrid  # noqa: E402
from test_gemma import fake  # noqa: E402, F401
from test_ojos import tiny as gemma  # noqa: E402, F401

from kiboengine.bucle import library  # noqa: E402
from kiboengine.hybrid import Hybrid  # noqa: E402
from kiboengine.swarm import open_model  # noqa: E402

IDS = np.random.default_rng(8).integers(9, 290, 200).tolist()


@pytest.fixture(scope="module", params=["qwen", "gemma"])
def root(request, tmp_path_factory):
    if request.param == "gemma":
        return request.getfixturevalue("gemma")[0]
    folder = tmp_path_factory.mktemp("bucle")
    tiny_hybrid.write(folder)
    return folder


def write(m, native, n=60):
    """Lee y escribe con palabras fijas. Devuelve cada estado y si trabajó el bucle."""
    m.native = native
    m.prefill(IDS[:40], m.run)
    out = np.stack([m.run([t])[0] for t in IDS[40 : 40 + n]])
    return out, bool(m.loop and m.loop.held)


def test_the_library_is_there():
    assert library() is not None


@pytest.mark.parametrize("card", [False, True])
@pytest.mark.parametrize("cache", [0, 20])
def test_same_bits_and_same_books(root, fake, card, cache):  # noqa: F811
    seen = []
    for native in (False, True):
        fake[0].fake_set(-1, ctypes.c_double(0))
        options = dict(gpu_mib=None, library=fake[1]) if card else {}
        with open_model(root, context=300, threads=2, look=1, ahead=0, reserve_mib=0, cache_mib=cache, **options) as m:
            out, held = write(m, native)
            assert held == native
            c = m.cache  # al mirarla, vuelve a Python
            assert not (m.loop and m.loop.held) and not c.busy
            assert len(c.items) + len(c.free) + len(c.leaving) == c.made <= c.limit
            assert [tuple(k) for k in np.argwhere(c.items.here).tolist()] == sorted(c.items) and all(s.parts[0] is not None for s in c.items.values())
            more, other = write(m, not native, 20)  # se puede cambiar de uno a otro a mitad
            again, back = write(m, native, 20)
            assert other != native and back == native
            c = m.cache
            seen.append((out, more, again, m.score.sum() + m.use.sum(), c.hits + c.misses + (m.card.hits if card else 0)))
    for a, b in zip(*seen, strict=True):
        assert np.array_equal(a, b)


def test_a_small_memory_and_a_lost_card(root, fake):  # noqa: F811
    """La tarjeta falla mientras escribe, y otro programa pide RAM: el texto no cambia."""
    with open_model(root, context=300, threads=2, look=1, reserve_mib=0, cache_mib=20) as m:
        want = write(m, False)[0]
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(root, context=300, threads=2, look=1, reserve_mib=0, ahead=0, cache_mib=20, gpu_mib=None, library=fake[1]) as m:
        m.prefill(IDS[:40], m.run)
        out = []
        for i, t in enumerate(IDS[40:100]):
            if i == 10:
                m.cache.shrink(m.cache.minimum)
            if i == 20:
                fake[0].fake_set(1, ctypes.c_double(0))
            out.append(m.run([t])[0])
        assert m.card is None and m.loop.held
        assert np.abs(np.stack(out) - want).max() < 1e-3 * np.abs(want).max()


def test_a_failed_read_is_told_or_repeated(root):
    """Si falla la de un experto que hace falta, lo dice. Si era un pronóstico, se vuelve a leer y no se nota."""
    with open_model(root, context=300, threads=2, look=1, reserve_mib=0, cache_mib=0) as m:
        want, told = write(m, False, 12)[0], 0
        for after in range(1, 14):
            m.reset()
            m.native = True
            m.prefill(IDS[:40], m.run)
            m.lib.kibo_fail(m.engine[1], after)
            try:
                assert np.array_equal(np.stack([m.run([t])[0] for t in IDS[40:52]]), want)
            except IOError:
                told += 1
            m.lib.kibo_fail(m.engine[1], -1)
        assert told < 13
        m.reset()
        assert np.array_equal(write(m, True, 12)[0], want)


@pytest.mark.parametrize("card", [False, True])
def test_gemma_writes_the_whole_word_in_one_call(request, fake, card, monkeypatch):  # noqa: F811
    """También cuando la tarjeta falla en cualquier punto, con los bits de siempre."""
    folder = request.getfixturevalue("gemma")[0]
    fake[0].fake_set(-1, ctypes.c_double(0))
    options = dict(context=300, threads=2, look=1, reserve_mib=0, ahead=0, cache_mib=20, **(dict(gpu_mib=None, library=fake[1]) if card else {}))
    with open_model(folder, **options) as m:
        want = write(m, False)[0]
        m.reset()
        single, steps = m.step, []
        monkeypatch.setattr(m, "step", lambda l: (steps.append(l), single(l)))
        assert np.array_equal(write(m, True)[0], want) and not steps
        m.reset()
        m.cache.shrink(m.cache.minimum)
        assert np.array_equal(write(m, True)[0], want)
    lost = 0
    for after in range(0, 40, 3) if card else ():
        fake[0].fake_set(-1, ctypes.c_double(0))
        with open_model(folder, **options) as m:
            m.prefill(IDS[:40], m.run)
            out = [m.run([t])[0] for t in IDS[40:44]]
            fake[0].fake_set(after, ctypes.c_double(0))
            out += [m.run([t])[0] for t in IDS[44:54]]
            lost += m.card is None
            assert np.abs(np.stack(out) - want[:14]).max() < 1e-3 * np.abs(want).max()
    assert lost == (14 if card else 0)


def test_the_whole_word_goes_in_one_call(tmp_path, fake, monkeypatch):  # noqa: F811
    """Con la atención en la tarjeta, Python no interviene entre capas, salvo cuando no hay sitio para los expertos."""
    tiny_hybrid.write(tmp_path)
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tmp_path, context=300, threads=2, look=1, reserve_mib=0, ahead=0, cache_mib=20, gpu_mib=None, library=fake[1]) as m:
        want = write(m, False)[0]
        single, steps = m.step, []
        monkeypatch.setattr(m, "step", lambda l: (steps.append(l), single(l)))
        m.reset()
        assert np.array_equal(write(m, True)[0], want) and not steps
        lost = 0
    for after in range(0, 12):  # la tarjeta falla en cualquier punto de una palabra: se repite entera en la CPU
        fake[0].fake_set(-1, ctypes.c_double(0))
        with open_model(tmp_path, context=300, threads=2, look=1, reserve_mib=0, ahead=0, cache_mib=20, gpu_mib=None, library=fake[1]) as m:
            m.prefill(IDS[:40], m.run)
            out = [m.run([t])[0] for t in IDS[40:44]]
            fake[0].fake_set(after, ctypes.c_double(0))
            out += [m.run([t])[0] for t in IDS[44:50]]
            lost += m.card is None
            assert np.abs(np.stack(out) - want[:10]).max() < 1e-3 * np.abs(want).max()
    assert lost > 8


def test_the_last_word_is_chosen_in_the_card(tmp_path, fake, monkeypatch):  # noqa: F811
    """La tabla de palabras vive en la tarjeta, con los mismos bits. Si falla, vuelve a la RAM."""
    monkeypatch.setattr(Hybrid, "head_there", True)
    tiny_hybrid.write(tmp_path)
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tmp_path, context=300, threads=2, look=1, reserve_mib=0, cache_mib=20, gpu_mib=None, library=fake[1]) as m:
        assert m.card.says and m.head is None
        x = np.random.default_rng(3).standard_normal((1, m.h)).astype(np.float32)
        there = m.scores(x)
        m.lose_card("prueba")
        assert m.head is not None and np.array_equal(m.scores(x), there)
        m.reset()
        want = list(m.generate(IDS[:20], 12))
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tmp_path, context=300, threads=2, look=1, reserve_mib=0, cache_mib=20, gpu_mib=None, library=fake[1]) as m:
        m.prefill(IDS[:20], m.run)
        fake[0].fake_set(0, ctypes.c_double(0))  # falla justo al elegir
        x = m.run([3])
        m.scores(x)
        m.reset()
        assert m.card is None and list(m.generate(IDS[:20], 12)) == want
