"""Varias conversaciones a la vez dan lo mismo que una detrás de otra."""

import ctypes

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")

import test_swarm  # noqa: E402
import tiny_hybrid  # noqa: E402
from test_gemma import fake  # noqa: E402, F401
from test_ojos import tiny as gemma  # noqa: E402, F401

from kiboengine import juntas  # noqa: E402
from kiboengine.swarm import Lost, open_model  # noqa: E402

R = np.random.default_rng(12)
RULES = R.integers(9, 290, 70).tolist()
PROMPTS = [RULES + R.integers(9, 290, n).tolist() for n in (31, 8, 50, 1)]


@pytest.fixture(scope="module", params=["qwen", "gemma"])
def root(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("juntas")
    if request.param == "qwen":
        tiny_hybrid.write(folder)
        return folder
    return request.getfixturevalue("gemma")[0]


def alone(m, prompt, n):
    """El estado tras leer y tras escribir ``n`` palabras fijas, en una conversación normal."""
    m.reset()
    return np.stack([m.prefill(prompt, m.run)[0], *(m.run([t])[0] for t in RULES[:n])])


@pytest.mark.parametrize("card", [False, True])
def test_each_one_gets_what_it_would_alone(root, fake, card):  # noqa: F811
    fake[0].fake_set(-1, ctypes.c_double(0))
    options = dict(gpu_mib=None, library=fake[1], cache_mib=20) if card else dict(cache_mib=0)
    with open_model(root, context=300, threads=3, look=1, ahead=0, reserve_mib=0, **options) as m:
        want = [alone(m, p, 5) for p in PROMPTS]
        assert bool(m.card) == card
        m.reset()
        slots = m.card.slots if card else 0
        for same in (0, juntas.shared(PROMPTS)):
            base = m.lane()
            if same:
                juntas.read(m, [(base, RULES[:same])])
            lanes = [m.lane(base if same else None) for _ in PROMPTS]
            got = [juntas.read(m, [(o, p[same:]) for o, p in zip(lanes, PROMPTS, strict=True)])]
            got += [m.together([(o, [t]) for o in lanes]) for t in RULES[:5]]
            for i, w in enumerate(want):
                assert np.abs(np.stack([g[i] for g in got]) - w).max() < 2e-3 * np.abs(w).max(), (same, i)
            m.let_go([base, *lanes])
        assert m.pos == 0 and not m.lanes and juntas.shared(PROMPTS) == 70
        if card:
            assert m.card and not m.card.loan and m.card.slots >= slots - 32
        after = alone(m, PROMPTS[0], 5)  # la conversación normal sigue igual
        assert np.abs(after - want[0]).max() < 2e-3 * np.abs(want[0]).max()


def test_the_words_are_the_same(root):
    with open_model(root, context=300, threads=3, look=1, cache_mib=0, reserve_mib=0) as m:
        want = []
        for p in PROMPTS:
            m.reset()
            want.append(list(m.generate(p, 9, {want[0][3]} if want else ())))
        m.reset()
        stop = {want[0][3]}
        want[0] = want[0][: want[0].index(want[0][3]) + 1]
        assert juntas.answer(m, PROMPTS, 9, stop) == want
        assert juntas.answer(m, PROMPTS, 9, stop, [lambda y: y.argmax()] * 4) == want
        assert juntas.answer(m, PROMPTS[:1], 9, stop) == want[:1] and 1 <= juntas.how_many(m, 100) <= juntas.MOST
        with pytest.raises(ValueError):
            juntas.answer(m, [RULES * 5, RULES], 9, stop)
        assert not m.lanes and m.pos == 0


def test_the_words_are_the_same_with_the_card(root, fake):  # noqa: F811
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(root, context=300, threads=3, look=1, ahead=0, reserve_mib=0, gpu_mib=None, library=fake[1], cache_mib=20) as m:
        want = []
        for p in PROMPTS:
            m.reset()
            want.append(list(m.generate(p, 9)))
        m.reset()
        for _ in range(2):
            assert juntas.answer(m, PROMPTS, 9, ()) == want and m.card
        assert list(m.generate(PROMPTS[1], 9)) == want[1]


def test_if_the_card_fails_it_says_so_and_can_be_repeated(tmp_path_factory, fake):  # noqa: F811
    folder = tmp_path_factory.mktemp("falla")
    tiny_hybrid.write(folder)
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(folder, context=300, threads=2, look=1, reserve_mib=0, ahead=0, gpu_mib=None, library=fake[1], cache_mib=20) as m:
        want = juntas.answer(m, PROMPTS, 6, ())
        fake[0].fake_set(300, ctypes.c_double(0))
        with pytest.raises(Lost):
            juntas.answer(m, PROMPTS, 60, ())
        m.reset()
        assert juntas.answer(m, PROMPTS, 6, ()) == want


def test_a_picture_is_not_shared_by_halves():
    from kiboengine.sights import SIGHT

    cells = [SIGHT + i for i in range(30)]
    a, b = [1] * 20 + cells + [2, 3], [1] * 20 + cells[:15] + [9] * 5
    assert juntas.shared([a, b]) == 20 and juntas.shared([a, [*a[:-1], 7]]) == 51 and juntas.shared([a]) == 0


def test_gpt_oss(tmp_path):
    test_swarm.fixture(tmp_path)
    prompts = [[t % 128 for t in p] for p in PROMPTS]
    with open_model(tmp_path, context=200, threads=3, look=1, cache_mib=1, reserve_mib=0) as m:
        want = []
        for p in prompts:
            m.reset()
            want.append(list(m.generate(p, 8)))
        m.reset()
        assert juntas.answer(m, prompts, 8, ()) == want
