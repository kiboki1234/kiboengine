"""Gemma 4 en GGUF: mismas puntuaciones que transformers, con el disco, la caché y la GPU de por medio."""

import copy
import ctypes
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from conftest import FMA

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")
torch = pytest.importorskip("torch")

import tiny_gemma  # noqa: E402

from kiboengine import swarm  # noqa: E402
from kiboengine.core.native import native  # noqa: E402
from kiboengine.run import inspect  # noqa: E402
from kiboengine.swarm import open_model, weight_sizes  # noqa: E402

IDS = np.random.default_rng(1).integers(3, 320, 70).tolist()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("gemma")
    return folder, tiny_gemma.reference(tiny_gemma.write(folder))


def play(m):
    return np.stack([m.forward(IDS[:40]), *(m.forward([t]) for t in IDS[40:])])


def test_same_scores_as_transformers(tiny):
    folder, model = tiny
    with torch.no_grad():
        expected = model(input_ids=torch.tensor([IDS]), use_cache=False).logits[0].numpy()[39:]
    with open_model(folder, context=128, cache_mib=0, threads=2, look=1) as m:
        got = play(m)
        assert m.cache.misses > 0 and not m.cache.busy
    # El primero sale en FP32. Los demás llevan la entrada en enteros de 16 bits: mucho más cerca que en BF16.
    assert np.abs(got[0] - expected[0]).max() < 5e-5 * np.abs(expected).max()
    with torch.no_grad():
        rough = copy.deepcopy(model).to(torch.bfloat16)(input_ids=torch.tensor([IDS]), use_cache=False).logits[0].float().numpy()[39:]
    assert np.abs(got - expected).mean() < np.abs(rough - expected).mean() / 20
    assert (got.argmax(-1) == expected.argmax(-1)).all()


def test_gpu_gives_the_same_bits(tiny, tmp_path, monkeypatch):
    fake = tmp_path / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(fake), str(Path(__file__).with_name("fake_cuda.c"))], check=True)
    out = []
    monkeypatch.setattr(swarm, "Gpu", partial(swarm.Gpu, library=str(fake)))
    for keep in (0, 50):
        with open_model(tiny[0], context=128, cache_mib=0, threads=2, gpu_mib=2) as m:
            m.gpu.free = m.gpu.free[:keep]
            out.append(play(m))
            assert m.gpu_error is None and (keep == 0 or m.gpu_hits > 0)
    assert out[0].tobytes() == out[1].tobytes()


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    out = tmp_path_factory.mktemp("cuda") / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(out), str(Path(__file__).with_name("fake_cuda.c"))], check=True)
    return ctypes.CDLL(str(out)), str(out)


def test_card_holds_the_fixed_part(tiny, fake):
    """Atención, parte densa y puntuaciones en la tarjeta: lo mismo que en FP32, con textos intercalados y al fallar."""
    folder, model = tiny
    more = [*IDS, *np.random.default_rng(2).integers(3, 320, 90).tolist()]
    with torch.no_grad():
        expected = model(input_ids=torch.tensor([more]), use_cache=False).logits[0].numpy()

    def talk(m):
        out = [m.forward(more[:20]), *(m.forward([t]) for t in more[20:70]), m.forward(more[70:110]), *(m.forward([t]) for t in more[110:])]
        return np.stack(out), [19, *range(20, 70), *range(109, 160)]

    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(folder, context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        assert m.card and m.card.slots, m.gpu_error
        got, at = talk(m)
        assert m.card and np.abs(got - expected[at]).mean() < 2e-4 * np.abs(expected).max()
        m.reset()
        assert talk(m)[0].tobytes() == got.tobytes()
        limit = m.card.done
        assert "experto" in m.card.profile(1)
        assert m.card.hits > 100 and m.card.copies > 0  # parte de los expertos salieron de la tarjeta
    fake[0].fake_set(-1, ctypes.c_double(0))
    # Da igual dónde se calcule cada experto: los bits son los mismos.
    with open_model(folder, context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        m.card.slots, m.card.free = 0, []
        assert talk(m)[0].tobytes() == got.tobytes() and not m.card.hits
    fake[0].fake_set(-1, ctypes.c_double(0))
    before = fake[0].fake_vigils()
    with open_model(folder, context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1], awake=True) as m:
        assert talk(m)[0].tobytes() == got.tobytes() and fake[0].fake_vigils() > before
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(folder, context=256, cache_mib=0, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        m.card.free = m.card.free[:5]
        assert talk(m)[0].tobytes() == got.tobytes() and m.card.hits
    for fail in (0, 5, 60, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 2000):
        fake[0].fake_set(-1, ctypes.c_double(0))
        with open_model(folder, context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
            fake[0].fake_set(fail, ctypes.c_double(0))
            got, at = talk(m)
            assert m.card is None and "999" in m.gpu_error
            assert np.abs(got - expected[at]).mean() < 2e-4 * np.abs(expected).max()
    fake[0].fake_set(-1, ctypes.c_double(0))
    assert limit == 160


def test_card_grows_with_the_conversation(tiny, fake, monkeypatch):
    """La memoria de la conversación empieza corta en la tarjeta, crece quitando expertos y encoge en la siguiente."""
    from kiboengine.gemma_gpu import Card

    folder, model = tiny
    words = np.random.default_rng(6).integers(3, 320, 200).tolist()

    def talk(m, sizes):
        out = [m.forward(words[:20])]
        for i, t in enumerate(words[20:], 20):
            out.append(m.forward(words[i : i + 1]))
            wide = [r for r, w in zip(m.card.ring, m.window, strict=True) if not w]
            sizes.append((wide[0], len(m.card.items) + len(m.card.free)))
            assert m.card.slots == sizes[-1][1] and m.card.here.sum() == len(m.card.items)
        return np.stack(out).tobytes()

    fake[0].fake_set(-1, ctypes.c_double(0))
    options = dict(context=256, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1])
    with open_model(folder, **options) as m:
        whole = talk(m, [])
        assert not m.card.crew or isinstance(m.table.data, np.memmap)  # la copia de la RAM sobraba
    fake[0].fake_set(-1, ctypes.c_double(0))
    monkeypatch.setattr(Card, "START", 32)
    with open_model(folder, **options) as m:
        assert m.card, m.gpu_error
        sizes = []
        assert talk(m, sizes) == whole
        assert [s for s in dict.fromkeys(r for r, _ in sizes)] == [32, 64, 128, 256] and sizes[-1][1] < sizes[0][1]
        m.reset()
        again = []
        assert talk(m, again) == whole and again[0] == sizes[0]
        # Sin sitio para crecer ni expertos que quitar, sigue la CPU.
        m.reset()
        m.forward(words[:1])
        while m.card.yield_slot():
            pass
        fake[0].fake_full()
        for t in words[1:60]:
            m.forward([t])
        assert m.card is None and "cuMemAlloc" in m.gpu_error
        with torch.no_grad():
            expected = model(input_ids=torch.tensor([words[:61]]), use_cache=False).logits[0, -1].numpy()
        assert np.abs(m.forward(words[60:61]) - expected).mean() < 2e-4 * np.abs(expected).max()
        assert not isinstance(m.table.data, np.memmap)  # la parte fija volvió a la RAM


def test_card_keeps_its_places_when_ram_is_short(tmp_path, fake, monkeypatch):
    """Al hacer sitio en la RAM no se echa lo que esta capa necesita, y ningún experto ocupa dos sitios."""
    c = tiny_gemma.config()
    c.update(num_hidden_layers=8, layer_types=c["layer_types"] * 2, num_experts=48, top_k_experts=8)
    monkeypatch.setattr(tiny_gemma, "config", lambda: c)
    tiny_gemma.write(tmp_path)
    r = np.random.default_rng(0)
    some = r.integers(3, 320, 12)
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tmp_path, context=512, cache_mib=2, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        m.card.free, m.card.slots = m.card.free[:40], 40
        m.most = m.cache.limit
        for _ in range(2):
            m.forward(r.integers(3, 320, 100).tolist())
            hits = m.card.hits
            for t in r.choice(some, 40).tolist():
                m.forward([t])
                assert len(m.card.items) + len(m.card.free) == 40
                assert not set(m.cache.items) & set(m.card.items) and not m.cache.busy
            assert m.card.hits - hits > 40 * 3


def test_formats_match_the_reference():
    from gguf import GGMLQuantizationType as T
    from gguf.quants import dequantize, quantize

    lib, r = native(), np.random.default_rng(0)
    q = np.ascontiguousarray(quantize(r.standard_normal((37, 512)).astype(np.float32), T.Q4_0))
    s = r.integers(0, 256, (37, 420), np.uint8)
    s[:, [208, 209, 418, 419]] = np.frombuffer(np.float16([1e-3, -2e-3]).tobytes(), np.uint8)
    for data, kind, product in ((q, T.Q4_0, lib.kibo_q4), (s, T.Q6_K, lib.kibo_q6)):
        plain = dequantize(data, kind).astype(np.float64)
        for n in (1, 5):
            x, y = r.standard_normal((n, 512)).astype(np.float32), np.empty((n, 37), np.float32)
            product(x.ctypes.data, n, data.ctypes.data, 37, 512, y.ctypes.data)
            exact = x @ plain.T
            assert np.abs(y - exact).max() < 2e-6 * np.abs(exact).max()


def test_plan_and_damaged_files(tiny, tmp_path):
    (tiny[0] / "tokenizer.json").touch()
    plan = inspect(tiny[0])
    assert plan["mode"] == "enjambre" and "12 expertos" in plan["reason"]
    total, shared = weight_sizes(tiny[0])
    assert 0 < shared < total
    data = (tiny[0] / "model-q4_0.gguf").read_bytes()
    (tmp_path / "config.json").write_text((tiny[0] / "config.json").read_text())
    for bad in (data[: len(data) // 2], b"GGUF" + b"\xff" * 64, b"nada", data[:2000]):
        (tmp_path / "x.gguf").write_bytes(bad)
        with pytest.raises((ValueError, OverflowError)):
            open_model(tmp_path, context=32)


def test_failed_read_is_reported_and_recovers(tiny):
    with open_model(tiny[0], context=128, cache_mib=0, threads=2, look=1) as m:
        expected = play(m)
    for after in range(1, 40, 4):
        with open_model(tiny[0], context=128, cache_mib=0, threads=2, look=0, ahead=0) as m:
            first = m.forward(IDS[:40])
            m.lib.kibo_fail(m.engine[1], after)
            try:  # o se vuelve a leer sin que se note, o se avisa y se puede seguir
                got = np.stack([first, *(m.forward([t]) for t in IDS[40:])])
            except IOError:
                m.reset()
                got = play(m)
            assert not m.cache.busy
            assert got.tobytes() == expected.tobytes()


def test_card_reads_long_texts_with_the_same_bits(tiny, fake, monkeypatch):
    from kiboengine import reading

    monkeypatch.setattr(reading, "FEWEST", 1)
    text = np.random.default_rng(5).integers(3, 320, 460).tolist()
    fake[0].fake_set(-1, ctypes.c_double(0))
    with open_model(tiny[0], context=512, cache_mib=1, threads=2, look=1, gpu_mib=0) as m:
        want = m.run(text).tobytes()
        memory = [x.keys[:, : 100 - x.base].tobytes() for x in m.memory]
        m.reset()
        assert m.run(text[:320]) is not None and m.run(text[320:]).tobytes() == want
    with open_model(tiny[0], context=512, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
        assert m.card.crew and m.run(text).tobytes() == want, m.gpu_error
        assert m.gpu_seconds > 0 and [x.keys[:, : 100 - x.base].tobytes() for x in m.memory] == memory
        for t in text[:40]:
            m.forward([t]) if m.pos < 512 else None
        m.reset()
        assert m.run(text).tobytes() == want and m.card and not m.cache.busy
    for fail in (3, 40, 100):
        fake[0].fake_set(-1, ctypes.c_double(0))
        with open_model(tiny[0], context=512, cache_mib=1, threads=2, look=1, gpu_mib=None, library=fake[1]) as m:
            fake[0].fake_set(fail, ctypes.c_double(0))
            assert m.run(text).tobytes() == want and m.card is None and not m.cache.busy
    fake[0].fake_set(-1, ctypes.c_double(0))
