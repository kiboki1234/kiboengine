"""Enjambre frente a la implementación de transformers con los mismos pesos MXFP4."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers", minversion="5.5")

from safetensors.torch import save_file

from kiboengine.swarm import Output, Swarm, native

IDS = [3, 17, 5, 99, 42, 8, 61, 7, 7, 23, 90, 12]


def fixture(root, seed=0):
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    torch.manual_seed(seed)
    cfg = tr.GptOssConfig(
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=12,
        num_experts_per_tok=3,
        vocab_size=128,
        sliding_window=5,
        layer_types=["sliding_attention", "full_attention"] * 2,
        max_position_embeddings=256,
    )
    model = tr.GptOssForCausalLM(cfg).eval()
    state = {k: (v * 4 if "proj.weight" in k or "router" in k else v).bfloat16() for k, v in model.state_dict().items()}
    packed = {k: v for k, v in state.items() if ".experts." not in k or k.endswith("_bias")}
    for k in list(state):
        if k.endswith(("gate_up_proj", "down_proj")):
            e, cols, rows = state[k].shape
            blocks = torch.randint(0, 256, (e, rows, cols // 32, 16), dtype=torch.uint8)
            scales = torch.randint(121, 126, (e, rows, cols // 32), dtype=torch.uint8)
            packed[k + "_blocks"], packed[k + "_scales"] = blocks, scales
            state[k] = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)
    root.mkdir(exist_ok=True)
    names = sorted(packed)
    half = len(names) // 2
    where = {}
    for i, group in enumerate((names[:half], names[half:])):
        save_file({k: packed[k].contiguous() for k in group}, str(root / f"part-{i}.safetensors"))
        where.update({k: f"part-{i}.safetensors" for k in group})
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=where)))
    (root / "config.json").write_text(json.dumps(cfg.to_dict()))
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.float()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("oss")
    return root, fixture(root)


def small(root, **kw):
    m = Swarm(root, **{**dict(context=64, cache_mib=1, threads=2, reserve_mib=0), **kw})
    return m


def test_logits_match_reference(pair):
    root, model = pair
    with torch.inference_mode(), small(root) as m:
        expected = model(torch.tensor([IDS])).logits[0].numpy()
        assert expected.std() > 0.01
        got = [m.forward([t]) for t in IDS]
        np.testing.assert_allclose(np.stack(got), expected, rtol=0, atol=3e-5 * np.abs(expected).max())
        m.reset()
        whole = m.forward(IDS)
        np.testing.assert_allclose(whole, expected[-1], rtol=0, atol=3e-5 * np.abs(expected).max())
        m.reset()
        m.forward(IDS[:5])
        np.testing.assert_allclose(m.forward(IDS[5:]), expected[-1], rtol=0, atol=3e-5 * np.abs(expected).max())


def test_long_generation_matches_reference(pair):
    root, model = pair
    with torch.inference_mode(), small(root) as m:
        seq = list(IDS)
        for _ in range(40):
            seq.append(int(model(torch.tensor([seq])).logits[0, -1].argmax()))
        assert list(m.generate(IDS, 40)) == seq[len(IDS) :]


def test_cache_and_threads_do_not_change_the_result(pair):
    root, _ = pair
    outputs = []
    for slots, threads, ahead in ((0, 1, 0), (0, 3, 3), (6, 2, 0), (20, 2, 6), (99, 4, 4)):
        with small(root, threads=threads, ahead=ahead) as m:
            m.cache.limit = max(m.cache.minimum, slots)
            first = m.forward(IDS)
            outputs.append((first, m.forward([4]), m.cache.hits, m.read_bytes))
            assert m.cache.made <= m.cache.limit and not m.cache.busy
            more = [m.forward([t]) for t in (9, 30, 77, 9)]
            outputs[-1] += (more,)
    for first, second, _, _, more in outputs[1:]:
        assert np.array_equal(first, outputs[0][0]) and np.array_equal(second, outputs[0][1])
        assert all(map(np.array_equal, more, outputs[0][4]))
    assert outputs[-1][2] > 0 and outputs[-1][3] < outputs[0][3]


def test_memory_pressure_sheds_cache_and_keeps_output(pair):
    root, _ = pair
    with small(root) as m:
        expected = list(m.generate(IDS, 10))
        assert m.cache.made > m.cache.minimum
        m.reset()
        m.reserve, m.checked = 2**60, 0
        assert list(m.generate(IDS, 10)) == expected
        assert m.cache.made <= m.cache.minimum + m.ahead


def test_failed_read_is_not_cached(pair):
    root, _ = pair
    with small(root) as m:
        for after in (0, 1, 5):
            m.lib.kibo_fail(m.engine[1], after)
            with pytest.raises(IOError):
                m.forward(IDS)
            assert not m.cache.items and not m.cache.made
            m.reset()
        good = m.forward([1])
    with small(root) as m:
        assert np.array_equal(good, m.forward([1]))


@pytest.mark.parametrize("n", [1, 3])
def test_native_mxfp4_every_value_and_scale(n):
    lib = native()
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)
    rng = np.random.default_rng(1)
    blocks = rng.integers(0, 256, (64, 3, 16), dtype=np.uint8)
    scales = rng.integers(100, 150, (64, 3), dtype=np.uint8)
    wide = np.empty((64, 3, 32))
    wide[..., ::2], wide[..., 1::2] = values[blocks & 15], values[blocks >> 4]
    w = (wide * 2.0 ** (scales[..., None].astype(int) - 127)).reshape(64, 96)
    x = rng.normal(size=(n, 96)).astype(np.float32)
    bias = rng.normal(size=64).astype(np.float32)
    y = np.empty((n, 64), np.float32)
    lib.kibo_mxfp4(x.ctypes.data, n, blocks.ctypes.data, scales.ctypes.data, bias.ctypes.data, 64, 3, y.ctypes.data)
    np.testing.assert_allclose(y, x.astype(np.float64) @ w.T + bias, rtol=0, atol=1e-5 * np.abs(x @ w.T).max())


def test_frequent_experts_survive_a_cache_smaller_than_one_token(pair):
    """Con reemplazo por antigüedad, un recorrido cíclico mayor que la caché no acierta nunca."""
    root, _ = pair
    with small(root, threads=1, ahead=0) as m:
        m.cache.limit = m.cache.minimum
        assert m.cache.limit < m.n * m.top
        for _ in range(3):
            m.reset()
            for token in IDS:
                m.forward([token])
        assert m.cache.hits > 0


def test_forecast_reads_ahead_and_cancels_wrong_guesses(pair):
    root, _ = pair
    with small(root, ahead=4) as m:
        m.cache.limit = m.cache.minimum
        for token in IDS * 3:
            m.forward([token])
        assert m.guessed > 0 and 0 < m.guessed_right <= m.guessed
        assert not m.cache.busy and m.cache.made <= m.cache.limit


def test_failed_forecast_read_does_not_change_the_result(pair):
    root, _ = pair
    with small(root) as m:
        expected = [m.forward([t]) for t in IDS * 3]
    failures = 0
    for after in range(0, 60, 7):
        with small(root, ahead=4, cache_mib=0) as m:
            for i, t in enumerate(IDS * 3):
                if i == 12:
                    m.lib.kibo_fail(m.engine[1], after)
                try:
                    got = m.forward([t])
                except IOError:  # la lectura fallida hacía falta de verdad
                    failures += 1
                    break
                assert np.array_equal(got, expected[i])
    assert failures < 9


def test_gate_is_accurate():
    lib = native()
    gate = np.linspace(-60, 12, 4096, dtype=np.float32)
    up = np.linspace(-9, 9, 4096, dtype=np.float32)[::-1]
    wide = np.stack([gate, up], 1).ravel()
    mid = np.empty(4096, np.float32)
    lib.kibo_gate(wide.ctypes.data, 4096, mid.ctypes.data)
    g, u = np.minimum(gate, 7).astype(np.float64), np.clip(up, -7, 7).astype(np.float64)
    ideal = (u + 1) * g / (1 + np.exp(-1.702 * g))
    keep = g > -50  # más allá el valor es menor que 1e-35
    np.testing.assert_allclose(mid[keep], ideal[keep], rtol=8e-6)  # redondeo FP32 de 1,702·g
    assert np.abs(mid[~keep]).max() < 1e-30


def test_reads_ahead_only_when_one_token_does_not_fit(pair):
    root, _ = pair
    with small(root, cache_mib=0) as m:
        assert m.ahead > 0
    with small(root, cache_mib=50) as m:
        assert m.ahead == 0


def test_long_context_in_uneven_pieces_matches_reference(pair, monkeypatch):
    """La memoria crece y la ventana deslizante descarta lo que ya no se ve."""
    from kiboengine.core.cache import Memory

    root, model = pair
    ids = np.random.default_rng(5).integers(0, 128, 240)
    with torch.inference_mode():
        expected = model(torch.tensor([ids.tolist()])).logits[0].numpy()
    for step, pieces in ((8, [100, 1, 1, 37, 1, 60, 1, 1, 38]), (1024, [240]), (8, [1] * 240)):
        monkeypatch.setattr(Memory, "STEP", step)
        monkeypatch.setattr(Memory, "FINE", min(step, 256))
        with small(root, context=240) as m:
            at = 0
            for n in pieces:
                got = m.forward(ids[at : at + n].tolist())
                at += n
                np.testing.assert_allclose(got, expected[at - 1], atol=2e-4 * np.abs(expected).max())
            if step == 8:
                rooms = [k.keys.shape[1] for k in m.memory]
                assert rooms[1] >= 240 and rooms[0] < 60  # completa y deslizante


def test_context_limit_is_refused_before_reading(pair):
    root, _ = pair
    with small(root, context=16) as m:
        reads = m.read_bytes
        with pytest.raises(ValueError, match="contexto"):
            m.forward([1] * 17)
        assert m.read_bytes == reads and m.pos == 0
    with pytest.raises(ValueError):
        small(root, context=1_000_000)


def test_conversation_continues_without_reading_it_again(pair):
    from kiboengine.swarm_chat import Conversation

    root, _ = pair

    class Words:  # vocabulario mínimo: cada carácter es un token
        def encode(self, text, **_):
            return type("E", (), dict(ids=[ord(c) % 100 for c in text]))

        def token_to_id(self, name):
            return {"<|start|>": 101, "<|end|>": 102, "<|message|>": 103, "<|channel|>": 104}.get(name, 105)

    with small(root, context=256) as m:
        chat = Conversation(m, Words(), lambda text: [101, *Words().encode(text).ids], stops={105})
        first = list(chat.ask("hola", 6))
        seen = m.pos
        second = list(chat.ask("sigue", 6))
        # Todo lo dicho está en memoria una sola vez, y en orden.
        assert m.pos == len(chat.tokens) - (chat.pending is not None)
        assert seen < m.pos and first and second
        tokens = list(chat.tokens)
        last = m.lib and chat.pending
    with small(root, context=256) as m:
        logits = m.forward([int(t) for t in (tokens[:-1] if last is not None else tokens)])
        if last is not None:
            assert int(logits.argmax()) == last


def hard_output(rows=6000, cols=96, seed=0):
    """Matriz con filas repetidas y casi iguales: el peor caso para descartar con un resumen."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols)).astype(np.float32) * rng.uniform(0.2, 2, (rows, 1)).astype(np.float32)
    w[1000:1040] = w[1000] * 4
    w[2000:2040] = w[1000] * (1 + rng.standard_normal((40, cols)).astype(np.float32) * 0.01)
    w[3000] = 0
    w[:, 5] *= 5  # una columna que obliga a una escala grande
    return (torch.from_numpy(w).bfloat16()), rng


def test_brief_output_always_chooses_the_same_word(pair, tmp_path):
    root, _ = pair
    w, rng = hard_output()
    save_file({"out": w}, str(tmp_path / "x.safetensors"))
    bits = w.view(torch.uint16).numpy().copy()
    wide = w.float().numpy()
    with small(root) as m:
        path = tmp_path / "x.safetensors"
        size = int.from_bytes(path.read_bytes()[:8], "little")
        m.files.info["out"] = path, 8 + size, w.shape, "BF16"
        o = Output(m, "out")
        repeated = 0
        for i in range(300):
            x = rng.standard_normal(96).astype(np.float32) * 10.0 ** rng.integers(-3, 4)
            if i % 3 == 0:
                x = wide[1000 if i % 2 else rng.integers(len(wide))] + x * 1e-4
            if i % 7 == 0:
                x[rng.integers(96)] *= 1000
            x = np.ascontiguousarray(x, np.float32)
            full = np.empty(len(w), np.float32)
            m.lib.kibo_dense(m.engine[1], x.ctypes.data, 1, bits.ctypes.data, *bits.shape, full.ctypes.data)
            best = int(full.argmax())
            ids = o.rivals(x)
            assert best in ids and set(np.flatnonzero(full == full.max())) <= set(ids)
            assert o.best(x) == best
            repeated += best in range(1000, 2040)
        assert repeated > 20 and o.count < o.asked * len(w) / 4
        assert o.best(np.zeros(96, np.float32)) == 0
        assert o.bytes() < 0.65 * bits.nbytes and len(o.kept) <= o.KEEP


def test_best_word_equals_the_full_matrix(pair):
    root, _ = pair
    with small(root) as a, small(root) as b:
        assert a.output is not None
        for tokens in (IDS, [4], [9], [30], [77], [9]):
            assert a.best(tokens) == int(b.forward(tokens).argmax())
        assert a.head is None and b.head is not None


def test_products_in_group_equal_products_alone(pair):
    root, _ = pair
    rng = np.random.default_rng(0)
    with small(root, threads=3) as m:
        for n in (1, 5):
            x = rng.standard_normal((n, 64)).astype(np.float32)
            pairs = [((rng.standard_normal((rows, 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16), None) for rows in (700, 90, 1)]
            for y, (w, _) in zip(m.linears(x, *pairs), pairs, strict=True):
                alone = np.empty_like(y)
                m.lib.kibo_bf16(x.ctypes.data, n, w.ctypes.data, len(w), 64, 0, len(w), alone.ctypes.data)
                assert np.array_equal(y, alone)


def test_victim_is_the_least_useful_idle_expert(pair):
    root, _ = pair
    with small(root) as m:
        list(m.generate(IDS, 12))
        cache = m.cache
        assert {k for k in cache.items} == {(int(l), int(e)) for l, e in zip(*np.nonzero(cache.items.here))}
        cache.busy.update(cache.items)
        assert cache.victim(0) is None
        cache.busy.clear()
        assert cache.victim(0) in cache.items


def test_reading_does_not_forget_what_writing_needs(pair):
    """Un texto largo no borra qué expertos hacen falta al escribir, y la regla no cambia el resultado."""
    root, _ = pair
    said = {}
    for habit in (None, 0.2):
        with small(root, context=256) as m:
            m.habit = habit
            out = list(m.generate([1, 2, 3], 12))
            liked = m.score.copy()
            before = m.score.argmax(1)
            out.append(m.prefill(list(range(5, 69)), m.best))
            said[habit] = [*out, *(m.best([t]) for t in range(8))]
            kept = np.take_along_axis(m.score, before[:, None], 1)[:, 0]
            if habit:
                assert (kept >= 0.5 * liked.max(1)).all()
            assert np.isfinite(m.score).all() and (m.use >= 0).all()
    assert said[None] == said[0.2]
