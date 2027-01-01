"""Pesos GGUF Q4_K, Q5_K y Q6_K: el núcleo frente a la librería oficial de GGUF."""

import numpy as np
import pytest
from conftest import FMA

from kiboengine.core.native import native

gguf = pytest.importorskip("gguf")
from gguf.quants import dequantize  # noqa: E402

CODES = {"Q4_K": (12, 144), "Q5_K": (13, 176), "Q6_K": (14, 210)}


def blocks(kind, rows, cols, seed=0, size=0.03):
    """Bloques al azar con escalas de un tamaño normal, y los pesos que representan según la librería oficial."""
    r, each = np.random.default_rng(seed), CODES[kind][1]
    raw = r.integers(0, 256, (rows * cols // 256, each), np.uint8)
    unit = (r.uniform(0.3, 1, (len(raw), 2)) * size / (32 * 8)).astype(np.float16)
    if kind == "Q6_K":
        raw[:, 208:210] = unit[:, :1].view(np.uint8)
    else:
        raw[:, 0:4] = unit.view(np.uint8)
        raw[:, 2:4] = (unit[:, 1:] * np.float16(8)).view(np.uint8)
    raw = raw.reshape(rows, -1)
    kinds = dict(Q4_K=gguf.GGMLQuantizationType.Q4_K, Q5_K=gguf.GGMLQuantizationType.Q5_K, Q6_K=gguf.GGMLQuantizationType.Q6_K)
    return raw, dequantize(raw, kinds[kind]).reshape(rows, cols).astype(np.float32)


@pytest.mark.parametrize("kind", CODES)
def test_weights_and_products_match_the_official_library(kind):
    lib, code = native(), CODES[kind][0]
    raw, right = blocks(kind, 37, 768)
    out = np.empty_like(right)
    lib.kibo_lines(raw.ctypes.data, 37, 768, code, out.ctypes.data)
    np.testing.assert_allclose(out, right, atol=1e-6 * np.abs(right).max())
    x = np.random.default_rng(1).standard_normal((1, 768)).astype(np.float32)
    y = np.empty(37, np.float32)
    lib.kibo_short(x.ctypes.data, raw.ctypes.data, 37, 768, code, y.ctypes.data)
    expected = (right.astype(np.float64) @ x[0]).astype(np.float32)
    assert np.abs(y - expected).max() < 2e-4 * np.abs(expected).max()


HIDDEN, INNER, EXPERTS, TOP, VOCAB = 512, 256, 6, 2, 300
CFG = dict(
    hidden_size=HIDDEN, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=128, num_experts=EXPERTS, num_experts_per_tok=TOP, vocab_size=VOCAB,
    max_position_embeddings=512, intermediate_size=1024, moe_intermediate_size=INNER, norm_topk_prob=True, mlp_only_layers=[], decoder_sparse_step=1, rms_norm_eps=1e-6,
    rope_theta=1e6, tie_word_embeddings=False, use_sliding_window=False,
)  # fmt: skip


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """El mismo modelo en GGUF, con formatos mezclados como en Q4_K_M, y en transformers con los pesos que representa."""
    import json

    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    root = tmp_path_factory.mktemp("quant")
    T = gguf.GGMLQuantizationType
    out, state, seed, r = gguf.GGUFWriter(root / "m-Q4_K_M.gguf", "qwen3moe"), {}, [0], np.random.default_rng(5)

    def pack(name, kind, rows, cols, size=0.05):
        seed[0] += 1
        raw, right = blocks(kind, rows, cols, seed[0], size)
        return raw, right, name, kind

    def put(kind, name, other, rows, cols, size=0.05):
        raw, right, *_ = pack(name, kind, rows, cols, size)
        out.add_tensor(name, raw, raw_dtype=getattr(T, kind))
        state[other] = right

    def plain(name, other, shape, one=False):
        x = r.standard_normal(shape).astype(np.float32) * (0.1 if one else 0.2) + one
        out.add_tensor(name, x)
        state[other] = x

    put("Q4_K", "token_embd.weight", "model.embed_tokens.weight", VOCAB, HIDDEN, 1.0)
    put("Q6_K", "output.weight", "lm_head.weight", VOCAB, HIDDEN)
    plain("output_norm.weight", "model.norm.weight", (HIDDEN,), True)
    for l in range(3):
        a, b = f"blk.{l}.", f"model.layers.{l}."
        for x, y, rows, cols, kind in (("q", "q", 512, HIDDEN, "Q4_K"), ("k", "k", 256, HIDDEN, "Q4_K"), ("v", "v", 256, HIDDEN, ("Q6_K", "Q4_K", "Q5_K")[l]), ("output", "o", HIDDEN, 512, "Q4_K")):
            put(kind, f"{a}attn_{x}.weight", f"{b}self_attn.{y}_proj.weight", rows, cols)
        for x, y, size in (("attn_norm", "input_layernorm", HIDDEN), ("ffn_norm", "post_attention_layernorm", HIDDEN), ("attn_q_norm", "self_attn.q_norm", 128), ("attn_k_norm", "self_attn.k_norm", 128)):
            plain(f"{a}{x}.weight", f"{b}{y}.weight", (size,), True)
        plain(f"{a}ffn_gate_inp.weight", f"{b}mlp.gate.weight", (EXPERTS, HIDDEN))
        for x, rows, cols, kind in (("gate", INNER, HIDDEN, "Q4_K"), ("up", INNER, HIDDEN, "Q4_K"), ("down", HIDDEN, INNER, ("Q6_K", "Q4_K", "Q5_K")[l])):
            many = [pack("", kind, rows, cols) for _ in range(EXPERTS)]
            out.add_tensor(f"{a}ffn_{x}_exps.weight", np.stack([m[0] for m in many]), raw_dtype=getattr(T, kind))
            state.update({f"{b}mlp.experts.{e}.{x}_proj.weight": m[1] for e, m in enumerate(many)})
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    (root / "config.json").write_text(json.dumps(dict(CFG, model_type="qwen3_moe")))
    plain_root = tmp_path_factory.mktemp("entero")
    from safetensors.torch import save_file

    save_file({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()}, plain_root / "model.safetensors", metadata=dict(format="pt"))
    (plain_root / "config.json").write_text(json.dumps(dict(CFG, model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"])))
    return root, tr.Qwen3MoeForCausalLM.from_pretrained(plain_root, dtype=torch.float32).eval()


def small(root, **options):
    from kiboengine.swarm import open_model

    return open_model(root, **{**dict(context=300, cache_mib=0, threads=2, reserve_mib=0, ahead=0), **options})


IDS = np.random.default_rng(3).integers(0, VOCAB, 40).tolist()


def test_the_whole_model_matches_transformers(pair):
    import torch

    root, model = pair
    with torch.inference_mode():
        expected = model(torch.tensor([IDS])).logits[0].numpy()
    assert expected.std() > 0.01
    for pieces in ([40], [30] + [1] * 10, [5, 1, 1, 33]):
        with small(root) as m:
            assert type(m).__name__ == "Quant"
            at = 0
            for n in pieces:
                got = m.forward(IDS[at : at + n])
                at += n
                assert np.abs(got - expected[at - 1]).max() < 1e-3 * np.abs(expected).max(), (pieces, at)


def test_cache_and_threads_do_not_change_a_bit(pair):
    root, _ = pair

    def play(**options):
        with small(root, **options) as m:
            return np.stack([m.forward(IDS), *(m.forward([t]) for t in IDS[:20])]).tobytes()

    expected = play()
    for options in (dict(threads=4), dict(cache_mib=20), dict(look=1), dict(ahead=3), dict(gpu_mib=None)):
        assert play(**options) == expected, options


def test_what_the_application_sees(pair, tmp_path):
    from kiboengine.run import inspect
    from kiboengine.swarm import weight_sizes

    root, _ = pair
    (root / "tokenizer.json").touch()  # sin él, conversa el modo general
    plan = inspect(root)
    total, shared = weight_sizes(root)
    assert plan["mode"] == "enjambre" and 0 < shared < total
    from kiboengine.families import family, read_config

    f = family(read_config(root))
    path = root / "m-Q4_K_M.gguf"
    info = {f"blk.0.{n}.weight": (path, 0, s, "Q3_K") for n, s in zip(f.packs, ((EXPERTS, INNER, HIDDEN), (EXPERTS, INNER, HIDDEN), (EXPERTS, HIDDEN, INNER)), strict=True)}
    with pytest.raises(ValueError, match="Q4_K_M"):
        f.expert_table(info, 0)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    """El controlador de NVIDIA simulado: ejecuta en la CPU los mismos núcleos de la tarjeta."""
    import ctypes
    import shutil
    import subprocess
    from pathlib import Path

    if not shutil.which("gcc"):
        pytest.skip("Sin compilador para el controlador simulado")
    out = tmp_path_factory.mktemp("cuda") / "fake.so"
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w", "-o", str(out), str(Path(__file__).with_name("fake_cuda.c"))], check=True)
    lib = ctypes.CDLL(str(out))
    lib.fake_set(-1, ctypes.c_double(0))
    return lib, str(out)


def played(root, before=None, **options):
    with small(root, **options) as m:
        if before:
            before(m)
        out = [m.forward(IDS)] + [m.forward([t]) for t in IDS] + [m.forward(IDS[:9])] + [m.forward([t]) for t in IDS[:9]]
        return np.stack(out).tobytes(), m.card.hits if m.card else 0, m.gpu_error


@pytest.mark.parametrize("room", [2, 9, 18])
def test_experts_in_the_card_do_not_change_a_bit(pair, fake, room):
    root, _ = pair
    expected = played(root)[0]

    def few(m):
        assert m.card, m.gpu_error
        m.card.free, m.card.slots = m.card.free[:room], room

    for options in (dict(cache_mib=0), dict(cache_mib=20, look=1), dict(cache_mib=20, look=1, awake=True)):
        got, hits, error = played(root, few, gpu_mib=None, library=fake[1], **options)
        assert error is None and hits > 0 and got == expected, options


def test_a_card_that_fails_is_replaced_by_the_processor(pair, fake):
    import ctypes

    root, _ = pair
    expected = played(root)[0]
    failed = 0
    for after in (0, 3, 30, 31, 32, 33, 60, 61, 62, 200):
        fake[0].fake_set(after, ctypes.c_double(0))
        try:
            got, _, error = played(root, gpu_mib=None, library=fake[1], cache_mib=20, look=1)
        finally:
            fake[0].fake_set(-1, ctypes.c_double(0))
        assert got == expected, after
        failed += error is not None
    assert failed > 5


def test_the_command_line_measures_with_the_card(pair, fake, tmp_path, monkeypatch, capsys):
    """El mismo camino que usan los lanzadores de medida, hasta guardar el resultado."""
    import json

    from tokenizers import Tokenizer, models, pre_tokenizers

    from kiboengine import quant_gpu, swarm

    root, _ = pair
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(VOCAB)}, "w0"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.save(str(root / "tokenizer.json"))
    monkeypatch.setattr(swarm, "chat", lambda *a, **k: "w1 w2 w3 w4")
    monkeypatch.setattr("kiboengine.tokens.stop_ids", lambda root: ())
    real = quant_gpu.QuantCard.open
    monkeypatch.setattr(quant_gpu.QuantCard, "open", lambda self, library, reserve: real(self, fake[1], reserve))
    out = tmp_path / "medida.json"
    swarm.main([str(root), "--prompt", "hola", "--new-tokens", "30", "--pace", "normal", "--metrics", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["gpu_error"] is None and data["gpu_hits"] > 0 and data["gpu_mib"] > 0 and "expertos_1" in data["gpu_steps_ms"]
    assert "expertos" in capsys.readouterr().out


def test_reading_with_the_card_does_not_change_a_bit(pair, fake):
    """Textos largos: los expertos y la atención de muchos tokens a la vez, en la tarjeta y en la CPU."""
    root, _ = pair
    text = np.random.default_rng(8).integers(0, VOCAB, 280).tolist()

    def read(**options):
        with small(root, **options) as m:
            out = [m.forward(text[:200]), m.forward(text[200:201]), m.forward(text[201:260]), m.forward(text[260:261])]
            return np.stack(out).tobytes(), m

    expected, _ = read()
    for bulk in (2, 40, "medir"):
        got, m = read(gpu_mib=None, library=fake[1], cache_mib=20, look=1, bulk=bulk)
        assert m.gpu_error is None and got == expected, bulk
        assert bulk != 2 or m.gpu_seconds > 0


@pytest.fixture(scope="module")
def tensor(tmp_path_factory):
    """La misma tarjeta simulada, ahora con núcleos tensoriales."""
    import ctypes
    import shutil
    import subprocess
    from pathlib import Path

    if not shutil.which("gcc"):
        pytest.skip("Sin compilador para el controlador simulado")
    out, here = tmp_path_factory.mktemp("tensor") / "fake.so", Path(__file__).parent
    sources = [str(here / "fake_cuda.c"), str(here / "fake_tensor.c")]
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", *FMA, "-DTENSOR", "-shared", "-fPIC", "-w", "-o", str(out), *sources, "-lm"], check=True)
    lib = ctypes.CDLL(str(out))
    lib.fake_set(-1, ctypes.c_double(0))
    return lib, str(out)


@pytest.mark.parametrize("case", ["apagados", "encendidos", "otros bits"])
def test_tensor_cores_only_when_asked_and_exact(pair, tensor, monkeypatch, case):
    from kiboengine.quant_gpu import QuantCrew

    root, _ = pair
    text = np.random.default_rng(8).integers(0, VOCAB, 200).tolist()
    with small(root) as m:
        expected = m.forward(text)
    monkeypatch.setenv("KIBO_TENSOR", "0" if case == "apagados" else "1")
    if case == "otros bits":
        right = QuantCrew.cpu_sure
        monkeypatch.setattr(QuantCrew, "cpu_sure", lambda *a: right(*a) * np.float32(1.001))
    with small(root, gpu_mib=None, library=tensor[1], cache_mib=20, look=1, bulk=2) as m:
        before = tensor[0].fake_sures()
        got = m.forward(text)
        used = tensor[0].fake_sures() - before
        assert m.gpu_error is None and m.card.crew is not None
        assert m.integers == m.card.crew.tensor_on == (case == "encendidos") == (used > 0)
    if case == "encendidos":  # enteros de 16 bits en vez de FP32: casi lo mismo, pero no los mismos bits
        assert 0 < np.abs(got - expected).max() < 1e-3 * np.abs(expected).max()
    else:
        assert got.tobytes() == expected.tobytes()


def test_with_tensor_cores_it_does_not_matter_who_computes(pair, tensor, monkeypatch, tmp_path):
    """Con los núcleos tensoriales encendidos, los bits no dependen del reparto, de la caché ni de que la tarjeta falle."""
    import ctypes

    root, _ = pair
    lib, path = tensor
    text = np.random.default_rng(8).integers(0, VOCAB, 280).tolist()
    monkeypatch.setenv("KIBO_TENSOR", "1")

    def read(cuts=(200,), fail=None, **options):
        lib.fake_set(-1, 0.0)
        with small(root, **{**dict(gpu_mib=None, library=path, cache_mib=20, look=1, bulk=2), **options}) as m:
            assert m.integers
            if fail is not None:
                lib.fake_set(fail, 0.0)
            at, before = 0, lib.fake_sures()
            for n in cuts:
                out = m.forward(text[at : at + n])
                at += n
            lost, used = m.gpu_error is not None, lib.fake_sures() - before
        lib.fake_set(-1, 0.0)
        return out.tobytes(), lost, used

    lib.fake_set.argtypes = [ctypes.c_int, ctypes.c_double]
    expected, _, used = read()
    assert used
    for options in (dict(bulk=40), dict(bulk=10**9), dict(cache_mib=0), dict(gpu_mib=1), dict(threads=4), dict(bulk="medir")):
        assert read(**options)[0] == expected, options
    for cuts in ((128, 72), (120, 80), (40,) * 5):  # de ocho en ocho, como reparte la atención
        assert read(cuts)[0] == expected, cuts
    for fail in (0, 5, 30):  # la tarjeta deja de responder a mitad de la lectura
        got, lost, _ = read(fail=fail)
        assert lost and got == expected, fail


@pytest.mark.parametrize("kind", [2, 8, 12, 13, 14])
def test_whole_numbers_match_the_reference(kind):
    """La rutina rápida del procesador da los bits de la cuenta de referencia, que es la de la tarjeta (sure.inc)."""
    from kiboengine.core.native import native

    lib, r = native(), np.random.default_rng(kind)
    each = {2: 18, 8: 34, 12: 144, 13: 176, 14: 210}[kind]
    for n, rows, cols in ((1, 5, 256), (2, 64, 768), (8, 67, 512), (17, 6, 2048), (131, 3, 256)):
        w = r.integers(0, 256, (rows * cols // (32 if kind in (2, 8) else 256), each), np.uint8)
        at = slice(208, 210) if kind == 14 else slice(0, 4 if kind in (12, 13) else 2)
        scales = r.uniform(-0.02, 0.02, (len(w), (at.stop - at.start) // 2)).astype(np.float16)
        w[:, at] = scales.view(np.uint8)
        x = (r.standard_normal((n, cols)) * r.uniform(1e-3, 50, (n, 1))).astype(np.float32)
        a, b = np.empty((n, rows), np.float32), np.empty((n, rows), np.float32)
        lib.kibo_sure(x.ctypes.data, n, w.ctypes.data, rows, cols, kind, 0, a.ctypes.data)
        lib.kibo_whole(x.ctypes.data, n, w.ctypes.data, rows, cols, kind, b.ctypes.data)
        assert np.isfinite(a).all() and a.tobytes() == b.tobytes(), (n, rows, cols)


@pytest.mark.parametrize("tensor_cores", ["0", "1"])
def test_sharing_the_reading_does_not_change_a_bit(pair, tensor, monkeypatch, tensor_cores):
    """Mover expertos entre el procesador y la tarjeta para que acaben a la vez cambia quién los hace, no el resultado."""
    import ctypes

    from kiboengine.quant import Quant

    root, _ = pair
    lib, path = tensor
    lib.fake_set.argtypes = [ctypes.c_int, ctypes.c_double]
    monkeypatch.setenv("KIBO_TENSOR", tensor_cores)
    text = np.random.default_rng(8).integers(0, VOCAB, 280).tolist()
    shares = []

    def read(balance, **weighed):
        lib.fake_set(-1, 0.0)
        monkeypatch.setattr(Quant, "balance", balance)
        with small(root, gpu_mib=None, library=path, cache_mib=200, look=1, bulk=2) as m:
            if weighed:
                m.weighed = weighed
            split, real = m.share_out, []
            m.share_out = lambda *a: real.append(split(*a)) or real[-1]
            out = [m.forward(text[:200]), m.forward(text[200:280])]
            assert m.gpu_error is None
            shares.append(sum(len(away) for away, _ in real))
            return np.stack(out).tobytes()

    expected = read(False)
    for cpu, card, trip in ((1e-4, 1.0, 5.0), (1.0, 1e-4, 1e-3), (0.01, 0.01, 0.1)):
        assert read(True, cpu_ms=cpu, tarjeta_ms=card, viaje_ms=trip) == expected, (cpu, card, trip)
    assert len(set(shares)) > 1  # de verdad cambió el reparto
