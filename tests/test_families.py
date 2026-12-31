"""Cada familia de Enjambre frente a su implementación de referencia en transformers."""

import ctypes
import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from conftest import FMA

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers", minversion="5.5")

from kiboengine import swarm  # noqa: E402
from kiboengine.families import family  # noqa: E402
from kiboengine.swarm import Swarm  # noqa: E402
from kiboengine.swarm_gpu import Gpu  # noqa: E402

SHARED = dict(
    hidden_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts=10,
    num_experts_per_tok=3,
    vocab_size=128,
    max_position_embeddings=256,
)
MODELS = {
    "qwen3_moe": lambda: tr.Qwen3MoeForCausalLM(
        tr.Qwen3MoeConfig(
            **SHARED, head_dim=24, intermediate_size=96, moe_intermediate_size=48, norm_topk_prob=True,
            mlp_only_layers=[], decoder_sparse_step=1,
        )
    ),
    "olmoe": lambda: tr.OlmoeForCausalLM(tr.OlmoeConfig(**SHARED, intermediate_size=48)),
    "olmoe-tied": lambda: tr.OlmoeForCausalLM(tr.OlmoeConfig(**SHARED, intermediate_size=48, tie_word_embeddings=True)),
}  # fmt: skip
IDS = [3, 17, 5, 99, 42, 8, 61, 7, 7, 23, 90, 12, 1, 88]


@pytest.fixture(scope="module", params=sorted(MODELS))
def pair(request, tmp_path_factory):
    torch.manual_seed(1)
    model = MODELS[request.param]().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((p * 3).bfloat16())  # solo los pesos: las frecuencias de RoPE siguen en FP32
    root = tmp_path_factory.mktemp(request.param)
    state = {k: v.bfloat16() for k, v in model.state_dict().items()}
    model.save_pretrained(root, state_dict=state)
    return root, model


def small(root, **kw):
    return Swarm(root, **{**dict(context=200, cache_mib=0, threads=2, reserve_mib=0, ahead=0), **kw})


def test_logits_match_reference(pair):
    root, model = pair
    with torch.inference_mode():
        expected = model(torch.tensor([IDS])).logits[0].numpy()
    assert expected.std() > 0.01
    for pieces in ([14], [1] * 14, [5, 1, 1, 7]):
        with small(root) as m:
            at = 0
            for n in pieces:
                got = m.forward(IDS[at : at + n])
                at += n
                np.testing.assert_allclose(got, expected[at - 1], atol=1e-4 * np.abs(expected).max())


def play(m):
    rng = np.random.default_rng(0)
    out = [m.forward(IDS)] + [m.forward([int(t)]) for t in rng.integers(0, 128, 25)]
    out.append(m.forward(rng.integers(0, 128, 40).tolist()))
    return np.stack(out).tobytes()


def test_threads_cache_and_lookahead_do_not_change_a_bit(pair):
    root, _ = pair
    with small(root) as m:
        expected = play(m)
    for kw in (dict(threads=4), dict(cache_mib=20), dict(look=1), dict(look=2, readers=8), dict(ahead=3)):
        with small(root, **kw) as m:
            assert play(m) == expected, kw


@pytest.mark.parametrize("room", [3, 30])
def test_gpu_does_not_change_a_bit(pair, room, tmp_path, monkeypatch):
    if not shutil.which("gcc"):
        pytest.skip("Sin compilador para el controlador simulado")
    root, _ = pair
    fake = tmp_path / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(fake), str(Path(__file__).parent / "fake_cuda.c")], check=True)
    ctypes.CDLL(str(fake)).fake_set(-1, ctypes.c_double(0))
    monkeypatch.setattr(swarm, "Gpu", partial(Gpu, library=str(fake)))
    monkeypatch.setattr(swarm, "BULK", 2)
    monkeypatch.setattr(swarm, "DENSE", 2)
    with small(root) as m:
        expected = play(m)
    with small(root, gpu_mib=4, look=1) as m:
        assert m.gpu is not None, m.gpu_error
        m.gpu.free = m.gpu.free[:room]
        assert play(m) == expected
        assert m.gpu_error is None and m.gpu_hits > 0


def test_long_texts_with_the_attention_in_the_card(pair, tmp_path, monkeypatch):
    """Preguntas, claves y valores juntos ocupan más filas que ninguna matriz sola: el resultado debe caber."""
    from kiboengine import swarm_gpu

    if not shutil.which("gcc"):
        pytest.skip("Sin compilador para el controlador simulado")
    root, _ = pair
    fake = tmp_path / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(fake), str(Path(__file__).parent / "fake_cuda.c")], check=True)
    ctypes.CDLL(str(fake)).fake_set(-1, ctypes.c_double(0))
    monkeypatch.setattr(swarm, "Gpu", partial(Gpu, library=str(fake)))
    monkeypatch.setattr(swarm_gpu, "BATCH", 32)
    text = np.random.default_rng(4).integers(3, 60, 100).tolist()
    with small(root) as m:
        expected = m.forward(text).tobytes()
    for bulk in (2, "medir"):
        with small(root, gpu_mib=8, hold=True, bulk=bulk) as m:
            assert m.gpu and m.gpu.held, m.gpu_error
            assert m.forward(text).tobytes() == expected and m.gpu_error is None
            assert (bulk == 2) == (not hasattr(m, "weighed"))


def test_unknown_or_unsupported_models_are_explained(pair):
    with pytest.raises(ValueError, match="no conoce la familia"):
        family(dict(model_type="llama"))
    root, _ = pair
    cfg = json.loads((root / "config.json").read_text())
    with pytest.raises(ValueError):
        family({**cfg, "hidden_act": "gelu"})


def test_fields_missing_from_older_configs(pair, tmp_path):
    """El OLMoE publicado no escribe rms_norm_eps: transformers usa el valor de la familia."""
    root, _ = pair
    for f in root.iterdir():
        shutil.copy(f, tmp_path)
    cfg = json.loads((root / "config.json").read_text())
    kind = type(family(cfg))
    reference = {"olmoe": tr.OlmoeConfig, "qwen3_moe": tr.Qwen3MoeConfig}[cfg["model_type"]]().to_dict()
    for name, value in kind.defaults.items():
        assert value == (reference["rope_parameters"] if name == "rope_theta" else reference).get(name), name
    gone = ("rms_norm_eps", "rope_parameters", "rope_theta", "head_dim" if cfg["model_type"] == "olmoe" else "")
    (tmp_path / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k not in gone}))
    with small(root) as a, small(tmp_path) as b:
        assert b.family.eps == kind.defaults["rms_norm_eps"]
        if a.family.eps == b.family.eps:
            assert np.array_equal(a.forward(IDS), b.forward(IDS))
    with pytest.raises(ValueError, match="hidden_size"):
        family({"model_type": cfg["model_type"]})


@pytest.mark.parametrize("experts,top", [(12, 8), (8, 8), (64, 8)])
def test_eight_experts_per_token_with_lookahead(tmp_path, experts, top):
    """OLMoE y Qwen3-MoE eligen 8 expertos por palabra: el doble que gpt-oss."""
    torch.manual_seed(2)
    cfg = tr.OlmoeConfig(**{**SHARED, "num_experts": experts, "num_experts_per_tok": top}, intermediate_size=48)
    tr.OlmoeForCausalLM(cfg).bfloat16().save_pretrained(tmp_path)
    with small(tmp_path) as a, small(tmp_path, cache_mib=1, look=2) as b:
        assert play(a) == play(b)
        assert b.guessed or experts < 64  # si todo cabe en la caché no hay nada que adelantar
