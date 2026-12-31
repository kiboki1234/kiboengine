"""Modelos densos de tres valores: contra una referencia aparte en FP64, en la CPU, en la tarjeta y al fallar esta."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import FMA

pytest.importorskip("gguf")

import tiny_ternary  # noqa: E402

from kiboengine import swarm_gpu  # noqa: E402
from kiboengine.app.library import judge  # noqa: E402
from kiboengine.run import inspect  # noqa: E402
from kiboengine.swarm import open_model, weight_sizes  # noqa: E402

IDS = np.random.default_rng(1).integers(0, 512, 70).tolist()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ternary")
    return folder, tiny_ternary.reference(tiny_ternary.write(folder), IDS)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    out = tmp_path_factory.mktemp("cuda") / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(out), str(Path(__file__).with_name("fake_cuda.c"))], check=True)
    lib = ctypes.CDLL(str(out))
    return lambda fail=-1: lib.fake_set(fail, ctypes.c_double(0)), str(out)


def play(m):
    return np.stack([m.forward(IDS[:40]), *(m.forward([t]) for t in IDS[40:])])


def close(got, expected):
    """El redondeo a 8 bits de la entrada, que también hace llama.cpp, se nota mucho en un modelo al azar y nada más."""
    return np.abs(got - expected).mean() / np.abs(expected).mean()


def test_products_match_the_published_format(tiny):
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(str(tiny[0] / "tiny.gguf")).tensors}
    plain = lambda n: gguf.quants.dequantize(tensors[n].data, tensors[n].tensor_type)  # noqa: E731
    r = np.random.default_rng(0)
    with open_model(tiny[0], context=128, threads=2, gpu_mib=0) as m:
        lib, engine = m.engine
        for name in ("blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"):
            w, exact, woven = m.packed(name), plain(name), m.woven(name)
            for n in (1, 5):
                x, y = r.standard_normal((n, w.shape[1])).astype(np.float32), np.empty((n, w.shape[0]), np.float32)
                lib.kibo_trits(engine, m.desk, x.ctypes.data, n, woven.ctypes.data, *w.shape, y.ctypes.data)
                assert close(y, x @ exact.T) < 0.01
        x, y = r.standard_normal((1, 1024)).astype(np.float32), np.empty(512, np.float32)
        lib.kibo_scores3(engine, m.desk, x.ctypes.data, m.output.address, 512, 1024, y.ctypes.data)
        assert close(y, (x @ plain("output.weight").T)[0]) < 0.01
        assert np.abs(m.embedding([3, 7]) - plain("token_embd.weight")[[3, 7]]).max() < 1e-6


def test_cpu_follows_the_reference(tiny):
    folder, expected = tiny
    with open_model(folder, context=128, threads=2, gpu_mib=0) as m:
        got = play(m)
        m.reset()
        alone = np.stack([m.forward([t]) for t in IDS])
    assert close(got, expected[39:]) < 0.1 and close(alone, expected) < 0.1
    assert close(got, alone[39:]) < 0.03  # leer de golpe o palabra a palabra, salvo el último decimal
    assert (got.argmax(-1) == expected[39:].argmax(-1)).mean() > 0.85


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_card_agrees_with_the_cpu(tiny, fake, layers):
    folder, _ = tiny
    with open_model(folder, context=128, threads=2, gpu_mib=0) as m:
        cpu = play(m)
    fake[0]()
    with open_model(folder, context=128, threads=2, library=fake[1], layers=layers) as m:
        assert m.card and m.first == 4 - layers, m.gpu_error
        got = play(m)
        m.reset()
        assert play(m).tobytes() == got.tobytes()
    assert close(got, cpu) < 0.04


@pytest.mark.parametrize("after", [0, 30, 500, 3000])
def test_the_conversation_survives_the_card(tiny, fake, after):
    folder, _ = tiny
    with open_model(folder, context=128, threads=2, gpu_mib=0) as m:
        cpu = play(m)
    fake[0]()
    with open_model(folder, context=128, threads=2, library=fake[1], layers=2) as m:
        fake[0](after)
        got = play(m)
        assert m.card is None and m.first == 4 and "error" in m.gpu_error
    assert close(got, cpu) < 0.04


def test_takes_fewer_layers_when_memory_runs_out(tiny, fake, monkeypatch):
    from kiboengine.ternary_gpu import Card

    fake[0]()
    alloc, times = Card.alloc, []

    def busy(self, size):
        times.append(self.first)
        if self.first == 0 and len(self.plan) > 80:
            raise swarm_gpu.GpuError("cuMemAlloc_v2: error 2 de la GPU")
        return alloc(self, size)

    monkeypatch.setattr(Card, "alloc", busy)
    with open_model(tiny[0], context=128, threads=2, library=fake[1]) as m:
        assert m.card and m.first == 3 and m.gpu_error is None


def test_report_from_the_terminal(tiny, fake, tmp_path, monkeypatch, capsys):
    """El mismo camino que usan las medidas: plantilla, vocabulario, generación e informe."""
    import json
    import shutil

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    from kiboengine import swarm

    folder = tmp_path / "m"
    shutil.copytree(tiny[0], folder)
    words = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    words |= {f"<x{i}>": i for i in range(len(words), 512)}
    tok = Tokenizer(models.BPE(vocab=words, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.save(str(folder / "tokenizer.json"))
    (folder / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}", "utf-8")
    for card in (False, True):
        if card:
            fake[0]()
            before = swarm.open_model
            monkeypatch.setattr(swarm, "open_model", lambda root, **k: before(root, **k, library=fake[1], layers=2))
        out = tmp_path / f"{card}.json"
        swarm.main([str(folder), "--prompt", "Hola", "--new-tokens", "5", "--pace", "ultra", "--metrics", str(out), *([] if card else ["--gpu-mib", "0"])])
        report = json.loads(out.read_text("utf-8"))
        assert len(report["tokens"]) == 5 and report["gpu_layers"] == 2 * card


def test_is_offered_only_in_this_format(tiny):
    folder, _ = tiny
    (folder / "tokenizer.json").touch()
    assert inspect(folder)["mode"] == "enjambre"
    total, fixed = weight_sizes(folder)
    assert total == fixed
    cfg = dict(model_type="qwen3_5", architectures=["Qwen3_5ForCausalLM"])
    assert judge(cfg, ["model.safetensors"]) == "universal"
