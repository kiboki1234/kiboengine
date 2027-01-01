"""Qwen3.6 con expertos en el núcleo propio, frente a transformers con los mismos pesos."""

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")
torch = pytest.importorskip("torch")

import tiny_hybrid  # noqa: E402
from test_gemma import fake  # noqa: E402, F401
from test_quant import small, tensor  # noqa: E402, F401

IDS = np.random.default_rng(3).integers(0, tiny_hybrid.VOCAB, 90).tolist()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("hibrido")
    model = tiny_hybrid.write(root)
    with torch.inference_mode():
        return root, model(torch.tensor([IDS]), use_cache=False).logits[0].numpy()


@pytest.mark.parametrize("pieces", [[90], [60] + [1] * 30, [1] * 20 + [70], [3, 1, 1, 40, 45]])
def test_the_whole_model_matches_transformers(pair, pieces):
    root, expected = pair
    assert expected.std() > 0.01
    with small(root) as m:
        assert type(m).__name__ == "Hybrid" and m.n == tiny_hybrid.LAYERS
        for _ in range(2):  # y otra vez tras olvidar
            at = 0
            for n in pieces:
                got = m.forward(IDS[at : at + n])
                at += n
                assert np.abs(got - expected[at - 1]).max() < 3e-4 * np.abs(expected).max(), (pieces, at)
            m.reset()


def test_cache_and_threads_do_not_change_a_bit(pair):
    seats = []

    def play(**options):
        with small(pair[0], **options) as m:
            return np.stack([m.forward(IDS), *(m.forward([t]) for t in IDS[:20])]).tobytes()

    expected = play()
    for options in (dict(threads=4), dict(cache_mib=20), dict(look=1)):
        assert play(**options) == expected, options


def test_a_gguf_brings_its_own_papers(pair, tmp_path, monkeypatch):
    """Sin config.json ni tokenizer.json, todo sale del archivo. El vocabulario parte el texto igual que el original."""
    import json
    import shutil

    import gguf
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    from kiboengine import papers
    from kiboengine.families import family, read_config
    from kiboengine.tokens import stop_ids

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(__import__("tokenizers").Regex(papers.SPLITS["qwen35"]), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    text = "¿Cuánto cuesta? El camión nº 42 llegó a las 10:35.\n\n  def f(x):\r\n\treturn x's  — हिन्दी 日本語 e\u0301\n"
    tok.train_from_iterator([text] * 3, trainers.BpeTrainer(vocab_size=290, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.add_special_tokens([AddedToken("<|im_end|>", special=True)])
    tok.add_tokens([AddedToken("<think>", special=False, normalized=False)])
    raw = json.loads(tok.to_str())
    words = [*sorted(tok.get_vocab(), key=tok.get_vocab().get), "[relleno 1]", "[relleno 2]"]  # detrás de las marcas puede haber más
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    shutil.copy(pair[0] / "m-Q4_K_M.gguf", tmp_path / "viejo")
    folder = tmp_path / "modelo"
    folder.mkdir()
    from kiboengine.core.gguf import header

    facts, _ = header(tmp_path / "viejo")
    w = gguf.GGUFWriter(folder / "m.gguf", "qwen35moe")
    for k, v in facts.items():
        if k.startswith("qwen35moe."):
            (w.add_float32 if isinstance(v, float) else w.add_uint32)(k, v)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen35")
    w.add_token_list(words)
    w.add_token_types([3 if t == "<|im_end|>" else 4 if t == "<think>" else 5 if "relleno" in t else 1 for t in words])
    w.add_token_merges([" ".join(m) for m in raw["model"]["merges"]])
    w.add_eos_token_id(words.index("<|im_end|>"))
    w.add_chat_template("{{ messages[0]['content'] }}<|im_end|>")
    w.add_tensor("nada", np.zeros(32, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    from kiboengine.dialog import load_tokenizer
    from kiboengine.swarm import render

    got = load_tokenizer(folder)
    for t in (text, text + "<|im_end|><think> hola", "e\u0301"):
        assert got.encode(t).ids == tok.encode(t).ids
        assert got.decode(got.encode(t).ids, skip_special_tokens=False) == tok.decode(tok.encode(t).ids, skip_special_tokens=False)
    assert stop_ids(folder) == [words.index("<|im_end|>")] and render(folder, [dict(role="user", content="a")], "low") == "a<|im_end|>"
    mine, theirs = family(read_config(folder)), family(read_config(pair[0]))
    for name in ("hidden", "layers", "heads", "groups", "head", "eps", "limit", "experts", "top", "inner", "shared", "linear", "state", "state_groups", "state_heads", "turn", "theta"):
        assert getattr(mine, name) == getattr(theirs, name), name
    assert not (folder / "config.json").exists()


def test_the_card_does_not_change_a_bit(pair, fake):  # noqa: F811
    import ctypes

    text = np.random.default_rng(8).integers(0, tiny_hybrid.VOCAB, 280).tolist()

    seats = []

    def play(**options):
        with small(pair[0], **options) as m:
            seats.append(m.seat is not None)
            out = [m.forward(text[:200]), *(m.forward([t]) for t in text[200:220]), m.forward(text[220:260]), m.forward(text[260:261])]
            return np.stack(out).tobytes(), m

    fake[0].fake_set(-1, ctypes.c_double(0))
    expected, _ = play()
    for bulk in (2, 40):
        got, m = play(gpu_mib=None, library=fake[1], cache_mib=20, look=1, bulk=bulk)
        assert m.gpu_error is None and got == expected, bulk
        assert seats[-1] and (bulk != 2 or m.gpu_seconds > 0)
    fake[0].fake_set(-1, ctypes.c_double(0))
    play(gpu_mib=None, library=fake[1], cache_mib=20, look=1, bulk=2)
    total, failed = fake[0].fake_count(), 0
    for after in (0, 40, *(total * k // 8 for k in range(1, 8)), total - 3):  # falla al abrir, al leer, al escribir…
        fake[0].fake_set(after, ctypes.c_double(0))
        try:
            got, m = play(gpu_mib=None, library=fake[1], cache_mib=20, look=1, bulk=2)
        finally:
            fake[0].fake_set(-1, ctypes.c_double(0))
        assert got == expected, after
        failed += m.gpu_error is not None
    assert failed == 10


def test_tensor_cores_do_not_care_who_computes(pair, tensor, monkeypatch):  # noqa: F811
    """Qwen3.6 leyendo en enteros: los mismos bits con la tarjeta, sin ella y si se cae a mitad."""
    import ctypes

    lib, path = tensor
    lib.fake_set.argtypes = [ctypes.c_int, ctypes.c_double]
    monkeypatch.setenv("KIBO_TENSOR", "1")
    text = np.random.default_rng(8).integers(0, tiny_hybrid.VOCAB, 280).tolist()

    def play(after=-1, **options):
        lib.fake_set(-1, 0.0)
        with small(pair[0], **{**dict(gpu_mib=None, library=path, cache_mib=20, look=1, bulk=2), **options}) as m:
            assert m.integers
            lib.fake_set(after, 0.0)
            before = lib.fake_sures()
            out = [m.forward(text[:200]), *(m.forward([t]) for t in text[200:216]), m.forward(text[216:280])]
            lost, used = m.gpu_error is not None, lib.fake_sures() - before
        lib.fake_set(-1, 0.0)
        return np.stack(out).tobytes(), lost, used

    expected, lost, used = play()
    assert used and not lost
    for options in (dict(bulk=40), dict(bulk=10**9), dict(threads=4), dict(cache_mib=0)):
        assert play(**options)[0] == expected, options
    for after in (0, 40, 400):
        got, lost, _ = play(after)
        assert lost and got == expected, after


def test_a_linked_model_also_uses_its_own_core(pair, tmp_path, monkeypatch):
    """Un GGUF añadido desde otra carpeta del PC, o dado como archivo suelto, no cae en llama.cpp si tiene ficha."""
    import json
    import shutil

    from kiboengine import papers
    from kiboengine.core.store import LINK
    from kiboengine.run import inspect
    from kiboengine.swarm import weight_sizes

    there, link, drawn = tmp_path / "descargas", tmp_path / "models" / "qwen", tmp_path / "papeles"
    for folder in (there, link, drawn):
        folder.mkdir(parents=True)
    file = there / "m-Q4_K_M.gguf"
    shutil.copy(pair[0] / file.name, file)
    shutil.copy(pair[0] / "config.json", drawn)
    (drawn / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(papers, "drawn", lambda *a: drawn)
    (link / LINK).write_text(json.dumps(dict(archivo=str(file))))
    with small(pair[0]) as m:
        expected = m.forward(IDS[:40]).tobytes()
    for root in (there, link, file):
        assert inspect(root)["mode"] == "enjambre" and weight_sizes(root)[1] > 0, root
        with small(root) as m:
            assert type(m).__name__ == "Hybrid" and m.forward(IDS[:40]).tobytes() == expected
