"""Qwen3.6 con expertos en el núcleo propio, frente a transformers con los mismos pesos."""

import numpy as np
import pytest

pytest.importorskip("gguf")
pytest.importorskip("transformers", minversion="5.5")
torch = pytest.importorskip("torch")

import tiny_hybrid  # noqa: E402
from test_quant import small  # noqa: E402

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
                assert np.abs(got - expected[at - 1]).max() < 1e-3 * np.abs(expected).max(), (pieces, at)
            m.reset()


def test_cache_and_threads_do_not_change_a_bit(pair):
    def play(**options):
        with small(pair[0], **options) as m:
            return np.stack([m.forward(IDS), *(m.forward([t]) for t in IDS[:20])]).tobytes()

    expected = play()
    for options in (dict(threads=4), dict(cache_mib=20), dict(look=1)):
        assert play(**options) == expected, options
