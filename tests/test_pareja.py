"""El modelo denso leído por piezas y la pareja original + comprimido, contra transformers."""

import json
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

from kiboengine.pareja import Dense, Draft, Pair, best_length  # noqa: E402


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """Un Mistral diminuto con los nombres y la visión de Mistral 3."""
    torch.manual_seed(3)
    cfg = transformers.MistralConfig(
        vocab_size=203, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=None,
        max_position_embeddings=512, rope_parameters=dict(rope_type="default", rope_theta=1e6), tie_word_embeddings=False,
    )  # fmt: skip
    small = transformers.MistralForCausalLM(cfg).float().eval()
    root = tmp_path_factory.mktemp("mistral3")
    names = {("language_model." + k): v.clone().to(torch.bfloat16) for k, v in small.state_dict().items()}
    save_file({**names, "vision_tower.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4)}, root / "model.safetensors")
    small.load_state_dict({k: v.to(torch.bfloat16).float() for k, v in small.state_dict().items()})
    text = dict(cfg.to_dict(), rope_theta=1e6)
    text.pop("rope_parameters")
    (root / "config.json").write_text(json.dumps(dict(model_type="mistral3", text_config=text)))
    return root, small


def greedy(small, ids, count):
    out = small.generate(torch.tensor([ids]), max_new_tokens=count, do_sample=False, eos_token_id=None, pad_token_id=0)
    return out[0, len(ids) :].tolist()


def test_same_answers_as_transformers(model):
    root, small = model
    ids = [random.Random(1).randrange(203) for _ in range(37)]
    want = small(torch.tensor([ids])).logits[0].argmax(-1).tolist()
    with Dense(root, 256, "cpu") as big:
        assert big.read(ids) == want
        big.length = 20  # olvidar y volver a leer da lo mismo
        assert big.read(ids[20:30]) == want[20:30]
        assert big.read(ids[30:]) == want[30:]


class Shaky:
    """Un borrador que acierta casi siempre."""

    def __init__(self, small, wrong):
        self.small, self.wrong, self.dice = small, wrong, random.Random(5)

    def write(self, ids, count):
        for token in greedy(self.small, ids, count):
            yield (token + 1) % 203 if self.dice.random() < self.wrong else token


@pytest.mark.parametrize("wrong", [0, 0.1, 1])
def test_the_draft_never_changes_the_answer(model, wrong):
    root, small = model
    ids = [5, 9, 100, 44, 7]
    want = greedy(small, ids, 60)
    draft = Draft(Shaky(small, wrong), most=16)
    try:
        with Dense(root, 256, "cpu") as big:
            pair = Pair(big, draft, most=16)
            assert list(pair.generate(ids, 60)) == want
            assert len(pair.passes) == 60 if wrong == 1 else len(pair.passes) < 40
            stop = want[7]
            assert list(pair.generate(ids, 60, [stop])) == want[: want.index(stop) + 1]
    finally:
        draft.close()


def test_a_draft_that_fails_is_told(model):
    class Broken:
        def write(self, ids, count):
            raise OSError("se cerró")
            yield

    draft = Draft(Broken())
    with Dense(model[0], 256, "cpu") as big, pytest.raises(RuntimeError, match="se cerró"):
        list(Pair(big, draft).generate([1, 2], 5))
    draft.close()


def test_longer_drafts_when_they_are_right():
    assert best_length(0.99, 25, 2.5, 0, 128) > best_length(0.8, 25, 2.5, 0, 128)
    assert best_length(0.95, 25, 2.5, 40, 128) >= 40
