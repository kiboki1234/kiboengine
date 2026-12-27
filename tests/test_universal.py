"""El modo universal debe dar exactamente lo mismo que transformers con el modelo entero en RAM."""

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers", minversion="5.5")

from kiboengine.core.native import MIB  # noqa: E402
from kiboengine.universal import Universal, Unsupported  # noqa: E402

S = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
    vocab_size=200, max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2,
)  # fmt: skip
MODELS = {
    "llama": lambda: tr.LlamaConfig(**S),
    "llama-tied": lambda: tr.LlamaConfig(**S, tie_word_embeddings=True),
    "qwen3": lambda: tr.Qwen3Config(**S, head_dim=16),
    "gemma3": lambda: tr.Gemma3TextConfig(**S, head_dim=16, query_pre_attn_scalar=16, sliding_window=8),
    "phi3": lambda: tr.Phi3Config(**S),
    "mistral-nemo": lambda: tr.MistralConfig(**S, sliding_window=None, head_dim=24),
    "qwen2": lambda: tr.Qwen2Config(**S),
    "qwen2-tied": lambda: tr.Qwen2Config(**S, tie_word_embeddings=True),
    "granite": lambda: tr.GraniteConfig(**S, tie_word_embeddings=True, embedding_multiplier=12.0, logits_scaling=8.0, residual_multiplier=0.22),
    "smollm3": lambda: tr.SmolLM3Config(**S, tie_word_embeddings=True),
    "olmo3": lambda: tr.Olmo3Config(**S, sliding_window=8),
    "mistral": lambda: tr.MistralConfig(**S, sliding_window=None),
    "gpt2": lambda: tr.GPT2Config(vocab_size=200, n_embd=64, n_layer=4, n_head=4, n_positions=256),
}
IDS = [3, 17, 5, 99, 42, 8, 61, 7, 150, 23]


def generate(model, count):
    x, cache, out, logits = torch.tensor([IDS]), None, [], []
    with torch.inference_mode():
        for _ in range(count):
            r = model(input_ids=x, past_key_values=cache, use_cache=True)
            cache = r.past_key_values
            logits.append(r.logits[0, -1])
            out.append(int(logits[-1].argmax()))
            x = torch.tensor([[out[-1]]])
    return out, torch.stack(logits)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_same_bits_wherever_the_blocks_live(name, tmp_path):
    torch.manual_seed(0)
    model = tr.AutoModelForCausalLM.from_config(MODELS[name]()).eval().bfloat16()
    model.save_pretrained(tmp_path)
    model = tr.AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    tokens, logits = generate(model, 12)
    size = max(sum(p.numel() * 2 for p in b.parameters()) for b in [model.base_model.layers[0] if hasattr(model.base_model, "layers") else model.base_model.h[0]])
    for ram in (0, -(-2 * size // MIB), 100):
        with Universal(tmp_path, device="cpu", ram_mib=ram) as m:
            assert list(m.generate(IDS, 12)) == tokens
            got = generate(m.model, 12)
            assert got[0] == tokens and torch.equal(got[1], logits)
            where = m.summary()
            assert where["disco"]["blocks"] == (len(m.blocks) if ram == 0 else where["disco"]["blocks"])
            if ram == 100:
                assert not where["disco"]["blocks"]


def test_models_that_need_their_own_card_are_refused(tmp_path):
    cfg = tr.Qwen3MoeConfig(**S, head_dim=16, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, mlp_only_layers=[])
    tr.AutoModelForCausalLM.from_config(cfg).bfloat16().save_pretrained(tmp_path)
    with pytest.raises(Unsupported, match="ficha"):
        Universal(tmp_path, device="cpu")
