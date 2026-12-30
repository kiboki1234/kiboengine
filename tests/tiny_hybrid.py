"""Un Qwen3.6 con expertos diminuto y con pesos al azar: el mismo modelo en GGUF y en transformers."""

import json

import gguf
import numpy as np
from gguf.quants import dequantize
from test_quant import blocks

T = gguf.GGMLQuantizationType
H, INNER, EXPERTS, TOP, VOCAB, HEADS, GROUPS, D = 512, 256, 6, 2, 300, 4, 2, 128
STATE, KEY_HEADS, VALUE_HEADS = 64, 2, 4
LAYERS = 5
TEXT = dict(
    hidden_size=H, num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=GROUPS, head_dim=D, vocab_size=VOCAB, max_position_embeddings=2048, rms_norm_eps=1e-6,
    hidden_act="silu", moe_intermediate_size=INNER, shared_expert_intermediate_size=INNER, num_experts=EXPERTS, num_experts_per_tok=TOP, linear_conv_kernel_dim=4,
    linear_key_head_dim=STATE, linear_value_head_dim=STATE, linear_num_key_heads=KEY_HEADS, linear_num_value_heads=VALUE_HEADS, tie_word_embeddings=False,
    layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)],
    rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[6, 5, 5]),
)  # fmt: skip


def eight(rows, cols, seed, size):
    """Pesos Q8_0 al azar."""
    r = np.random.default_rng(seed)
    raw = r.integers(0, 256, (rows * cols // 32, 34), np.uint8)
    raw[:, :2] = (r.uniform(0.3, 1, (len(raw), 1)) * size / 128).astype(np.float16).view(np.uint8)
    raw = raw.reshape(rows, -1)
    return raw, dequantize(raw, T.Q8_0).reshape(rows, cols).astype(np.float32)


def write(folder):
    """Escribe el GGUF y su config.json. Devuelve el modelo de transformers con los mismos pesos."""
    import torch
    from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe, modeling_qwen3_5_moe

    out, state, seed, r = gguf.GGUFWriter(folder / "m-Q4_K_M.gguf", "qwen35moe"), {}, [0], np.random.default_rng(5)
    facts = dict(block_count=LAYERS + 1, nextn_predict_layers=1, context_length=2048, embedding_length=H, expert_count=EXPERTS, expert_used_count=TOP, expert_feed_forward_length=INNER)
    facts |= {"attention.head_count": HEADS, "attention.head_count_kv": GROUPS, "attention.key_length": D, "attention.value_length": D, "full_attention_interval": 4}
    facts |= {"expert_shared_feed_forward_length": INNER, "ssm.conv_kernel": 4, "ssm.state_size": STATE, "ssm.group_count": KEY_HEADS, "ssm.time_step_rank": VALUE_HEADS, "rope.dimension_count": D // 4}
    for k, v in facts.items():
        out.add_uint32("qwen35moe." + k, v)
    out.add_float32("qwen35moe.rope.freq_base", 1e7)
    out.add_float32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6)

    def pack(kind, rows, cols, size):
        seed[0] += 1
        return eight(rows, cols, seed[0], size) if kind == "Q8_0" else blocks(kind, rows, cols, seed[0], size)

    def tiled(x, dim):
        """Las cabezas de valor, en el orden de llama.cpp. ``x`` viene en el del archivo: se devuelve en el de transformers."""
        each = VALUE_HEADS // KEY_HEADS
        x = np.moveaxis(x, dim, 0)
        size = len(x) // VALUE_HEADS
        x = x.reshape(each, KEY_HEADS, size, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)
        return np.ascontiguousarray(np.moveaxis(x, 0, dim))

    def put(kind, name, other, rows, cols, size=0.05, order=None):
        raw, right = pack(kind, rows, cols, size)
        out.add_tensor(name, raw, raw_dtype=getattr(T, kind))
        state[other] = order(right) if order else right

    def plain(name, other, shape, size=0.2, one=False, order=lambda x: x):
        x = (r.standard_normal(shape) * (0.1 if one else size) + one).astype(np.float32)
        out.add_tensor(name, x)
        state[other] = order(x) - (one and "linear_attn.norm" not in other)

    put("Q4_K", "token_embd.weight", "model.embed_tokens.weight", VOCAB, H, 1.0)
    put("Q6_K", "output.weight", "lm_head.weight", VOCAB, H)
    plain("output_norm.weight", "model.norm.weight", (H,), one=True)
    keys, values = KEY_HEADS * STATE, VALUE_HEADS * STATE
    rows = lambda x: tiled(x, 0)  # noqa: E731
    for l in range(LAYERS):
        a, b = f"blk.{l}.", f"model.layers.{l}."
        plain(a + "attn_norm.weight", b + "input_layernorm.weight", (H,), one=True)
        plain(a + "post_attention_norm.weight", b + "post_attention_layernorm.weight", (H,), one=True)
        if TEXT["layer_types"][l] == "linear_attention":
            c = b + "linear_attn."
            put("Q6_K", a + "attn_qkv.weight", c + "in_proj_qkv.weight", 2 * keys + values, H, order=lambda x: np.concatenate((x[: 2 * keys], rows(x[2 * keys :]))))
            put("Q4_K", a + "attn_gate.weight", c + "in_proj_z.weight", values, H, order=rows)
            put("Q8_0", a + "ssm_out.weight", c + "out_proj.weight", H, values, order=lambda x: tiled(x, 1))
            plain(a + "ssm_alpha.weight", c + "in_proj_a.weight", (VALUE_HEADS, H), 0.05, order=rows)
            plain(a + "ssm_beta.weight", c + "in_proj_b.weight", (VALUE_HEADS, H), 0.05, order=rows)
            plain(a + "ssm_dt.bias", c + "dt_bias", (VALUE_HEADS,), order=rows)
            decay = r.uniform(-3, -0.1, VALUE_HEADS).astype(np.float32)
            out.add_tensor(a + "ssm_a", decay)
            state[c + "A_log"] = rows(np.log(-decay))
            conv = (r.standard_normal((2 * keys + values, 4)) * 0.5).astype(np.float32)
            out.add_tensor(a + "ssm_conv1d.weight", conv)
            state[c + "conv1d.weight"] = np.concatenate((conv[: 2 * keys], rows(conv[2 * keys :])))[:, None]
            plain(a + "ssm_norm.weight", c + "norm.weight", (STATE,), one=True)
        else:
            c, wide = b + "self_attn.", HEADS * D
            for x, y, n, m, kind in (("attn_q", "q", 2 * wide, H, "Q6_K"), ("attn_k", "k", GROUPS * D, H, "Q8_0"), ("attn_v", "v", GROUPS * D, H, "Q8_0"), ("attn_output", "o", H, wide, "Q5_K")):
                put(kind, f"{a}{x}.weight", f"{c}{y}_proj.weight", n, m)
            for x in "qk":
                plain(f"{a}attn_{x}_norm.weight", f"{c}{x}_norm.weight", (D,), one=True)
        m = b + "mlp."
        plain(a + "ffn_gate_inp.weight", m + "gate.weight", (EXPERTS, H))
        gates = {}
        for x, n, k, kind in (("gate", INNER, H, "Q4_K"), ("up", INNER, H, "Q4_K"), ("down", H, INNER, ("Q6_K", "Q4_K", "Q5_K")[l % 3])):
            many = [pack(kind, n, k, 0.05) for _ in range(EXPERTS)]
            out.add_tensor(f"{a}ffn_{x}_exps.weight", np.stack([p[0] for p in many]), raw_dtype=getattr(T, kind))
            gates[x] = np.stack([p[1] for p in many])
            put("Q8_0", f"{a}ffn_{x}_shexp.weight", f"{m}shared_expert.{x}_proj.weight", n, k)
        state[m + "experts.gate_up_proj"], state[m + "experts.down_proj"] = np.concatenate((gates["gate"], gates["up"]), 1), gates["down"]
        plain(a + "ffn_gate_inp_shexp.weight", m + "shared_expert_gate.weight", (H,), 0.05, order=lambda x: x[None])
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    (folder / "config.json").write_text(json.dumps(dict(model_type="qwen3_5_moe", text_config=dict(TEXT, model_type="qwen3_5_moe_text"))))
    model = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(configuration_qwen3_5_moe.Qwen3_5MoeTextConfig(**TEXT)).float().eval()
    missing = model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v, np.float32)) for k, v in state.items()}, strict=False)
    assert not missing.unexpected_keys and not missing.missing_keys, missing
    return model
