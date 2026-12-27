"""Un Gemma 4 diminuto con pesos al azar, en GGUF, y el mismo modelo en transformers."""

import json

import numpy as np

KINDS = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]


def config():
    return dict(
        vocab_size=320, hidden_size=256, intermediate_size=96, moe_intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, num_global_key_value_heads=1, head_dim=32, global_head_dim=64, layer_types=KINDS, sliding_window=24, max_position_embeddings=512,
        enable_moe_block=True, num_experts=12, top_k_experts=3, attention_k_eq_v=True, attention_bias=False, hidden_activation="gelu_pytorch_tanh",
        hidden_size_per_layer_input=0, num_kv_shared_layers=0, rms_norm_eps=1e-6, final_logit_softcapping=30.0, tie_word_embeddings=True,
        pad_token_id=0, bos_token_id=2, eos_token_id=1, use_bidirectional_attention=None,
        rope_parameters=dict(
            sliding_attention=dict(rope_type="default", rope_theta=10000.0),
            full_attention=dict(rope_type="proportional", rope_theta=1000000.0, partial_rotary_factor=0.25),
        ),
    )  # fmt: skip


def write(folder, seed=0):
    """Escribe el modelo y devuelve sus pesos en FP32 con los nombres de transformers."""
    from gguf import GGMLQuantizationType as T
    from gguf import GGUFWriter
    from gguf.quants import dequantize, quantize

    c, r = config(), np.random.default_rng(seed)
    h, i, n = c["hidden_size"], c["moe_intermediate_size"], c["num_experts"]
    out, w = {}, GGUFWriter(str(folder / "model-q4_0.gguf"), "gemma4")
    w.add_block_count(c["num_hidden_layers"])

    def small(name, there, value):
        value = np.asarray(value, np.float32)
        w.add_tensor(name, value)
        out[there] = value

    def matrix(name, there, *shape):
        q = quantize(r.normal(0, 0.06, shape).astype(np.float32), T.Q4_0)
        w.add_tensor(name, q, raw_dtype=T.Q4_0)
        if there:
            out[there] = dequantize(q, T.Q4_0)
        return q

    rows = c["vocab_size"]
    table = r.integers(0, 256, (rows, 210), np.uint8)
    table[:, 208:] = np.frombuffer(np.float16(2e-5).tobytes(), np.uint8)
    w.add_tensor("token_embd.weight", table, raw_dtype=T.Q6_K)
    out["model.embed_tokens.weight"] = dequantize(table, T.Q6_K)
    small("output_norm.weight", "model.norm.weight", r.uniform(0.5, 1.5, h))
    for l, kind in enumerate(c["layer_types"]):
        wide = kind == "full_attention"
        d, k = (c["global_head_dim"], c["num_global_key_value_heads"]) if wide else (c["head_dim"], c["num_key_value_heads"])
        a, b, q = f"blk.{l}.", f"model.layers.{l}.", c["num_attention_heads"]
        matrix(a + "attn_q.weight", b + "self_attn.q_proj.weight", q * d, h)
        matrix(a + "attn_k.weight", b + "self_attn.k_proj.weight", k * d, h)
        if not wide:
            matrix(a + "attn_v.weight", b + "self_attn.v_proj.weight", k * d, h)
        matrix(a + "attn_output.weight", b + "self_attn.o_proj.weight", h, q * d)
        for x, shape in (("gate", (c["intermediate_size"], h)), ("up", (c["intermediate_size"], h)), ("down", (h, c["intermediate_size"]))):
            matrix(f"{a}ffn_{x}.weight", f"{b}mlp.{x}_proj.weight", *shape)
        matrix(a + "ffn_gate_up_exps.weight", b + "experts.gate_up_proj", n, 2 * i, h)
        matrix(a + "ffn_down_exps.weight", b + "experts.down_proj", n, h, i)
        small(a + "attn_q_norm.weight", b + "self_attn.q_norm.weight", r.uniform(0.5, 1.5, d))
        small(a + "attn_k_norm.weight", b + "self_attn.k_norm.weight", r.uniform(0.5, 1.5, d))
        for x, there in (
            ("attn_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm"), ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"), ("post_ffw_norm_1", "post_feedforward_layernorm_1"),
            ("post_ffw_norm_2", "post_feedforward_layernorm_2"), ("pre_ffw_norm_2", "pre_feedforward_layernorm_2"),
        ):  # fmt: skip
            small(f"{a}{x}.weight", f"{b}{there}.weight", r.uniform(0.5, 1.5, h))
        small(a + "ffn_gate_inp.weight", b + "router.proj.weight", r.normal(0, 1, (n, h)))
        small(a + "ffn_gate_inp.scale", b + "router.scale", r.uniform(0.5, 1.5, h))
        small(a + "ffn_down_exps.scale", b + "router.per_expert_scale", r.uniform(0.5, 1.5, n))
        small(a + "layer_output_scale.weight", b + "layer_scalar", [r.uniform(0.7, 1.2)])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    (folder / "config.json").write_text(json.dumps(dict(model_type="gemma4", text_config=dict(c, model_type="gemma4_text"))))
    return out


def reference(weights):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    m = Gemma4ForCausalLM(Gemma4TextConfig(**config(), attn_implementation="eager")).float().eval()
    state = {k: torch.tensor(v) for k, v in weights.items()}
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, extra = m.load_state_dict(state, strict=False)
    assert not extra and not missing, (missing, extra)
    return m
