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


def talking(folder, field="clip.vision.projector_type"):
    """Lo que falta para conversar con él y para que vea: vocabulario, plantilla y una vista de tres capas, que devuelve en transformers."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    marks = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|image>", "<image|>", "<|image|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"]
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate([*marks, *letters])}, merges=[]))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.add_special_tokens(marks)
    tok.save(str(folder / "tokenizer.json"))
    (folder / "chat_template.jinja").write_text(
        "{% for m in messages %}<|turn>{{ 'model' if m['role'] == 'assistant' else m['role'] }}\n{{ m['content'] | trim }}<turn|>\n{% endfor %}{% if add_generation_prompt %}<|turn>model\n{% endif %}"
    )
    cfg = json.loads((folder / "config.json").read_text())
    cfg["text_config"]["use_bidirectional_attention"] = "vision"
    cfg["eos_token_id"] = [1, 4]
    (folder / "config.json").write_text(json.dumps(cfg))
    return sight(folder / "model-mmproj.gguf", config()["hidden_size"], field)


def sight(path, out, field="clip.vision.projector_type", wide=128, inner=208, layers=3, heads=8):
    """Escribe un ``mmproj`` de Gemma 4 con pesos al azar. Devuelve una función que mira con transformers."""
    import torch
    from gguf import GGMLQuantizationType, GGUFWriter
    from transformers.models.gemma4 import configuration_gemma4, modeling_gemma4

    cfg = configuration_gemma4.Gemma4VisionConfig(hidden_size=wide, intermediate_size=inner, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads, head_dim=wide // heads, position_embedding_size=256, standardize=True)
    cfg._attn_implementation = "eager"
    model = modeling_gemma4.Gemma4VisionModel(cfg).float().eval()
    r, have = np.random.default_rng(0), model.state_dict()
    short = lambda a: (a.astype(np.float32).view(np.uint32) >> 16 << 16).view(np.float32)  # noqa: E731 - lo que cabe en BF16
    for name, v in have.items():
        if v.is_floating_point() and "inv_freq" not in name:
            v.copy_(torch.tensor(short(r.uniform(0.8, 1.2, v.shape) if "norm" in name or "scale" in name else r.normal(0, 0.1, v.shape))))
    last = short(r.normal(0, 0.1, (out, wide)))
    w = GGUFWriter(str(path), "clip")
    w.add_string(field, "gemma4v")
    for key, n in dict(patch_size=16, embedding_length=wide, feed_forward_length=inner, block_count=layers, projection_dim=out).items():
        w.add_uint32("clip.vision." + key, n)
    w.add_uint32("clip.vision.attention.head_count", heads)

    def put(name, a):
        a = np.ascontiguousarray(a, np.float32)
        if ".blk." in name and a.ndim == 2 or name.startswith("mm."):
            w.add_tensor(name, (a.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8), raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(name, a)

    get = lambda name: have[name].numpy()  # noqa: E731
    put("v.patch_embd.weight", get("patch_embedder.input_proj.weight").reshape(wide, 16, 16, 3).transpose(0, 3, 1, 2))
    put("v.position_embd.weight", get("patch_embedder.position_embedding_table"))
    put("v.std_bias", get("std_bias"))
    put("v.std_scale", get("std_scale"))
    put("mm.input_projection.weight", last)
    names = dict(attn_q="self_attn.q_proj.linear", attn_k="self_attn.k_proj.linear", attn_v="self_attn.v_proj.linear", attn_out="self_attn.o_proj.linear")
    names |= dict(ffn_gate="mlp.gate_proj.linear", ffn_up="mlp.up_proj.linear", ffn_down="mlp.down_proj.linear", attn_q_norm="self_attn.q_norm", attn_k_norm="self_attn.k_norm")
    names |= dict(ln1="input_layernorm", attn_post_norm="post_attention_layernorm", ln2="pre_feedforward_layernorm", ffn_post_norm="post_feedforward_layernorm")
    for l in range(layers):
        for a, b in names.items():
            put(f"v.blk.{l}.{a}.weight", get(f"encoder.layers.{l}.{b}.weight"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    def look(image):
        """``image`` ya mide un número entero de casillas."""
        cols, rows = (n // 16 for n in image.size)
        x = torch.tensor(np.asarray(image, np.float32) / 255).reshape(rows, 16, cols, 16, 3).permute(0, 2, 1, 3, 4).reshape(1, rows * cols, -1)
        y, x_at = np.divmod(np.arange(rows * cols), cols)
        with torch.no_grad():
            seen = model(x, torch.tensor(np.stack([x_at, y], -1))[None]).last_hidden_state
        seen = seen / (seen.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        return (seen @ torch.tensor(last).T).numpy()

    return look
