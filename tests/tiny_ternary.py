"""Un Qwen3.5 diminuto con pesos de tres valores girados, y su cálculo de referencia en FP64 con numpy."""

import json

import gguf
import numpy as np

H, MID, HEADS, GROUPS, HEAD, HK, HV, D, WORDS, LAYERS = 1024, 2048, 4, 2, 256, 4, 8, 128, 512, 4
TURN, THETA, EPS = 64, 1e7, 1e-6
LINEAR = [True, True, False, True]


def hadamard(n=1024):
    m = np.ones((1, 1))
    while len(m) < n:
        m = np.block([[m, m], [m, -m]])
    return m / np.sqrt(n)


def write(folder, plain=None, seed=0):
    """``plain``: otra carpeta donde guardar lo mismo en FP32. Devuelve los pesos tal como se usan, sin girar."""
    r, out = np.random.default_rng(seed), {}
    both, wide, mix = (2 * HK + HV) * D, HV * D, hadamard()
    signs = {w: r.choice([-1, 1], w) for w in (H, MID)}
    files = [gguf.GGUFWriter(str(folder / "tiny.gguf"), "qwen35")]
    if plain:
        files.append(gguf.GGUFWriter(str(plain / "tiny.gguf"), "qwen35"))
    turned = []

    def small(name, x, half=False):
        x = x.astype(np.float32)
        out[name] = x.astype(np.float16).astype(np.float64) if half else x.astype(np.float64)
        for f in files:
            f.add_tensor(name, x.astype(np.float16) if half else x)

    def big(name, rows, cols, last=False):
        trits = r.integers(-1, 2, (rows, cols)).astype(np.float32)
        scale = np.repeat(r.uniform(0.5, 1.5, (rows, cols // 256)).astype(np.float32) * 1.2 / np.sqrt(cols), 256, 1)
        kind = gguf.GGMLQuantizationType.TQ1_0
        data = gguf.quants.quantize(trits * scale, kind)
        w = gguf.quants.dequantize(data, kind)
        files[0].add_tensor(name, data, raw_dtype=kind)
        for f in files[1:]:
            f.add_tensor(name, w)
        turned.append(name)
        # W_f = W·H·D, así que W = W_f·D·H
        out[name] = ((w * signs[cols]).reshape(rows, -1, 1024) @ mix).reshape(rows, cols).astype(np.float64)

    def packed(name, kind, size):
        """Q3_K y Q2_K con bytes al azar: cualquier contenido es válido salvo las escalas en media precisión."""
        data = r.integers(0, 256, (WORDS, H // 256, size), np.uint8)
        n = 2 if size == 110 else 4
        data[..., -n:] = r.uniform(0.001, 0.003, (*data.shape[:2], n // 2)).astype(np.float16).view(np.uint8)
        data = data.reshape(WORDS, -1)
        for f in files:
            f.add_tensor(name, data, raw_dtype=kind)
        out[name] = gguf.quants.dequantize(data, kind).astype(np.float64)

    T = gguf.GGMLQuantizationType
    packed("token_embd.weight", T.Q2_K, 84)
    packed("output.weight", T.Q3_K, 110)
    small("output_norm.weight", r.uniform(0.5, 1.5, H))
    for l, linear in enumerate(LINEAR):
        p = f"blk.{l}."
        small(p + "attn_norm.weight", r.uniform(0.5, 1.5, H))
        small(p + "post_attention_norm.weight", r.uniform(0.5, 1.5, H))
        if linear:
            big(p + "attn_qkv.weight", both, H), big(p + "attn_gate.weight", wide, H), big(p + "ssm_out.weight", H, wide)
            small(p + "ssm_a", -np.exp(r.uniform(-3, 0, HV))), small(p + "ssm_dt.bias", r.uniform(-3, 0, HV))
            small(p + "ssm_alpha.weight", r.normal(0, 0.02, (HV, H)), True), small(p + "ssm_beta.weight", r.normal(0, 0.02, (HV, H)), True)
            small(p + "ssm_conv1d.weight", r.normal(0, 0.6, (both, 4))), small(p + "ssm_norm.weight", r.uniform(0.5, 1.5, D))
        else:
            big(p + "attn_q.weight", 2 * HEADS * HEAD, H), big(p + "attn_k.weight", GROUPS * HEAD, H)
            big(p + "attn_v.weight", GROUPS * HEAD, H), big(p + "attn_output.weight", H, HEADS * HEAD)
            small(p + "attn_q_norm.weight", r.uniform(0.5, 1.5, HEAD)), small(p + "attn_k_norm.weight", r.uniform(0.5, 1.5, HEAD))
        big(p + "ffn_gate.weight", MID, H), big(p + "ffn_up.weight", MID, H), big(p + "ffn_down.weight", H, MID)
    for f in files:
        f.add_block_count(LAYERS), f.add_context_length(4096), f.add_embedding_length(H), f.add_feed_forward_length(MID)
        f.add_head_count(HEADS), f.add_head_count_kv(GROUPS), f.add_layer_norm_rms_eps(EPS), f.add_key_length(HEAD), f.add_value_length(HEAD)
        f.add_rope_dimension_count(TURN), f.add_rope_freq_base(THETA), f.add_array("qwen35.rope.dimension_sections", [11, 11, 10, 0])
        for k, v in dict(conv_kernel=4, state_size=D, group_count=HK, time_step_rank=HV, inner_size=HV * D).items():
            f.add_uint32("qwen35.ssm." + k, v)
        f.add_array("qwen35.attention.recurrent_layers", LINEAR)
        p = "prism.hadamard."
        f.add_uint32(p + "version", 1), f.add_uint32(p + "block_size", 1024), f.add_string(p + "transform", "normalized-sylvester-walsh-hadamard")
        f.add_string(p + "axis", "input-last-dimension"), f.add_string(p + "sign_mode", "explicit-post"), f.add_array(p + "weight_names", turned)
        f.add_array(p + "sign_widths", list(signs)), f.add_array(p + "sign_values", np.concatenate(list(signs.values())).tolist())
        f.add_bool(p + "gdn_v_grouped", True)
        f.add_tokenizer_model("gpt2"), f.add_tokenizer_pre("qwen2"), f.add_token_list([f"t{i}" for i in range(WORDS)])
        f.add_token_types([1] * WORDS), f.add_token_merges(["t 1"]), f.add_eos_token_id(1)
        f.write_header_to_file(), f.write_kv_data_to_file(), f.write_tensors_to_file(), f.close()
    text = dict(hidden_size=H, num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=GROUPS, head_dim=HEAD)
    text |= dict(intermediate_size=MID, hidden_act="silu", rms_norm_eps=EPS, max_position_embeddings=4096, partial_rotary_factor=TURN / HEAD)
    text |= dict(rope_parameters=dict(rope_type="default", rope_theta=THETA, partial_rotary_factor=TURN / HEAD), linear_conv_kernel_dim=4)
    text |= dict(linear_key_head_dim=D, linear_value_head_dim=D, linear_num_key_heads=HK, linear_num_value_heads=HV)
    text |= dict(layer_types=["linear_attention" if x else "full_attention" for x in LINEAR], vocab_size=WORDS)
    (folder / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", text_config=text)), "utf-8")
    return out


def reference(w, ids):
    """Puntuaciones de cada posición, con las fórmulas tal como se publican."""
    silu, sigmoid = lambda x: x / (1 + np.exp(-x)), lambda x: 1 / (1 + np.exp(-x))
    rms = lambda x, s: x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * s  # noqa: E731
    x, n = w["token_embd.weight"][ids], len(ids)
    angle = np.arange(n)[:, None] / THETA ** (np.arange(0, TURN, 2) / TURN)
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]

    def spin(v):
        a, b, rest = v[..., : TURN // 2], v[..., TURN // 2 : TURN], v[..., TURN:]
        return np.concatenate((a * cos - b * sin, b * cos + a * sin, rest), -1)

    for l, linear in enumerate(LINEAR):
        g = lambda k: w[f"blk.{l}.{k}"]  # noqa: B023, E731
        y = rms(x, g("attn_norm.weight"))
        if linear:
            raw = np.concatenate((np.zeros((3, (2 * HK + HV) * D)), y @ g("attn_qkv.weight").T))
            c = silu(sum(raw[i : i + n] * g("ssm_conv1d.weight")[:, i] for i in range(4)))
            q, k, v = c[:, : HK * D].reshape(n, HK, D), c[:, HK * D : 2 * HK * D].reshape(n, HK, D), c[:, 2 * HK * D :].reshape(n, HV, D)
            q, k = (a / np.sqrt((a * a).sum(-1, keepdims=True) + EPS) for a in (q, k))
            q, k = np.tile(q, (1, HV // HK, 1)), np.tile(k, (1, HV // HK, 1))
            fade = np.exp(np.logaddexp(0, y @ g("ssm_alpha.weight").T + g("ssm_dt.bias")) * g("ssm_a"))
            beta, S, o = sigmoid(y @ g("ssm_beta.weight").T), np.zeros((HV, D, D)), []
            for t in range(n):
                S *= fade[t][:, None, None]
                more = (v[t] - np.einsum("hik,hi->hk", S, k[t])) * beta[t][:, None]
                S += k[t][:, :, None] * more[:, None]
                o.append(np.einsum("hik,hi->hk", S, q[t]) / np.sqrt(D))
            o = rms(np.stack(o), g("ssm_norm.weight")) * silu((y @ g("attn_gate.weight").T).reshape(n, HV, D))
            o = o.reshape(n, HV // HK, HK, D).transpose(0, 2, 1, 3).reshape(n, -1)  # las cabezas del mismo grupo, juntas
            x = x + o @ g("ssm_out.weight").T
        else:
            raw = (y @ g("attn_q.weight").T).reshape(n, HEADS, 2, HEAD)
            q = spin(rms(raw[:, :, 0], g("attn_q_norm.weight")))
            k = spin(rms((y @ g("attn_k.weight").T).reshape(n, GROUPS, HEAD), g("attn_k_norm.weight")))
            v = (y @ g("attn_v.weight").T).reshape(n, GROUPS, HEAD)
            k, v = (np.repeat(a, HEADS // GROUPS, 1) for a in (k, v))
            s = np.einsum("thd,shd->hts", q, k) / np.sqrt(HEAD) + np.triu(np.full((n, n), -np.inf), 1)
            s = np.exp(s - s.max(-1, keepdims=True))
            o = np.einsum("hts,shd->thd", s / s.sum(-1, keepdims=True), v) * sigmoid(raw[:, :, 1])
            x = x + o.reshape(n, -1) @ g("attn_output.weight").T
        y = rms(x, g("post_attention_norm.weight"))
        x = x + (silu(y @ g("ffn_gate.weight").T) * (y @ g("ffn_up.weight").T)) @ g("ffn_down.weight").T
    return rms(x, w["output_norm.weight"]) @ w["output.weight"].T
