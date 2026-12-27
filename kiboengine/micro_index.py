"""Índice de KiboMicro para un modelo gpt-oss: dónde está cada tensor. No copia ni cambia pesos."""

import struct
from pathlib import Path

import numpy as np

from .core.store import Checkpoint
from .families import family, read_config
from .swarm import yarn

ATTENTION = [f"self_attn.{x}_proj.{y}" for x in "qkvo" for y in ("weight", "bias")]
EXPERTS = [f"mlp.experts.{x}_{y}" for x in ("gate_up_proj", "down_proj") for y in ("blocks", "scales", "bias")]
LAYER = [*ATTENTION, "self_attn.sinks", "input_layernorm.weight", "post_attention_layernorm.weight"]
LAYER += ["mlp.router.weight", "mlp.router.bias", *EXPERTS]


def build(root, out, context):
    cfg, files = read_config(root), Checkpoint(root)
    f, info, paths = family(cfg), files.info, []
    if not f.harmony:
        raise ValueError("KiboMicro solo admite gpt-oss")
    rope, scale = yarn(f.cfg)
    head = "lm_head.weight" if "lm_head.weight" in info else "model.embed_tokens.weight"

    def place(key):
        if key not in info:
            return struct.pack("<iiQ", -9, 0, 0)
        path, offset, _, kind = info[key]
        if path not in paths:
            paths.append(path)
        return struct.pack("<iiQ", paths.index(path), {"F32": 0, "BF16": 1, "U8": 2}[kind], offset)

    vocab = info[head][2][0]
    shape = (0x4F42494B, 1, f.hidden, f.inner, f.layers, f.heads, f.groups, f.head, f.experts, f.top, vocab, context)
    data = struct.pack("<12i2f", *shape, f.eps, scale) + rope.astype("<f4").tobytes() + bytes(f.layers)
    data += bytes(-len(data) % 8)
    data += b"".join(place(k) for k in ("model.embed_tokens.weight", "model.norm.weight", head))
    data += b"".join(place(f"model.layers.{l}.{k}") for l in range(f.layers) for k in LAYER)
    data += np.array([w or 0 for w in f.window], "<i4").tobytes()
    files.close()
    Path(out).write_bytes(data)
    Path(f"{out}.files").write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    return len(data)
