"""Qwen3.5 y 3.6 con expertos, en GGUF: tres de cada cuatro capas llevan atención lineal.

Una capa lineal no guarda las palabras leídas: las resume en una matriz por cabeza, que siempre ocupa lo mismo. Los expertos se
leen del disco como en ``quant.py``. Además, cada capa tiene un experto fijo que atiende a todas las palabras y vive en la RAM.
"""

import ctypes

import numpy as np

from .core.native import Dense3, Layer
from .core.store import Packed
from .quant import Quant

PIECE = 512  # tokens que pasan juntos por una atención


class Hybrid(Quant):
    def __init__(self, root, **options):
        self.desk = None
        options["memo"] = None  # lo leído no se puede guardar por tramos: las capas lineales solo conservan el resumen final
        super().__init__(root, **options)

    def close(self):
        super().close()
        if self.desk:
            self.lib.kibo_desk_free(self.desk)
            self.desk = None

    def setup_rope(self, c):
        f = self.family
        self.rope_scale = 1.0
        self.inv = np.float32(1) / np.float32(f.theta) ** (np.arange(0, f.turn, 2, dtype=np.float32) / f.turn)

    def matrix(self, name, shape):
        if self.files.info.get(name, (0, 0, ()))[2] != shape:
            raise ValueError(f"Falta {name} o tiene otra forma")
        return self.packed(name), None

    def load_layer(self, l):
        self.desk = self.desk or self.lib.kibo_desk()
        f, info, p, h = self.family, self.files.info, f"blk.{l}.", self.h
        small = lambda name: np.ascontiguousarray(self.floats(p + name), np.float32)  # noqa: E731
        w = dict(norm1=small("attn_norm.weight"), norm2=small("post_attention_norm.weight"), router=small("ffn_gate_inp.weight"))
        d = Dense3(h=h, eps=self.eps, turn=f.turn, linear=f.linear[l], mid=0)
        if f.linear[l]:
            keys, wide = f.state_groups * f.state, f.state_heads * f.state
            asks, out = [("attn_qkv", 2 * keys + wide), ("attn_gate", wide)], "ssm_out"
            d.heads, d.groups, d.d = f.state_heads, f.state_groups, f.state
            names = dict(alpha="ssm_alpha.weight", beta="ssm_beta.weight", bias="ssm_dt.bias", decay="ssm_a", conv="ssm_conv1d.weight", head_norm="ssm_norm.weight")
        else:
            wide, keys = self.q * self.d, self.k * self.d
            asks, out = [("attn_q", 2 * wide), ("attn_k", keys), ("attn_v", keys)], "attn_output"
            d.heads, d.groups, d.d = self.q, self.k, self.d
            names = dict(q_norm="attn_q_norm.weight", k_norm="attn_k_norm.weight")
            w["sinks"] = np.full(self.q, -1e30, np.float32)
        d.wide = wide
        w["asks"] = [self.matrix(f"{p}{n}.weight", (rows, h)) for n, rows in asks]
        for i, (_, rows) in enumerate(asks):
            d.ask_rows[i] = rows
        for name, long in names.items():
            w[name] = small(long)
        if "conv" in w:
            w["conv"] = np.ascontiguousarray(w["conv"].T)  # por antigüedad y después por canal
        for name in (*names, "sinks"):
            if name in w:
                setattr(d, name, w[name].ctypes.data)
        w["o"] = self.matrix(f"{p}{out}.weight", (h, wide))
        for name, shape in (("gate", (f.shared, h)), ("up", (f.shared, h)), ("down", (h, f.shared))):
            w["fixed_" + name] = self.matrix(f"{p}ffn_{name}_shexp.weight", shape)
        w.update(fixed=small("ffn_gate_inp_shexp.weight").reshape(-1), router_bias=np.zeros(self.experts, np.float32), experts=f.expert_table(info, l), extras=[], mixer=d)
        codes = [Packed.CODES[info[f"{p}{n}.weight"][3]] for n in f.packs]
        w["format"] = sum(c << 8 * (i + 1) for i, c in enumerate(codes))
        for path in {path for row in w["experts"] for path, _, _ in row}:
            self.number(path)
        return w

    def forget(self):
        super().forget()
        f = self.family
        both = (2 * f.state_groups + f.state_heads) * f.state
        # Por capa lineal: los tres últimos tokens de la convolución y el resumen de cada cabeza.
        self.states = {l: (np.zeros((3, both), np.float32), np.zeros((f.state_heads, f.state, f.state), np.float32)) for l in range(self.n) if f.linear[l]}

    def memory_bytes(self, tokens):
        return super().memory_bytes(tokens) + sum(a.nbytes + b.nbytes for a, b in self.states.values())

    def attention(self, l, x):
        parts = [self.blend(l, x[a : a + PIECE], self.pos + a) for a in range(0, len(x), PIECE)]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def blend(self, l, x, start):
        w, n = self.layers[l], len(x)
        x, d = np.ascontiguousarray(x, np.float32), w["mixer"]
        raw = np.concatenate(self.linears(x, *w["asks"]), 1)
        if self.family.linear[l]:
            d.past, d.state = (a.ctypes.data for a in self.states[l])
        else:
            memory = self.memory[l]
            d.at = memory.room(start, n)
            d.keys, d.values, d.room = memory.keys.ctypes.data, memory.values.ctypes.data, memory.keys.shape[1]
            angle = np.arange(start, start + n, dtype=np.float32)[:, None] * self.inv
            cos, sin = np.cos(angle), np.sin(angle)
            d.cos, d.sin = cos.ctypes.data, sin.ctypes.data
        out = np.empty((n, d.wide), np.float32)
        self.lib.kibo_blend3(self.engine[1], ctypes.byref(d), self.desk, x.ctypes.data, raw.ctypes.data, n, out.ctypes.data)
        return self.linear(out, *w["o"])

    def fixed(self, l, x):
        """El experto que atiende a todas las palabras."""
        w = self.layers[l]
        x = np.ascontiguousarray(x, np.float32)
        gate, up = self.linears(x, w["fixed_gate"], w["fixed_up"])
        mid = np.empty_like(gate)
        self.lib.kibo_silu(gate.ctypes.data, up.ctypes.data, gate.size, mid.ctypes.data)
        share = 1 / (1 + np.exp(-(x @ w["fixed"])))
        return self.linear(mid, *w["fixed_down"]) * share[:, None]

    def mixture(self, l, x):
        return super().mixture(l, x) + self.fixed(l, x)

    # ----- Un solo token -----

    def prepare(self, l):
        w = self.layers[l]
        step = Layer(h=self.h, inner=self.i, experts=self.experts, top=self.top, eps=self.eps, form=w["format"] >> 8)
        for k, a in dict(x=self.state, mix=self.feed, ids=self.picked, weight=self.shares, ffn_norm=w["norm2"]).items():
            setattr(step, k, a.ctypes.data)
        return step

    def begin(self, l, step, soon):
        w = self.layers[l]
        self.state += self.attention(l, self.rms(self.state[None], w["norm1"]))[0]
        self.feed[:] = self.rms(self.state[None], w["norm2"])
        ids, shares = self.family.choose(self.feed @ w["router"].T)
        order = np.argsort(ids[0])
        self.picked[0], self.shares[0] = ids[0][order], shares[0][order]
        if soon:
            after = self.layers[l + 1]
            self.ahead_logits[:] = (self.rms(self.state[None], after["norm2"]) @ after["router"].T)[0]

    def meanwhile(self, l):
        return self.fixed(l, self.feed)[0]
