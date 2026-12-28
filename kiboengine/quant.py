"""Modelos de expertos en GGUF con pesos de 4, 5 o 6 bits, los formatos «K» de llama.cpp.

Los pesos se multiplican tal como vienen en el archivo. Al escribir, la entrada pasa a enteros de 16 bits, con un
error menor que el de guardarla en BF16. Solo los expertos elegidos se leen del disco.
"""

import ctypes

import numpy as np

from .core.store import Packed
from .swarm import Swarm

NAMES = dict(q="attn_q", k="attn_k", v="attn_v", o="attn_output")


class Quant(Swarm):
    def __init__(self, root, *, gpu_mib=0, hold=None, **options):
        self.gpu_mib = gpu_mib  # la tarjeta aún no calcula estos formatos
        super().__init__(root, gpu_mib=0, **options)

    def load_layer(self, l):
        p, info, g = f"blk.{l}.", self.files.info, self.family
        out = {}
        shapes = dict(q=(self.q * self.d, self.h), k=(self.k * self.d, self.h), v=(self.k * self.d, self.h), o=(self.h, self.q * self.d))
        for name, long in NAMES.items():
            key = f"{p}{long}.weight"
            if key not in info or info[key][2] != shapes[name]:
                raise ValueError(f"Falta {key} o tiene otra forma")
            out[name] = self.packed(key), self.floats(f"{p}{long}.bias") if f"{p}{long}.bias" in info else None
        out.update(
            sinks=np.full(self.q, -1e30, np.float32), norm1=self.floats(p + "attn_norm.weight"), norm2=self.floats(p + "ffn_norm.weight"),
            router=self.floats(p + "ffn_gate_inp.weight"), router_bias=np.zeros(self.experts, np.float32), experts=g.expert_table(info, l), extras=[],
        )  # fmt: skip
        for name in ("q_norm", "k_norm"):
            if (key := f"{p}attn_{name}.weight") in info:
                out[name] = self.floats(key)
        codes = [Packed.CODES[info[f"{p}{n}.weight"][3]] for n in g.packs]
        out["format"] = sum(c << 8 * (i + 1) for i, c in enumerate(codes))  # para el núcleo: compuerta, valor y salida
        for path in {path for row in out["experts"] for path, _, _ in row}:
            self.number(path)
        return out

    def load_tail(self):
        info = self.files.info
        self.norm, self.output = self.floats("output_norm.weight"), None
        self.head_key = "output.weight" if "output.weight" in info else "token_embd.weight"
        self.head = self.packed(self.head_key)
        table = info["token_embd.weight"]
        if table[3] not in ("Q4_K", "Q5_K", "Q6_K") or table[2] != (self.head.shape[0], self.h):
            raise ValueError("Tabla de palabras con una forma o un formato no admitidos")

    def embedding(self, tokens):
        """Solo las filas pedidas: la tabla completa no ocupa RAM."""
        path, at, (rows, cols), kind = self.files.info["token_embd.weight"]
        ids, place = np.unique(np.asarray(tokens), return_inverse=True)
        if ids[0] < 0 or ids[-1] >= rows:
            raise ValueError("Token fuera del vocabulario")
        size = self.files.size("token_embd.weight") // rows
        raw = np.concatenate([p.copy() for p in self.pull([(path, at + int(t) * size, size) for t in ids])])
        out = np.empty((len(ids), cols), np.float32)
        self.lib.kibo_lines(raw.ctypes.data, len(ids), cols, Packed.CODES[kind], out.ctypes.data)
        return out[place.reshape(-1)]

    def linear(self, x, weight, bias=None):
        return self.linears(x, (weight, bias))[0]

    def linears(self, x, *pairs):
        """Productos con la misma entrada. Las matrices del mismo formato van en un solo reparto entre hilos."""
        x = np.ascontiguousarray(x, np.float32)
        out = [np.empty((len(x), w.shape[0]), np.float32) for w, _ in pairs]
        for code in dict.fromkeys(w.code for w, _ in pairs):
            some = [(w, y) for (w, _), y in zip(pairs, out, strict=True) if w.code == code]
            n = len(some)
            rows = (ctypes.c_ssize_t * n)(*(w.shape[0] for w, _ in some))
            data, places = (ctypes.c_void_p * n)(*(w.address for w, _ in some)), (ctypes.c_void_p * n)(*(y.ctypes.data for _, y in some))
            self.lib.kibo_products(self.engine[1], x.ctypes.data, len(x), x.shape[1], n, data, rows, places, code)
        return [y if b is None else np.add(y, b, y) for y, (_, b) in zip(out, pairs, strict=True)]

    def job_format(self, l, single):
        return (6 if single else 5) | self.layers[l]["format"]
