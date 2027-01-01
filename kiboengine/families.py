"""Fichas de las familias de modelos con expertos que sabe ejecutar Enjambre.

Una ficha describe el modelo: dimensiones, nombres de los pesos, normalizaciones, forma de elegir
expertos y formato de estos. El motor no contiene condiciones por modelo. Para añadir una familia
se escribe una clase aquí y se compara con su implementación de referencia en las pruebas.
"""

import json
import math
from pathlib import Path

import numpy as np

from .core.gguf import packed


class Family:
    """Lo común a las familias admitidas: atención con RoPE y RMSNorm, y una mezcla por capa."""

    needed = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_experts_per_tok")
    needed += ("rms_norm_eps", "max_position_embeddings")
    kind = 0  # formato del experto en el motor nativo
    multiple = 8
    opens = False  # la plantilla de conversación ya escribe la apertura del razonamiento
    harmony = False  # formato de conversación de gpt-oss
    router, router_bias = "mlp.gate.weight", None
    sinks = None
    # Valores que config.json puede omitir. Son los de transformers para cada familia.
    defaults = {}

    def __init__(self, cfg):
        c = self.cfg = {**self.defaults, **{k: v for k, v in cfg.items() if v is not None}}
        missing = [k for k in self.needed if k not in c]
        if missing:
            raise ValueError(f"config.json no indica {', '.join(missing)}")
        self.hidden, self.layers = c["hidden_size"], c["num_hidden_layers"]
        self.heads = c["num_attention_heads"]
        self.groups = c.get("num_key_value_heads") or self.heads
        self.head = c.get("head_dim") or self.hidden // self.heads
        self.eps = c["rms_norm_eps"]
        self.limit = c["max_position_embeddings"]
        self.window = [None] * self.layers
        self.top = c["num_experts_per_tok"]
        self.setup(c)
        if self.hidden % self.multiple or self.inner % self.multiple or self.head % 8:
            raise ValueError("Dimensiones no admitidas por el motor nativo")

    def shape(self, l):
        """(grupos, dimensión) de la atención de una capa."""
        return self.groups, self.head

    def rooms(self):
        """(grupos, dimensión, ventana) de la memoria de cada capa."""
        return [(self.groups, self.head, w) for w in self.window]

    def memory(self):
        from .core.cache import Memory

        return [Memory(*room) for room in self.rooms()]

    def norm_queries(self, w, q, k, rms):
        """Normalización propia de consultas y claves, ya separadas por cabezas o no."""
        return q, k

    def streamed(self, name):
        """Pesos que se leen del SSD. El resto se queda siempre en RAM."""
        return ".mlp.experts." in name

    def choose(self, logits):
        """Expertos por token y su peso en la suma."""
        raise NotImplementedError

    @staticmethod
    def best(logits, top):
        return np.argpartition(-logits, top - 1, -1)[:, :top]


class GptOss(Family):
    """Expertos MXFP4 empaquetados por capa, sumideros en la atención y ventana alterna."""

    multiple, harmony = 32, True
    router, router_bias = "mlp.router.weight", "mlp.router.bias"
    sinks = "self_attn.sinks"
    defaults = dict(rms_norm_eps=1e-5, max_position_embeddings=131072, rope_theta=150000.0)
    parts = ("gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales")

    def setup(self, c):
        self.inner, self.experts = c["intermediate_size"], c["num_local_experts"]
        # Sin valor explícito, transformers usa atención completa cuando no hay layer_types.
        kinds = c.get("layer_types") or ["full_attention"] * self.layers
        self.window = [c["sliding_window"] if t == "sliding_attention" else None for t in kinds]

    def streamed(self, name):
        return ".mlp.experts." in name and name.endswith(self.parts)

    def expert_table(self, info, l):
        """[experto][matriz] -> (archivo, posición, bytes)."""
        base = f"model.layers.{l}.mlp.experts."
        h, i, n = self.hidden, self.inner, self.experts
        shapes = (n, 2 * i, h // 32, 16), (n, 2 * i, h // 32), (n, h, i // 32, 16), (n, h, i // 32)
        for part, shape in zip(self.parts, shapes, strict=True):
            if info[base + part][2] != shape or info[base + part][3] != "U8":
                raise ValueError(f"Experto con forma inesperada: {base + part}")
        sizes = [math.prod(s[1:]) for s in shapes]
        where = [info[base + part][:2] for part in self.parts]
        return [[(path, at + e * size, size) for (path, at), size in zip(where, sizes, strict=True)] for e in range(n)]

    def extras(self, reader, l):
        """Sesgos de cada experto. Se quedan siempre en RAM."""
        base = f"model.layers.{l}.mlp.experts."
        return [reader.floats(base + "gate_up_proj_bias"), reader.floats(base + "down_proj_bias")]

    def choose(self, logits):
        ids = self.best(logits, self.top)
        top = np.take_along_axis(logits, ids, -1)
        top = np.exp(top - top.max(-1, keepdims=True))
        return ids, top / top.sum(-1, keepdims=True)


class SwiGlu(Family):
    """Expertos BF16 guardados uno a uno: compuerta, valor y salida."""

    kind = 1
    names = ("gate_proj", "up_proj", "down_proj")

    def setup(self, c):
        self.experts = c.get("num_experts") or c["num_local_experts"]
        self.inner = c.get("moe_intermediate_size") or c["intermediate_size"]
        self.normalize = bool(c.get("norm_topk_prob", False))
        if c.get("hidden_act", "silu") != "silu":
            raise ValueError("Solo se admiten expertos con SiLU")

    def expert_table(self, info, l):
        h, i = self.hidden, self.inner
        table = []
        for e in range(self.experts):
            row = []
            for name, shape in zip(self.names, ((i, h), (i, h), (h, i)), strict=True):
                key = f"model.layers.{l}.mlp.experts.{e}.{name}.weight"
                if key not in info:
                    raise ValueError(f"Falta {key}")
                path, at, found, dtype = info[key]
                if found != shape or dtype != "BF16":
                    raise ValueError(f"Experto con forma o precisión inesperada: {key}")
                row.append((path, at, 2 * h * i))
            table.append(row)
        return table

    def extras(self, reader, l):
        return []

    def choose(self, logits):
        chance = np.exp(logits - logits.max(-1, keepdims=True))
        chance /= chance.sum(-1, keepdims=True)
        ids = self.best(logits, self.top)
        top = np.take_along_axis(chance, ids, -1)
        return ids, top / top.sum(-1, keepdims=True) if self.normalize else top


class Qwen3Moe(SwiGlu):
    """Qwen3-MoE: consultas y claves normalizadas por cabeza."""

    defaults = dict(rms_norm_eps=1e-6, max_position_embeddings=32768, rope_theta=10000.0, num_experts_per_tok=8)

    def setup(self, c):
        super().setup(c)
        if c.get("mlp_only_layers") or c.get("decoder_sparse_step", 1) != 1:
            raise ValueError("Solo se admite Qwen3-MoE con expertos en todas las capas")
        if c.get("use_sliding_window"):
            raise ValueError("Qwen3-MoE con ventana deslizante no está admitido")

    def norm_queries(self, w, q, k, rms):
        return tuple(rms(x.reshape(len(x), -1, self.head), w[n]).reshape(len(x), -1) for x, n in ((q, "q_norm"), (k, "k_norm")))


class PackedQwen3Moe(Qwen3Moe):
    """Qwen3-MoE en GGUF, con los formatos Q4_K, Q5_K o Q6_K. Cada matriz puede llevar el suyo."""

    kind, multiple = 5, 256
    packs = "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"

    def streamed(self, name):
        return name.endswith("_exps.weight")

    def expert_table(self, info, l):
        n, h, i, table = self.experts, self.hidden, self.inner, []
        for name, shape in zip(self.packs, ((n, i, h), (n, i, h), (n, h, i)), strict=True):
            key = f"blk.{l}.{name}.weight"
            if key not in info or info[key][2] != shape:
                raise ValueError(f"Falta {key} o tiene otra forma")
            path, at, _, kind = info[key]
            if kind not in ("Q4_K", "Q5_K", "Q6_K"):
                raise ValueError(f"Este GGUF usa pesos {kind} y solo se admiten Q4_K, Q5_K y Q6_K. Busca la versión Q4_K_S o Q4_K_M")
            size = packed(shape[1:], kind)
            table.append([(path, at + e * size, size) for e in range(n)])
        return [list(parts) for parts in zip(*table, strict=True)]


class Olmoe(SwiGlu):
    """OLMoE: consultas y claves normalizadas antes de separar las cabezas."""

    defaults = dict(rms_norm_eps=1e-5, max_position_embeddings=4096, rope_theta=10000.0, num_experts_per_tok=8)

    def setup(self, c):
        super().setup(c)
        if c.get("clip_qkv") is not None:
            raise ValueError("OLMoE con clip_qkv no está admitido")

    def norm_queries(self, w, q, k, rms):
        return rms(q, w["q_norm"]), rms(k, w["k_norm"])


class UnlimitedOcr(SwiGlu):
    """Unlimited-OCR: la primera capa no tiene expertos y las demás suman una parte fija. La imagen la mira ``vision.py``."""

    defaults = dict(rms_norm_eps=1e-6, rope_theta=10000.0, moe_layer_freq=1, scoring_func="softmax", routed_scaling_factor=1.0)

    def setup(self, c):
        self.first, self.last = c["first_k_dense_replace"], c["sliding_window_size"]
        c["num_experts"] = c["n_routed_experts"]
        super().setup(c)
        plain = not c.get("use_mla", True) and c["topk_method"] == "greedy" and c["moe_layer_freq"] == 1 and c["scoring_func"] == "softmax"
        if not plain or c["routed_scaling_factor"] != 1 or not c.get("n_shared_experts") or not 0 < self.first < self.layers:
            raise ValueError("Unlimited-OCR con una estructura no admitida")

    def expert_table(self, info, l):
        return super().expert_table(info, max(l, self.first))  # la primera capa nunca los pide

    def memory(self):
        from .ocr import Recent

        return [Recent(self.groups, self.head, self.last) for _ in range(self.layers)]


class Gemma4(Family):
    """Gemma 4 con expertos, en GGUF Q4_0. Dos tipos de atención con formas distintas."""

    kind, multiple = 2, 32
    defaults = dict(rms_norm_eps=1e-6, max_position_embeddings=131072)

    def __init__(self, cfg):
        c = {**cfg, **(cfg.get("text_config") or {})}
        c["num_experts_per_tok"] = c.get("top_k_experts")
        super().__init__(c)

    def setup(self, c):
        if not c.get("enable_moe_block") or c.get("hidden_size_per_layer_input") or c.get("num_kv_shared_layers"):
            raise ValueError("Solo se admite Gemma 4 con expertos, como la 26B")
        if c.get("hidden_activation") != "gelu_pytorch_tanh" or c.get("attention_bias"):
            raise ValueError("Gemma 4 con una activación o sesgos no admitidos")
        self.experts, self.inner, self.dense = c["num_experts"], c["moe_intermediate_size"], c["intermediate_size"]
        self.wide = [t == "full_attention" for t in c["layer_types"]]  # capas que ven toda la conversación
        self.window = [None if w else c["sliding_window"] for w in self.wide]
        self.global_head = c.get("global_head_dim") or self.head
        self.global_groups = c.get("num_global_key_value_heads") or self.groups
        self.same = bool(c.get("attention_k_eq_v"))  # las capas globales usan las claves como valores

    def shape(self, l):
        """(grupos, dimensión) de la atención de una capa."""
        return (self.global_groups, self.global_head) if self.wide[l] else (self.groups, self.head)

    def rooms(self):
        return [(*self.shape(l), self.window[l]) for l in range(self.layers)]

    def streamed(self, name):
        return name.endswith("_exps.weight")

    def expert_table(self, info, l):
        n, h, i = self.experts, self.hidden, self.inner
        table = []
        for name, shape in (("ffn_gate_up_exps", (n, 2 * i, h)), ("ffn_down_exps", (n, h, i))):
            key = f"blk.{l}.{name}.weight"
            if key not in info or info[key][2:] != (shape, "Q4_0"):
                raise ValueError(f"Experto con forma o formato inesperado: {key}")
            path, at = info[key][:2]
            size = shape[1] * shape[2] // 32 * 18
            table.append([(path, at + e * size, size) for e in range(n)])
        return [list(parts) for parts in zip(*table, strict=True)]

    def extras(self, reader, l):
        return []

    def choose(self, logits):
        chance = np.exp(logits - logits.max(-1, keepdims=True))
        chance /= chance.sum(-1, keepdims=True)
        ids = self.best(logits, self.top)
        top = np.take_along_axis(chance, ids, -1)
        return ids, top / top.sum(-1, keepdims=True)


class Qwen35(Family):
    """Qwen3.5/3.8 denso con pesos de tres valores, en GGUF TQ1_0, como Loyal 6GB. Sin expertos: usa todo en cada palabra."""

    kind, multiple, opens = 4, 256, True
    defaults = dict(rms_norm_eps=1e-6, max_position_embeddings=262144, num_experts_per_tok=0)

    def __init__(self, cfg):
        super().__init__({**cfg, **(cfg.get("text_config") or {})})

    def setup(self, c):
        self.inner, self.experts = c["intermediate_size"], 0
        rope = c["rope_parameters"]
        if c.get("num_experts") or c.get("hidden_act") != "silu" or c.get("attention_bias") or rope.get("rope_type") != "default":
            raise ValueError("Qwen3.5 con una estructura no admitida")
        self.mixing(c)

    def mixing(self, c):
        """Qué capas usan atención lineal, sus medidas, y cómo se marca la posición en las demás."""
        rope = c["rope_parameters"]
        self.linear = [t == "linear_attention" for t in c["layer_types"]]
        self.state, self.state_groups, self.state_heads = c["linear_value_head_dim"], c["linear_num_key_heads"], c["linear_num_value_heads"]
        if c["linear_key_head_dim"] != self.state or c["linear_conv_kernel_dim"] != 4 or self.state % 16 or self.state > 512:
            raise ValueError("Atención lineal con una forma no admitida")
        self.turn = int(self.head * rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1)))
        self.theta = rope["rope_theta"]

    def rooms(self):
        return [(0 if x else self.groups, self.head, None) for x in self.linear]

    def streamed(self, name):
        return False


class Qwen35Moe(PackedQwen3Moe):
    """Qwen3.5/3.6 con expertos, en GGUF. Tres de cada cuatro capas usan atención lineal, y un experto fijo atiende a todas las palabras."""

    opens = True
    defaults = dict(rms_norm_eps=1e-6, max_position_embeddings=32768, num_experts_per_tok=8, num_experts=256, moe_intermediate_size=512, norm_topk_prob=True)

    def __init__(self, cfg):
        super().__init__({**cfg, **(cfg.get("text_config") or {})})

    def setup(self, c):
        super().setup(c)
        if not c.get("gguf"):
            raise ValueError("Qwen3.5 con expertos solo se admite en GGUF, con pesos Q4_K, Q5_K, Q6_K o Q8_0")
        Qwen35.mixing(self, c)
        self.shared = c.get("shared_expert_intermediate_size") or self.inner
        self.sections = (c.get("rope_parameters") or {}).get("mrope_section") or (11, 11, 10)
        if self.shared % 256 or self.state_heads * self.state % 256:
            raise ValueError("Dimensiones no admitidas por el motor nativo")

    def rooms(self):
        return [(0 if x else self.groups, self.head, None) for x in self.linear]

    def memory(self):
        from .core.cache import Memory

        return [None if x else Memory(self.groups, self.head, None) for x in self.linear]


FAMILIES = {"qwen3_5_moe": Qwen35Moe, "qwen3_5_moe_text": Qwen35Moe, "gemma4": Gemma4, "gpt_oss": GptOss, "qwen3_moe": Qwen3Moe, "olmoe": Olmoe, "qwen3_5": Qwen35, "unlimited_ocr": UnlimitedOcr}


def read_config(root):
    """config.json. Con pesos GGUF, en la carpeta o enlazados desde otra, añade ``gguf``: algunas familias existen en los dos formatos."""
    from .core.store import gguf_file
    from .papers import papers

    root = Path(root)
    cfg = json.loads((papers(root) / "config.json").read_text(encoding="utf-8"))
    if gguf_file(root):
        cfg["gguf"] = True
    return cfg


def family(cfg):
    name = cfg.get("model_type")
    if name not in FAMILIES:
        raise ValueError(f"Enjambre no conoce la familia {name}. Admite: {', '.join(FAMILIES)}")
    if name == "qwen3_moe" and cfg.get("gguf"):
        return PackedQwen3Moe(cfg)
    return FAMILIES[name](cfg)
