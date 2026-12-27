"""Pesos de un modelo de difusión que no cabe en memoria: se leen en orden, se usan y se sueltan.

Sirve al vídeo y a las imágenes. Un adaptador se suma a cada peso al usarlo, sin otra copia en el disco.
"""

import time

import torch
import torch.nn.functional as F

from .stream import AheadStore

SMALL = 64 * 1024  # pesos que se quedan siempre en la GPU
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def sigmas(steps, shift):
    """Niveles de ruido de un modelo de flujo, de 1 a 0."""
    return [shift * s / (1 + (shift - 1) * s) for s in (1 - i / steps for i in range(steps + 1))]


def bare(name):
    for p in PREFIXES:
        if name.startswith(p):
            return name[len(p) :]
    return name


def attend(q, k, v, work=1.5e12):
    """Atención por trozos: cada consulta es independiente, y así la GPU no se bloquea ni agota su memoria.

    Entran y salen como (lote, tokens, cabezas, dimensión)."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    size = max(256, int(work / (4 * k.shape[2] * k.shape[1] * k.shape[3])))
    out = torch.empty_like(q)
    for a, b in zip(q.split(size, 2), out.split(size, 2), strict=True):
        b.copy_(F.scaled_dot_product_attention(a, k, v))
    return out.transpose(1, 2).flatten(2)


class Weights:
    """``get`` entrega cada peso listo para usar. Quien hereda dice en ``order`` cuáles hay y en qué orden se usan."""

    title = "el modelo esperado"

    def __init__(self, path, adapter=None, *, device="cpu", dtype=torch.bfloat16, ram_bytes=None):
        self.device, self.dtype = torch.device(device), dtype
        self.store = AheadStore(path, ahead_mib=1024, ram_bytes=ram_bytes)
        self.adapter = None
        try:
            self.names = {bare(k): k for k in self.store.info}
            self.kept, self.wait, self.deltas = {}, 0.0, {}
            self.measure()
            if adapter:
                self.adapter = AheadStore(adapter, ahead_mib=128, ram_bytes=ram_bytes)
                self.read_adapter()
            wanted = self.order()
            extra, missing = self.surplus(set(self.names) - set(wanted)), set(wanted) - set(self.names)
            if extra or missing:
                raise ValueError(f"No es {self.title}: faltan {sorted(missing)[:2]}, sobran {sorted(extra)[:2]}")
            self.store.expect([self.names[k] for k in wanted])
            if self.adapter:
                self.adapter.expect([n for k in wanted if k in self.deltas for n in self.deltas[k][:2]])
        except BaseException:
            self.close()
            raise

    def measure(self):
        """Dimensiones del modelo a partir de las formas de sus pesos."""

    def order(self):
        raise NotImplementedError

    def surplus(self, names):
        """Pesos sin usar que delatan otro modelo."""
        return names

    def precise(self, name):
        """True si este peso se usa en FP32."""
        return False

    def shape(self, name):
        return self.store.info[self.names[name]].shape

    def read_adapter(self):
        """Empareja las matrices del adaptador con los pesos que modifican. No admite sobras."""
        info, parts = self.adapter.info, {}
        ends = {".lora_down.weight": 0, ".lora_A.weight": 0, ".lora_A.default.weight": 0}
        ends |= {".lora_up.weight": 1, ".lora_B.weight": 1, ".lora_B.default.weight": 1, ".alpha": 2}
        for key in info:
            end = next((e for e in ends if key.endswith(e)), None)
            if end is None:
                raise ValueError(f"El adaptador tiene un peso que no sé aplicar: {key}")
            parts.setdefault(bare(key)[: -len(end)] + ".weight", {})[ends[end]] = key
        for target, p in parts.items():
            if target not in self.names or 0 not in p or 1 not in p:
                raise ValueError(f"El adaptador no encaja con el modelo: {target}")
            down, up, whole = info[p[0]].shape, info[p[1]].shape, self.store.info[self.names[target]].shape
            if (up[0], down[1]) != whole or up[1] != down[0]:
                raise ValueError(f"El adaptador no encaja con {target}: {up} x {down} frente a {whole}")
            alpha = float(self.adapter.rows(p[2])[0]) if 2 in p else down[0]
            self.deltas[target] = p[0], p[1], alpha / down[0]

    def get(self, name):
        if name in self.kept:
            return self.kept[name]
        start = time.perf_counter()
        x = self.store.rows(self.names[name])
        self.wait += time.perf_counter() - start
        x = x.to(self.device)
        if name in self.deltas:
            down, up, scale = self.deltas[name]
            start = time.perf_counter()
            down, up = self.adapter.rows(down), self.adapter.rows(up)
            self.wait += time.perf_counter() - start
            x = x.float() if x.dtype != torch.float32 else x.clone()
            x.addmm_(up.to(self.device).float(), down.to(self.device).float(), alpha=scale)
        x = x.to(torch.float32 if self.precise(name) else self.dtype)
        if x.numel() <= SMALL:
            self.kept[name] = x.clone() if self.device.type == "cpu" else x
        return x

    def linear(self, x, name):
        return F.linear(x, self.get(name + ".weight"), self.get(name + ".bias"))

    def close(self):
        self.store.close()
        if self.adapter:
            self.adapter.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
