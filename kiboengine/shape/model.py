"""Transformador y decodificador de TripoSG, escritos para ejecutarse por bloques.

Los nombres coinciden con los del checkpoint oficial (VAST-AI/TripoSG, licencia MIT).
Cada bloque se guarda en un único tensor contiguo: moverlo a la GPU es una sola copia.
"""

import math

import torch
import torch.nn.functional as F

from ..core.store import MIB, Reader


class Blocks:
    """Bloques fijos en la GPU hasta agotar el presupuesto. Los demás esperan en RAM."""

    def __init__(self, path, prefix, device, dtype, budget=None, skip=()):
        """``prefix`` puede ser una lista: los bloques de cada nombre van uno tras otro, en ese orden."""
        prefixes = [prefix] if isinstance(prefix, str) else list(prefix)
        self.device, self.dtype = torch.device(device), dtype
        self.blocks, self.rest = {}, {}
        self.moved = 0
        # Lectura directa, tensor a tensor: el archivo en FP32 nunca llega a ocupar la RAM.
        with Reader(path, threads=1) as f:
            groups = {}
            for name in f.files.info:
                if any(name.startswith(s) for s in skip):
                    continue
                turn = next((i for i, p in enumerate(prefixes) if name.startswith(p)), None)
                if turn is not None:
                    index, local = name[len(prefixes[turn]) :].split(".", 1)
                    groups.setdefault((turn, int(index)), []).append((local, name))
                else:
                    self.rest[name] = self.tensor(f, name).to(dtype).to(self.device)
            for index, group in enumerate(sorted(groups)):
                shapes, parts, start = [], [], 0
                for local, name in sorted(groups[group]):
                    x = self.tensor(f, name).to(dtype)
                    shapes.append((local, start, x.shape))
                    parts.append(x.flatten())
                    start += x.numel()
                size = start * parts[0].element_size()
                fixed = budget is None or budget >= size
                if fixed and budget is not None:
                    budget -= size
                flat = torch.cat(parts)
                del parts, x
                if fixed:
                    flat = flat.to(self.device)
                elif self.device.type == "cuda":
                    try:
                        flat = flat.pin_memory()
                    except RuntimeError:
                        pass  # Sin memoria fijable la copia es algo más lenta, pero válida.
                self.blocks[index] = [flat, shapes, fixed]

    @staticmethod
    def tensor(reader, name):
        kind, data = reader.files.info[name][3], reader.view(name)
        x = torch.from_numpy(data.view("int16") if kind == "BF16" else data)
        return x.view(torch.bfloat16) if kind == "BF16" else x

    def __len__(self):
        return len(self.blocks)

    def get(self, index):
        flat, shapes, fixed = self.blocks[index]
        if not fixed:
            self.moved += flat.numel() * flat.element_size()
            flat = flat.to(self.device, non_blocking=True)
        return {name: flat[a : a + s.numel()].view(s) for name, a, s in shapes}

    def shrink(self):
        """Devuelve a la RAM la mitad de los bloques fijos. False si no queda ninguno."""
        fixed = [b for b in self.blocks.values() if b[2]]
        for b in fixed[len(fixed) // 2 :]:
            b[0], b[2] = b[0].cpu(), False
        return bool(fixed)

    def report(self):
        size = [b[0].numel() * b[0].element_size() for b in self.blocks.values()]
        kept = [n for n, b in zip(size, self.blocks.values(), strict=True) if b[2]]
        return dict(
            blocks=len(size),
            fixed=len(kept),
            weights_mib=round(sum(size) / MIB),
            fixed_mib=round(sum(kept) / MIB),
            moved_mib=round(self.moved / MIB),
        )


def linear(x, w, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def norm(x, w, name, eps=1e-5):
    """LayerNorm en FP32, como en el modelo original."""
    weight = w[name + ".weight"].float()
    return F.layer_norm(x.float(), weight.shape, weight, w[name + ".bias"].float(), eps).to(x.dtype)


def rms(x, weight, eps=1e-6):
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(var + eps)).to(weight.dtype) * weight


def attention(x, context, w, name, heads):
    b, n, _ = x.shape
    q = linear(x, w, name + ".to_q")
    if context is None:
        # El original concatena q, k y v antes de separar las cabezas.
        joined = torch.cat((q, linear(x, w, name + ".to_k"), linear(x, w, name + ".to_v")), -1)
        q, k, v = joined.view(b, n, heads, -1).chunk(3, -1)
    else:
        joined = torch.cat((linear(context, w, name + ".to_k"), linear(context, w, name + ".to_v")), -1)
        k, v = joined.view(b, context.shape[1], heads, -1).chunk(2, -1)
        q = q.view(b, n, heads, -1)
    q, k, v = (y.transpose(1, 2) for y in (q, k, v))
    if name + ".norm_q.weight" in w:
        q, k = rms(q, w[name + ".norm_q.weight"]), rms(k, w[name + ".norm_k.weight"])
    x = F.scaled_dot_product_attention(q, k, v)
    return linear(x.transpose(1, 2).reshape(b, n, -1), w, name + ".to_out.0")


def block(x, w, heads, context=None, skip=None):
    if skip is not None:
        x = norm(linear(torch.cat((skip, x), -1), w, "skip_linear"), w, "skip_norm")
    if "norm1.weight" in w:
        x = x + attention(norm(x, w, "norm1"), None, w, "attn1", heads)
    if "norm2.weight" in w:
        if "attn2.norm_cross.weight" in w:
            context = norm(context, w, "attn2.norm_cross")
        x = x + attention(norm(x, w, "norm2"), context, w, "attn2", heads)
    y = F.gelu(linear(norm(x, w, "norm3"), w, "ff.net.0.proj"))
    return x + linear(y, w, "ff.net.2")


class Denoiser:
    def __init__(self, path, device, dtype, budget=None, heads=16):
        self.weights = Blocks(path, "blocks.", device, dtype, budget)
        self.heads = heads

    def __call__(self, latents, timestep, context, pause=lambda: None):
        w, dtype = self.weights.rest, self.weights.dtype
        x = linear(latents.to(dtype), w, "proj_in")
        half = x.shape[-1] // 2
        rate = torch.exp(-math.log(10000) * torch.arange(half, device=x.device).float() / half)
        angle = float(timestep) * rate
        t = torch.cat((angle.sin(), angle.cos()))[None].to(dtype)
        t = linear(F.gelu(linear(t, w, "time_proj.linear_1")), w, "time_proj.linear_2")
        x = torch.cat((t.expand(len(x), -1)[:, None], x), 1)
        skips, count = [], len(self.weights)
        for i in range(count):
            skip = skips.pop() if i > count // 2 else None
            x = block(x, self.weights.get(i), self.heads, context, skip)
            if i < count // 2:
                skips.append(x)
            pause()
        return linear(norm(x, w, "norm_out")[:, 1:], w, "proj_out")


class Decoder:
    """Convierte la forma latente en una función: punto del espacio -> dentro (+) o fuera (-)."""

    def __init__(self, path, device, dtype, heads=8, frequencies=8):
        self.weights = Blocks(
            path, "decoder.blocks.", device, dtype, skip=("encoder.", "quant.")
        )
        self.heads, self.frequencies = heads, frequencies
        self.memory = None

    def prepare(self, latents, pause=lambda: None):
        x = linear(latents.to(self.weights.dtype), self.weights.rest, "post_quant")
        for i in range(len(self.weights) - 1):
            x = block(x, self.weights.get(i), self.heads)
            pause()
        self.memory = x

    def __call__(self, points):
        w = self.weights.rest
        scale = 2.0 ** torch.arange(self.frequencies, device=points.device)
        # Frecuencias altas en FP32: en FP16 se pierde la posición exacta de puntos vecinos.
        angle = (points.float()[..., None] * scale).flatten(-2)
        q = torch.cat((points.float(), angle.sin(), angle.cos()), -1)[None].to(self.weights.dtype)
        x = linear(q, w, "decoder.proj_query")
        x = block(x, self.weights.get(len(self.weights) - 1), self.heads, self.memory)
        # El checkpoint da valores positivos dentro. El programa oficial les cambia el signo.
        return linear(norm(x, w, "decoder.norm_out"), w, "decoder.proj_out")[0, :, 0].float()
