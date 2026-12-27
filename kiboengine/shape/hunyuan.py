"""Hunyuan3D-2mv por bloques: la forma sale de varias fotos del mismo objeto.

Implementación propia que lee el checkpoint publicado por Tencent. Los pesos tienen su licencia: no vale en la
Unión Europea, el Reino Unido ni Corea del Sur, y no viajan con KiboEngine.

El codificador de imagen, la difusión y el decodificador están en un solo archivo y nunca juntos en la GPU.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .image import MEAN, STD
from .model import Blocks, linear, norm

VIEWS = {"frente": 0, "izquierda": 1, "atras": 2, "derecha": 3}  # los lados son los del objeto


PADDING = 0.15 / 0.85 / 2  # el objeto ocupa el 85 % del lado, como en el entrenamiento


def installed(root):
    return any(Path(root).glob("hunyuan3d-dit*/config.yaml"))


def find(root):
    """(configuración, pesos) de la variante instalada."""
    for config in sorted(Path(root).glob("hunyuan3d-dit*/config.yaml")):
        weights = next(iter(sorted(config.parent.glob("*.safetensors"))), None)
        if weights:
            import yaml

            return yaml.safe_load(config.read_text(encoding="utf-8")), weights
    raise ValueError(f"Faltan los pesos en {root}")


def pixels(images, size=518, inner=512):
    """Mismo recorrido que el programa oficial: 512 píxeles y de ahí a la entrada del codificador."""
    out = []
    for image in images:
        small = image.resize((inner, inner), Image.BICUBIC).resize((size, size), Image.BILINEAR)
        out.append((np.asarray(small, np.float32) / 255 - np.float32(MEAN)) / np.float32(STD))
    return torch.from_numpy(np.stack(out).transpose(0, 3, 1, 2).copy())


def split(x, heads, parts):
    """(lote, n, partes·ancho) -> partes tensores (lote, cabezas, n, ancho por cabeza)."""
    b, n, _ = x.shape
    return x.view(b, n, parts, heads, -1).permute(2, 0, 3, 1, 4)


def joined(q, k, v):
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def view_embedding(width, index):
    """Marca de la vista: seno y coseno de su número, igual para todos sus trozos."""
    angle = index / 10000 ** (torch.arange(width // 2, dtype=torch.float64) / (width / 2))
    return torch.cat((angle.sin(), angle.cos())).float()


class Encoder:
    """DINOv2 gigante. Cada bloque pasa por la GPU una sola vez."""

    PREFIX = "conditioner.main_image_encoder.model."

    def __init__(self, path, config, device, dtype, budget=0):
        c = config["conditioner"]["params"]["main_image_encoder"]["kwargs"]["config"]
        self.heads, self.eps, self.size, self.patch = c["num_attention_heads"], float(c["layer_norm_eps"]), c["image_size"], c["patch_size"]
        self.weights = Blocks(path, self.PREFIX + "encoder.layer.", device, dtype, budget, skip=("model.", "vae."))

    def __call__(self, images, views, pause=lambda: None):
        w, dtype, device = self.weights.rest, self.weights.dtype, self.weights.device
        at = self.PREFIX + "embeddings."
        x = F.conv2d(pixels(images, self.size).to(device, dtype), w[at + "patch_embeddings.projection.weight"], w[at + "patch_embeddings.projection.bias"], stride=self.patch)
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat((w[at + "cls_token"].expand(len(x), -1, -1), x), 1) + w[at + "position_embeddings"]
        for i in range(len(self.weights)):
            x = self.block(x, self.weights.get(i))
            pause()
        x = norm(x, w, self.PREFIX + "layernorm", self.eps)
        mark = torch.stack([view_embedding(x.shape[-1], VIEWS[v]) for v in views]).to(x)
        return (x + mark[:, None]).flatten(0, 1)[None]

    def block(self, x, w):
        y = norm(x, w, "norm1", self.eps)
        q, k, v = (split(linear(y, w, f"attention.attention.{n}"), self.heads, 1)[0] for n in ("query", "key", "value"))
        x = x + linear(joined(q, k, v), w, "attention.output.dense") * w["layer_scale1.lambda1"]
        y = norm(x, w, "norm2", self.eps)
        if "mlp.weights_in.weight" in w:
            a, b = linear(y, w, "mlp.weights_in").chunk(2, -1)
            y = linear(F.silu(a) * b, w, "mlp.weights_out")
        else:
            y = linear(F.gelu(linear(y, w, "mlp.fc1")), w, "mlp.fc2")
        return x + y * w["layer_scale2.lambda1"]


def plain_norm(x, eps=1e-6):
    return F.layer_norm(x.float(), x.shape[-1:], eps=eps).to(x.dtype)


def rms(x, scale):
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * scale


class Denoiser:
    """Transformador de dos corrientes, imagen y forma, que después se unen en una."""

    def __init__(self, path, config, device, dtype, budget=None):
        c = config["model"]["params"]
        self.heads, self.width, self.inputs = c["num_heads"], c["hidden_size"], c["in_channels"]
        self.factor, self.guided = c.get("time_factor", 1000), bool(c.get("guidance_embed"))
        self.weights = Blocks(path, ("model.double_blocks.", "model.single_blocks."), device, dtype, budget, skip=("vae.", "conditioner."))

    def embed(self, value, name):
        w, device = self.weights.rest, self.weights.device
        # El programa oficial entrega time_factor donde va el periodo máximo. El modelo se entrenó así.
        rate = torch.exp(-math.log(self.factor) * torch.arange(128, device=device).float() / 128)
        angle = torch.tensor(float(value), device=device) * 1000 * rate
        x = torch.cat((angle.cos(), angle.sin()))[None].to(self.weights.dtype)
        return linear(F.silu(linear(x, w, f"model.{name}.in_layer")), w, f"model.{name}.out_layer")

    def __call__(self, latents, time, context, guidance=None, pause=lambda: None):
        w, dtype = self.weights.rest, self.weights.dtype
        x = linear(latents.to(dtype), w, "model.latent_in")
        vec = self.embed(time, "time_in")
        if self.guided:
            vec = vec + self.embed(guidance, "guidance_in")
        vec, image = F.silu(vec), linear(context, w, "model.cond_in")
        merged = None
        for i in range(len(self.weights)):
            b = self.weights.get(i)
            if "linear1.weight" in b:
                merged = torch.cat((image, x), 1) if merged is None else merged
                merged = self.single(merged, vec, b)
            else:
                x, image = self.double(x, image, vec, b)
            pause()
        x = merged[:, image.shape[1] :] if merged is not None else x
        shift, scale = linear(vec, w, "model.final_layer.adaLN_modulation.1")[:, None].chunk(2, -1)
        return linear((1 + scale) * plain_norm(x) + shift, w, "model.final_layer.linear")

    def double(self, x, image, vec, w):
        sides = {}
        for name, y in (("txt", image), ("img", x)):
            mod = linear(vec, w, f"{name}_mod.lin")[:, None].chunk(6, -1)
            q, k, v = split(linear((1 + mod[1]) * plain_norm(y) + mod[0], w, f"{name}_attn.qkv"), self.heads, 3)
            q, k = rms(q, w[f"{name}_attn.norm.query_norm.scale"]), rms(k, w[f"{name}_attn.norm.key_norm.scale"])
            sides[name] = y, mod, (q, k, v)
        mixed = joined(*(torch.cat(p, 2) for p in zip(sides["txt"][2], sides["img"][2], strict=True)))
        parts = dict(txt=mixed[:, : image.shape[1]], img=mixed[:, image.shape[1] :])
        out = []
        for name in ("img", "txt"):
            y, mod, _ = sides[name]
            y = y + mod[2] * linear(parts[name], w, f"{name}_attn.proj")
            z = linear((1 + mod[4]) * plain_norm(y) + mod[3], w, f"{name}_mlp.0")
            out.append(y + mod[5] * linear(F.gelu(z, approximate="tanh"), w, f"{name}_mlp.2"))
        return out

    def single(self, x, vec, w):
        shift, scale, gate = linear(vec, w, "modulation.lin")[:, None].chunk(3, -1)
        y = linear((1 + scale) * plain_norm(x) + shift, w, "linear1")
        q, k, v = split(y[..., : 3 * self.width], self.heads, 3)
        mixed = joined(rms(q, w["norm.query_norm.scale"]), rms(k, w["norm.key_norm.scale"]), v)
        return x + gate * linear(torch.cat((mixed, F.gelu(y[..., 3 * self.width :], approximate="tanh")), 2), w, "linear2")


class Decoder:
    """Convierte la forma latente en una función: punto del espacio -> dentro (+) o fuera (-)."""

    def __init__(self, path, config, device, dtype):
        c = config["vae"]["params"]
        self.heads, self.frequencies, self.pi = c["heads"], c.get("num_freqs", 8), c.get("include_pi", True)
        self.scale = c.get("scale_factor", 1.0)
        self.weights = Blocks(path, "vae.transformer.resblocks.", device, dtype, skip=("model.", "conditioner.", "vae.encoder.", "vae.pre_kl."))
        self.memory, self.sign = None, 1

    def norms(self, q, k, w, name):
        if name + ".q_norm.weight" in w:
            return norm(q, w, name + ".q_norm", 1e-6), norm(k, w, name + ".k_norm", 1e-6)
        return q, k

    def prepare(self, latents, pause=lambda: None):
        w = self.weights.rest
        x = linear((latents / self.scale).to(self.weights.dtype), w, "vae.post_kl")
        for i in range(len(self.weights)):
            b = self.weights.get(i)
            q, k, v = self.heads_of(linear(norm(x, b, "ln_1", 1e-6), b, "attn.c_qkv"), 3)
            q, k = self.norms(q, k, b, "attn.attention")
            x = x + linear(joined(q, k, v), b, "attn.c_proj")
            x = x + linear(F.gelu(linear(norm(x, b, "ln_2", 1e-6), b, "mlp.c_fc")), b, "mlp.c_proj")
            pause()
        at = "vae.geo_decoder.cross_attn_decoder."
        k, v = self.heads_of(linear(norm(x, w, at + "ln_2", 1e-6), w, at + "attn.c_kv"), 2)
        self.memory = self.norms(k, k, w, at + "attn.attention")[1], v
        # El signo depende de cómo se entrenó cada versión: una esquina del espacio siempre está fuera.
        self.sign = 1
        corner = torch.tensor([[1.0, 1, 1], [-1, 1, 1], [1, -1, -1], [-1, -1, -1]], device=x.device)
        if self(corner).median() > 0:
            self.sign = -1

    def heads_of(self, x, parts):
        """Aquí cada cabeza guarda juntas sus q, k y v, al revés que en la difusión."""
        b, n, _ = x.shape
        return x.view(b, n, self.heads, -1).transpose(1, 2).chunk(parts, -1)

    def __call__(self, points):
        w, at = self.weights.rest, "vae.geo_decoder."
        rate = 2.0 ** torch.arange(self.frequencies, device=points.device) * (math.pi if self.pi else 1)
        # Frecuencias altas en FP32: en FP16 se pierde la posición exacta de puntos vecinos.
        angle = (points.float()[..., None] * rate).flatten(-2)
        x = torch.cat((points.float(), angle.sin(), angle.cos()), -1)[None].to(self.weights.dtype)
        x = linear(x, w, at + "query_proj")
        block = at + "cross_attn_decoder."
        q = self.heads_of(linear(norm(x, w, block + "ln_1", 1e-6), w, block + "attn.c_q"), 1)[0]
        q = self.norms(q, q, w, block + "attn.attention")[0]
        x = x + linear(joined(q, *self.memory), w, block + "attn.c_proj")
        x = x + linear(F.gelu(linear(norm(x, w, block + "ln_3", 1e-6), w, block + "mlp.c_fc")), w, block + "mlp.c_proj")
        if at + "ln_post.weight" in w:
            x = norm(x, w, at + "ln_post")
        return self.sign * linear(x, w, at + "output_proj")[0, :, 0].float()


def schedule(config, steps):
    """Instantes de 0 (ruido) a 1 (forma). La versión turbo solo conoce unos cuantos."""
    c = config["scheduler"]
    p = c.get("params") or {}
    if "Consistency" in c["target"]:
        total, known = p.get("num_train_timesteps", 1000), p.get("pcm_timesteps", 50)
        table = np.linspace(0, 1, total)[np.asarray([0, *(np.arange(1, known) * (total // known) - 1)])]
        times = table[np.floor(np.linspace(0, known, steps, endpoint=False)).astype(int)]
    else:
        shift, times = p.get("shift", 1.0), np.linspace(0, 1, steps)
        times = shift * times / (1 + (shift - 1) * times)
    return [float(t) for t in np.float32(times)] + [1.0]


def sample(model, config, context, *, steps, guidance, seed, tokens, pause, report, release=lambda: None):
    """De ruido a forma latente. Los estados se guardan en FP32."""
    device = model.weights.device
    x = torch.randn(1, tokens, model.inputs, generator=torch.Generator().manual_seed(seed)).to(device)
    times = schedule(config, steps)
    empty = torch.zeros_like(context)

    def ask(cond, now):
        while True:
            try:
                return model(x, now, cond, guidance, pause).float()
            except torch.cuda.OutOfMemoryError:
                pass
            if not model.weights.shrink():
                raise MemoryError("Falta memoria de vídeo incluso sin bloques fijos")
            release()
            print("Poca memoria de vídeo: se fijan menos bloques", flush=True)

    for i in range(steps):
        now, after = times[i], times[i + 1]
        flow = ask(context, now)
        if not model.guided and guidance > 1:  # de una en una: caben juntas en menos memoria
            other = ask(empty, now)
            flow = other + guidance * (flow - other)
        x = x + (after - now) * flow
        if not torch.isfinite(x).all():
            raise FloatingPointError("La difusión produjo valores no válidos")
        report(i + 1)
    return x
