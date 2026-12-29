"""Qwen-Image: 20.000 millones de parámetros para dibujar y otros 7.000 millones para entender la petición.

Son 57 GB. Se leen del SSD en el orden en que se usan, mientras la GPU calcula lo anterior. El adaptador
Lightning reduce la generación a cuatro pasos y se suma a cada peso al usarlo, sin otra copia en el disco.
Los cálculos son los del programa oficial, en BF16.

    python -m kiboengine imagen --prompt "..." --output artifacts/mi-imagen
"""

import argparse
import gc
import json
import time
from contextlib import nullcontext
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

from ..core.layers import Weights, attend, sigmas
from ..courtesy import add_coexistence, coexist
from ..video.large import MIB, peaks, release

MODEL = Path("models/Qwen-Image-2512")
ADAPTER = "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"
STEPS, SHIFT = 4, 3.0  # con los que se entrenó el adaptador
TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
SKIP, LONGEST = 34, 1024  # tokens de la plantilla que no se entregan, y máximo de la petición


class Reader(Weights):
    """Qwen2.5-VL 7B, solo la parte de texto: convierte la petición en lo que el dibujante entiende."""

    title = "el lector de texto Qwen2.5-VL"

    def measure(self):
        def short(name):
            return name.replace("model.language_model.", "").removeprefix("model.").removeprefix("language_model.")

        self.names = {short(k): k for k in self.store.info}
        self.words, self.dim = self.shape("embed_tokens.weight")
        self.layers = 1 + max(int(k.split(".")[1]) for k in self.names if k.startswith("layers."))

    def order(self):
        out = ["embed_tokens.weight"]
        for i in range(self.layers):
            b = f"layers.{i}."
            out.append(b + "input_layernorm.weight")
            out += [f"{b}self_attn.{n}_proj.{p}" for n in "qkv" for p in ("weight", "bias")]
            out += [b + "self_attn.o_proj.weight", b + "post_attention_layernorm.weight"]
            out += [f"{b}mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
        return [*out, "norm.weight"]

    def surplus(self, names):
        return {k for k in names if k.startswith("layers.")}  # la parte de visión y la salida no se usan

    @torch.inference_mode()
    def __call__(self, ids, heads, groups, theta=1e6, eps=1e-6, pause=lambda: None):
        """Estado final de cada token. ``ids`` es una lista."""
        d = self.dim // heads
        x = torch.cat([self.store.rows(self.names["embed_tokens.weight"], i, i + 1) for i in ids])[None]
        x = x.to(self.device, self.dtype)
        turn = 1.0 / theta ** (torch.arange(0, d, 2, device=self.device).float() / d)
        angle = torch.outer(torch.arange(len(ids), device=self.device).float(), turn)
        cos, sin = (f.repeat(1, 2).to(self.dtype)[:, None] for f in (angle.cos(), angle.sin()))
        for i in range(self.layers):
            b = f"layers.{i}."
            y = norm(x, self.get(b + "input_layernorm.weight"), eps)
            q, k, v = (self.linear(y, f"{b}self_attn.{n}_proj").unflatten(2, (-1, d)) for n in "qkv")
            q, k = (z * cos + torch.cat((-z[..., d // 2 :], z[..., : d // 2]), -1) * sin for z in (q, k))
            k, v = (z.repeat_interleave(heads // groups, 2) for z in (k, v))
            y = F.scaled_dot_product_attention(*(z.transpose(1, 2) for z in (q, k, v)), is_causal=len(ids) > 1)
            x = x + F.linear(y.transpose(1, 2).flatten(2), self.get(b + "self_attn.o_proj.weight"))
            y = norm(x, self.get(b + "post_attention_layernorm.weight"), eps)
            y = F.silu(F.linear(y, self.get(b + "mlp.gate_proj.weight"))) * F.linear(y, self.get(b + "mlp.up_proj.weight"))
            x = x + F.linear(y, self.get(b + "mlp.down_proj.weight"))
            pause()
        return norm(x, self.get("norm.weight"), eps)


def norm(x, weight, eps):
    """RMSNorm con el cuadrado en FP32, como la implementación oficial del lector."""
    y = x.float()
    return weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


PAIRS = (("to_q", "norm_q"), ("to_k", "norm_k"), ("to_v", None)), (("add_q_proj", "norm_added_q"), ("add_k_proj", "norm_added_k"), ("add_v_proj", None))


class Painter(Weights):
    """El transformador de Qwen-Image. Imagen y texto avanzan juntos y se miran en cada capa."""

    title = "un Qwen-Image"

    def __init__(self, path, adapter=None, *, heads=None, **options):
        self.heads = heads
        super().__init__(path, adapter, **options)

    def measure(self):
        self.dim, self.channels = self.shape("img_in.weight")
        self.layers = 1 + max(int(k.split(".")[1]) for k in self.names if k.startswith("transformer_blocks."))
        self.heads = self.heads or self.dim // 128

    def order(self):
        both = lambda names: [f"{n}.{p}" for n in names for p in ("weight", "bias")]  # noqa: E731
        time_ = "time_text_embed.timestep_embedder.linear_"
        out = [*both(["img_in"]), "txt_norm.weight", *both(["txt_in", time_ + "1", time_ + "2"])]
        for i in range(self.layers):
            b = f"transformer_blocks.{i}."
            out += both([b + "img_mod.1", b + "txt_mod.1"])
            for group in PAIRS:
                for name, normal in group:
                    out += both([f"{b}attn.{name}"]) + ([f"{b}attn.{normal}.weight"] if normal else [])
            out += both([b + "attn.to_out.0", b + "attn.to_add_out", b + "img_mlp.net.0.proj", b + "img_mlp.net.2"])
            out += both([b + "txt_mlp.net.0.proj", b + "txt_mlp.net.2"])
        return out + both(["norm_out.linear", "proj_out"])

    @torch.inference_mode()
    def __call__(self, x, t, text, rope, *, work=1.5e12, pause=lambda: None, report=lambda i, n: None):
        """Dirección en la que quitar ruido. ``x``: trozos de la imagen. ``t``: nivel de ruido, de 0 a 1."""
        from diffusers.models.embeddings import get_timestep_embedding

        kind = self.dtype
        x = self.linear(x.to(kind), "img_in")
        text = self.linear(rms(text.to(kind), self.get("txt_norm.weight")), "txt_in")
        clock = get_timestep_embedding(torch.tensor([t], device=x.device, dtype=kind), 256, True, 0, scale=1000).to(kind)
        name = "time_text_embed.timestep_embedder.linear_"
        clock = F.silu(self.linear(F.silu(self.linear(clock, name + "1")), name + "2"))
        for i in range(self.layers):
            b = f"transformer_blocks.{i}."
            change = [self.linear(clock, f"{b}{n}_mod.1")[:, None].chunk(6, -1) for n in ("img", "txt")]
            state = [x, text]
            normal = [flat(s) * (1 + c[1]) + c[0] for s, c in zip(state, change, strict=True)]
            joint = [[], [], []]
            for s, group, turn in zip(normal, PAIRS, rope, strict=True):
                for j, (proj, scale) in enumerate(group):
                    y = self.linear(s, f"{b}attn.{proj}").unflatten(2, (self.heads, -1))
                    if scale:
                        y = rotate(rms(y, self.get(f"{b}attn.{scale}.weight")), turn)
                    joint[j].insert(0, y)  # el texto va delante
            out = attend(*(torch.cat(y, 1) for y in joint), work)
            del joint, normal
            words = text.shape[1]
            seen = self.linear(out[:, words:], b + "attn.to_out.0"), self.linear(out[:, :words], b + "attn.to_add_out")
            del out
            for j, (n, y) in enumerate(zip(("img", "txt"), seen, strict=True)):
                c, s = change[j], state[j] + change[j][2] * y
                y = F.gelu(self.linear(flat(s) * (1 + c[4]) + c[3], f"{b}{n}_mlp.net.0.proj"), approximate="tanh")
                state[j] = s + c[5] * self.linear(y, f"{b}{n}_mlp.net.2")
            x, text = state
            report(i + 1, self.layers)
            pause()
        scale, shift = self.linear(clock, "norm_out.linear")[:, None].chunk(2, -1)
        return self.linear(flat(x) * (1 + scale) + shift, "proj_out")


def flat(x):
    return F.layer_norm(x, (x.shape[-1],), eps=1e-6)


def rms(x, weight, eps=1e-6):
    """RMSNorm como la de diffusers."""
    return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def rotate(x, turn):
    """Aplica la posición de cada token."""
    cos, sin = turn
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


def positions(rows, cols, words, axes, device):
    """Posición de cada trozo de la imagen y de cada token del texto: (coseno, seno) de los dos."""
    from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope

    both = QwenEmbedRope(10000, list(axes), scale_rope=True)([(1, rows, cols)], max_txt_seq_len=words, device=torch.device("cpu"))
    return [tuple(f.float().to(device)[:, None] for f in (z.real, z.imag)) for z in both]


def settle(path):
    return json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))


def encode(model, prompt, device, ram, pause):
    from transformers import AutoTokenizer

    words = AutoTokenizer.from_pretrained(Path(model) / "tokenizer", local_files_only=True)
    ids = words(TEMPLATE.format(prompt), max_length=LONGEST + SKIP, truncation=True)["input_ids"]
    c = settle(Path(model) / "text_encoder")
    c = {**c, **(c.get("text_config") or {})}
    theta = c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta", 1e6)
    with Reader(Path(model) / "text_encoder", device=device, ram_bytes=ram) as r:
        return r(ids, c["num_attention_heads"], c["num_key_value_heads"], theta, c.get("rms_norm_eps", 1e-6), pause)[:, SKIP:].cpu()


def pack(z):
    """Latentes a trozos de 2x2: (1, canales, alto, ancho) a (1, trozos, 4 * canales)."""
    return z.unflatten(3, (-1, 2)).unflatten(2, (-1, 2)).permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)


def unpack(x, rows, cols):
    return x.unflatten(1, (rows, cols)).unflatten(3, (-1, 2, 2)).permute(0, 3, 1, 4, 2, 5).flatten(4, 5).flatten(2, 3)


def draw(a, x, text, device, info, save, start, ram, pause):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    kinds = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    fast = sdpa_kernel(kinds) if device.type == "cuda" else nullcontext()
    levels, folder = sigmas(STEPS, SHIFT), Path(a.model) / "transformer"
    axes = settle(folder).get("axes_dims_rope", (16, 56, 56))
    with fast, Painter(folder, adapter(a.model), device=device, ram_bytes=ram) as p:
        rope = positions(a.height // 16, a.width // 16, text.shape[1], axes, device)
        x, text = x.to(device), text.to(device)
        for i in range(start, STEPS):
            began, read, waited = time.perf_counter(), p.store.read_bytes, p.wait

            def report(layer, total, i=i, began=began):
                if layer % 10 == 0 or layer == 1:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    print(f"Paso {i + 1}/{STEPS}, capa {layer}/{total}, {time.perf_counter() - began:.0f} s", flush=True)

            flow = p(x, levels[i], text, rope, pause=pause, report=report)
            x = x + (levels[i + 1] - levels[i]) * flow.float()
            if not torch.isfinite(x).all():
                raise FloatingPointError("El cálculo produjo valores no válidos")
            row = dict(
                step=i + 1,
                elapsed_s=round(time.perf_counter() - began, 1),
                read_gb=round((p.store.read_bytes - read) / 1e9, 2),
                wait_read_s=round(p.wait - waited, 1),
                ahead=p.store.stats(),
                **peaks(device),
            )
            info["steps"].append(row)
            print(row, flush=True)
            save(x, i + 1)
    return x.cpu()


def adapter(model):
    path = Path(model) / ADAPTER
    if not path.exists():
        raise FileNotFoundError(f"Falta {ADAPTER} en {model}. Descarga el modelo en Biblioteca")
    return path


def decode(model, z, device, info):
    """Latentes a imagen. Si no cabe en la GPU, por mosaicos que se solapan y se funden."""
    from diffusers import AutoencoderKLQwenImage

    vae = AutoencoderKLQwenImage.from_pretrained(Path(model) / "vae", torch_dtype=torch.float32, local_files_only=True)
    vae.encoder = torch.nn.Identity()  # no hace falta para dibujar
    vae = vae.to(device).eval()
    shape = (1, -1, 1, 1, 1)
    mean, std = (z.new_tensor(v).view(shape) for v in (vae.config.latents_mean, vae.config.latents_std))
    z = (z[:, :, None] * std + mean).to(device)
    options = [None, (512, 512, 384, 384), (256, 256, 192, 192), (192, 192, 128, 128)]
    if device.type == "cuda" and z.shape[3] * z.shape[4] > 64 * 64:
        options.pop(0)
    for i, option in enumerate(options):
        if option:
            vae.enable_tiling(*option)
        try:
            image = vae.decode(z, return_dict=False)[0][0, :, 0]
            info["tiles"] = option
            break
        except torch.cuda.OutOfMemoryError:
            if i + 1 == len(options):
                raise
        vae.clear_cache()
        release()
        print("Poca memoria de vídeo: mosaicos más pequeños", flush=True)
    if not torch.isfinite(image).all():
        raise FloatingPointError("El decodificador produjo valores no válidos")
    return ((image.permute(1, 2, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy()


@torch.inference_mode()
def run(a, governor=None):
    from PIL import Image
    from safetensors.torch import load_file, save_file

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else a.device.replace("auto", "cpu"))
    settings = {k: str(getattr(a, k)) for k in ("model", "prompt", "width", "height", "seed")}
    state, path = a.output / "estado.safetensors", a.output / "metricas.json"
    info, start, held = dict(settings=settings, status="running", steps=[], sessions=0, seconds={}), 0, {}
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["settings"] != settings:
            raise ValueError(f"{a.output} tiene otra imagen. Usa otra carpeta")
        if state.exists():
            held = {k: v.clone() for k, v in load_file(state).items()}  # copias: Windows no deja reemplazar un archivo en uso
            gc.collect()
            start = int(held.pop("step"))
            print(f"Continúa desde el paso {start} de {STEPS}", flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    info["sessions"] += 1
    info["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1.0, 0.93 * free / total))
        info["vram_free_mib"] = free // MIB
    if a.convivencia != "maximo":
        torch.set_num_threads(max(1, (psutil.cpu_count(logical=False) or 2) // 2))
    ram = min(6144 * MIB, psutil.Process().memory_info().rss + psutil.virtual_memory().available - 2048 * MIB)
    pause = governor.step if governor else lambda: None

    def write():
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def lap(name, began):
        info["seconds"][name] = round(info["seconds"].get(name, 0) + time.perf_counter() - began, 1)
        write()

    try:
        began, text, x = time.perf_counter(), held.get("text"), held.get("x")
        if text is None:
            print("Leyendo la petición", flush=True)
            text = encode(a.model, a.prompt, device, ram, pause)
            release()
        if x is None:
            x = pack(torch.randn(1, 16, a.height // 8, a.width // 8, generator=torch.Generator().manual_seed(a.seed)))

        def save(x, step):
            part = state.with_suffix(".part")
            save_file({"x": x.cpu().contiguous(), "text": text.contiguous(), "step": torch.tensor(step)}, part)
            part.replace(state)
            write()

        save(x, start)
        lap("text", began)
        began = time.perf_counter()
        try:
            x = draw(a, x, text, device, info, save, start, ram, pause)
        finally:
            lap("diffusion", began)
        release()
        began = time.perf_counter()
        print("Terminando la imagen", flush=True)
        Image.fromarray(decode(a.model, unpack(x, a.height // 16, a.width // 16), device, info)).save(a.output / "imagen.png")
        lap("decode", began)
        info["status"] = "complete"
    except BaseException as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        info.update(peaks(device), courtesy=governor.report() if governor else None)
        info["total_minutes"] = round(sum(info["seconds"].values()) / 60, 1)
        write()
    print(f"Lista en {info['total_minutes']} minutos: {a.output / 'imagen.png'}", flush=True)
    return info


def check(model):
    """Comprueba nombres, formas y tamaños de todos los archivos sin leer los pesos."""
    model = Path(model)
    for name, kind, extra in (("text_encoder", Reader, None), ("transformer", Painter, adapter(model))):
        with kind(model / name, extra) as w:
            total = sum(t.nbytes for t in w.store.info.values())
            print(f"{name}: {total / 1e9:.1f} GB, {w.layers} capas de {w.dim}. Adaptador: {len(w.deltas)} pesos", flush=True)
    for path in (model / "vae/config.json", model / "tokenizer/tokenizer_config.json"):
        if not path.exists():
            raise FileNotFoundError(f"Falta {path}")
    print("Archivos correctos", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine imagen", description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--prompt")
    p.add_argument("--output", type=Path, help="Si ya existe con las mismas opciones, continúa donde quedó")
    p.add_argument("--width", type=int, default=1328)
    p.add_argument("--height", type=int, default=1328)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--check", action="store_true", help="Solo comprueba los archivos")
    add_coexistence(p)
    a = p.parse_args(argv)
    try:
        if a.check:
            return check(a.model)
        if not a.prompt or a.output is None:
            p.error("Hacen falta --prompt y --output")
        if a.width % 16 or a.height % 16 or not 256 <= min(a.width, a.height) <= max(a.width, a.height) <= 2048:
            p.error("El ancho y el alto deben ser múltiplos de 16, entre 256 y 2048")
        with coexist(None, a.convivencia) as governor:
            run(a, governor)
    except (ValueError, FileNotFoundError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
        raise SystemExit(f"{exc}") from exc


if __name__ == "__main__":
    main()
