"""Wan 2.2 T2V-A14B: 27.000 millones de parámetros, 14.000 en cada paso.

El modelo son dos expertos de 28,6 GB: uno para los pasos con mucho ruido y otro para el resto.
Ninguno cabe en la RAM ni en la GPU de un portátil. Aquí cada peso se lee del SSD, se usa y se suelta,
mientras el núcleo adelanta los siguientes. El adaptador Lightning reduce la generación a cuatro pasos
sin guía y se suma a cada peso al usarlo, sin otra copia en el disco.

Se calcula en BF16, con las normalizaciones y el tiempo en FP32, como la implementación oficial.

    python -m kiboengine video-grande --prompt "..." --output artifacts/mi-video
"""

import argparse
import gc
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F

from ..core.layers import Weights, attend, sigmas
from ..courtesy import add_coexistence, coexist

MIB = 2**20
MODEL = Path("models/Wan2.2-T2V-A14B")
TEXT = Path("models/Wan2.2-TI2V-5B-Diffusers")
ADAPTER = "Wan2.2-T2V-A14B-4steps-lora-250928"
IMAGE_ADAPTER = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"  # para el modelo que parte de una imagen
SHIFT, BOUNDARY, FPS = 5.0, 0.875, 16


class Expert(Weights):
    """Pesos de un experto con los nombres originales de Wan."""

    title = "un Wan T2V"

    def __init__(self, path, adapter=None, *, heads=None, **options):
        self.heads = heads
        super().__init__(path, adapter, **options)

    def measure(self):
        self.dim, self.channels = self.shape("patch_embedding.weight")[:2]
        self.layers = 1 + max(int(k.split(".")[1]) for k in self.names if k.startswith("blocks."))
        self.heads = self.heads or self.dim // 128

    def order(self):
        """Todos los pesos, en el orden en que se usan."""
        out = [f"{n}.{p}" for n in ("patch_embedding", "time_embedding.0", "time_embedding.2") for p in ("weight", "bias")]
        out += [f"{n}.{p}" for n in ("time_projection.1", "text_embedding.0", "text_embedding.2") for p in ("weight", "bias")]
        for i in range(self.layers):
            b = f"blocks.{i}."
            for a in ("self_attn", "cross_attn"):
                out += [f"{b}{a}.{n}.{p}" for n in "qkvo" for p in ("weight", "bias")]
                out += [f"{b}{a}.norm_{n}.weight" for n in "qk"]
            out += [f"{b}{n}.{p}" for n in ("ffn.0", "ffn.2", "norm3") for p in ("weight", "bias")]
            out.append(b + "modulation")
        return [*out, "head.modulation", "head.head.weight", "head.head.bias"]

    def precise(self, name):
        return "time_embedding" in name or "modulation" in name or ".norm3." in name


class Transformer:
    """El transformador de Wan por trozos de tokens. Da lo mismo que el oficial con mucha menos VRAM."""

    def __init__(self, expert, *, tokens=4096, work=1.5e12, pause=lambda: None, report=lambda i, n: None):
        self.e, self.tokens, self.work, self.pause, self.report = expert, tokens, work, pause, report

    def adjust(self, x, scale=None, shift=None, weight=None, bias=None):
        """LayerNorm en FP32 y modulación."""
        out = torch.empty_like(x)
        for a, b in zip(x.split(self.tokens, 1), out.split(self.tokens, 1), strict=True):
            y = F.layer_norm(a.float(), (x.shape[-1],), weight, bias, 1e-6)
            b.copy_(y if scale is None else y * (1 + scale) + shift)
        return out

    def add(self, x, update, gate):
        for a, b in zip(x.split(self.tokens, 1), update.split(self.tokens, 1), strict=True):
            a.copy_(a.float() + b.float() * gate)

    def rotate(self, x, norm, rope=None):
        """Normaliza consultas o claves y aplica su posición, sobre la misma memoria."""
        for start in range(0, x.shape[1], self.tokens):
            part = x[:, start : start + self.tokens]
            y = F.rms_norm(part, (x.shape[-1],), norm, 1e-6)
            if rope is not None:
                y = y.unflatten(2, (self.e.heads, -1))
                cos, sin = (r[:, start : start + self.tokens] for r in rope)
                a, b = y.unflatten(-1, (-1, 2)).unbind(-1)
                y = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(2)
            part.copy_(y)
        return x

    def attention(self, name, x, context=None, rope=None):
        e = self.e
        source = x if context is None else context
        q = self.rotate(e.linear(x, name + ".q"), e.get(name + ".norm_q.weight"), rope)
        k = self.rotate(e.linear(source, name + ".k"), e.get(name + ".norm_k.weight"), rope)
        v = e.linear(source, name + ".v")
        del x, source
        out = attend(*(x.unflatten(2, (e.heads, -1)) for x in (q, k, v)), self.work)
        del q, k, v
        return e.linear(out, name + ".o")

    def feed(self, x, name):
        e = self.e
        first, second = ((e.get(f"{name}.{i}.weight"), e.get(f"{name}.{i}.bias")) for i in (0, 2))
        out = torch.empty_like(x)
        for a, b in zip(x.split(self.tokens, 1), out.split(self.tokens, 1), strict=True):
            b.copy_(F.linear(F.gelu(F.linear(a, *first), approximate="tanh"), *second))
        return out

    def __call__(self, latents, t, text, rope):
        from diffusers.models.embeddings import get_timestep_embedding

        e, kind = self.e, self.e.dtype
        _, _, frames, height, width = latents.shape
        x = F.conv3d(latents.to(kind), e.get("patch_embedding.weight"), e.get("patch_embedding.bias"), stride=(1, 2, 2))
        x = x.flatten(2).transpose(1, 2).contiguous()
        clock = get_timestep_embedding(torch.tensor([t], device=x.device), 256, True, 0).float()
        clock = e.linear(F.silu(e.linear(clock, "time_embedding.0")), "time_embedding.2").to(kind)
        change = e.linear(F.silu(clock), "time_projection.1").unflatten(1, (6, -1))
        text = e.linear(F.gelu(e.linear(text.to(kind), "text_embedding.0"), approximate="tanh"), "text_embedding.2")
        for i in range(e.layers):
            b = f"blocks.{i}."
            shift, scale, gate, shift2, scale2, gate2 = (e.get(b + "modulation") + change.float()).chunk(6, 1)
            self.add(x, self.attention(b + "self_attn", self.adjust(x, scale, shift), None, rope), gate)
            norm = self.adjust(x, weight=e.get(b + "norm3.weight"), bias=e.get(b + "norm3.bias"))
            x += self.attention(b + "cross_attn", norm, text)
            del norm
            self.add(x, self.feed(self.adjust(x, scale2, shift2), b + "ffn"), gate2)
            self.report(i + 1, e.layers)
            self.pause()
        shift, scale = (e.get("head.modulation") + clock.unsqueeze(1)).chunk(2, 1)
        x = e.linear(self.adjust(x, scale, shift), "head.head")
        x = x.reshape(1, frames, height // 2, width // 2, 1, 2, 2, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def rope_table(latents, heads, dim, device):
    """Posiciones de tiempo, alto y ancho, en FP32."""
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

    cos, sin = WanRotaryPosEmbed(dim // heads, (1, 2, 2), 1024)(torch.empty(latents.shape, device="meta"))
    return cos[..., 0::2].float().to(device), sin[..., 1::2].float().to(device)


def from_image(model):
    """True si es la variante que arranca desde una imagen."""
    return any(Path(model).rglob("*i2v_high_noise_14B_fp16.safetensors"))


def locate(model, adapter=True):
    """Archivos de cada experto: [(pesos, adaptador)] para ruido alto y bajo."""
    out = []
    kind, name = ("i2v", IMAGE_ADAPTER) if from_image(model) else ("t2v", ADAPTER)
    for level in ("high", "low"):
        weights = sorted(Path(model).rglob(f"*{kind}_{level}_noise_14B_fp16.safetensors"))
        extra = sorted(Path(model).rglob(f"{name}/{level}_noise_model.safetensors"))
        if not weights or (adapter and not extra):
            raise FileNotFoundError(f"Faltan archivos de Wan 2.2 A14B en {model}. Descárgalo en Biblioteca")
        out.append((weights[0], extra[0] if adapter else None))
    return out


def peaks(device):
    memory = psutil.Process().memory_info()
    return dict(
        ram_peak_mib=round(getattr(memory, "peak_wset", memory.rss) / MIB),
        vram_peak_mib=round(torch.cuda.max_memory_reserved(device) / MIB) if device.type == "cuda" else 0,
    )


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(a, device, info, governor):
    """El codificador de texto es el mismo UMT5 del Wan de 5B."""
    from .wan import Wan

    ram = max(3072, min(6144, psutil.virtual_memory().available // MIB - 1024))
    return Wan(a.text_model, device, ram, 0, info, governor).encode([a.prompt]).cpu()


def diffuse(a, latents, text, device, info, save, start, governor, guide=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    levels, files = sigmas(4, SHIFT), locate(a.model)
    kinds = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    fast = sdpa_kernel(kinds) if device.type == "cuda" else nullcontext()
    ram = min(6144 * MIB, psutil.Process().memory_info().rss + psutil.virtual_memory().available - 2048 * MIB)
    pause = governor.step if governor else lambda: None
    expert = None
    try:
        with fast:
            for i in range(start, len(levels) - 1):
                now, after = levels[i], levels[i + 1]
                which = 0 if now >= BOUNDARY else 1
                if expert is None or expert.which != which:
                    if expert:
                        expert.close()
                        expert = None
                        release()
                    expert = Expert(*files[which], device=device, dtype=torch.bfloat16, ram_bytes=ram)
                    expert.which = which
                    rope = rope_table(latents, expert.heads, expert.dim, device)
                began, read, waited = time.perf_counter(), expert.store.read_bytes, expert.wait

                def report(layer, total, i=i, began=began):
                    if layer % 10 == 0 or layer == 1:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        print(f"Paso {i + 1}/4, capa {layer}/{total}, {time.perf_counter() - began:.0f} s", flush=True)

                seen = latents if guide is None else torch.cat((latents, guide), 1)
                flow = Transformer(expert, pause=pause, report=report)(seen, now * 1000, text, rope)
                latents = latents + (after - now) * flow.float()
                del flow
                if not torch.isfinite(latents).all():
                    raise FloatingPointError("La difusión produjo valores no válidos")
                row = dict(
                    step=i + 1,
                    expert=("ruido alto", "ruido bajo")[which],
                    elapsed_s=round(time.perf_counter() - began, 1),
                    read_gb=round((expert.store.read_bytes - read) / 1e9, 2),
                    wait_read_s=round(expert.wait - waited, 1),
                    ahead=expert.store.stats(),
                    **peaks(device),
                )
                info["steps"].append(row)
                print(row, flush=True)
                save(latents, i + 1)
    finally:
        if expert:
            expert.close()
    return latents


def fit(path, width, height):
    """Imagen a [-1, 1] con el tamaño del vídeo. Si no coincide, se recorta por el centro sin deformarla."""
    import numpy as np
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if image.size != (width, height):
        image = ImageOps.fit(image, (width, height), Image.LANCZOS)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1


def load_vae(model, device, part):
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(Path(model) / "vae", torch_dtype=torch.float32, local_files_only=True)
    setattr(vae, "encoder" if part == "decoder" else "decoder", None)
    return vae.to(device).eval()


def look(model, image, frames, device):
    """Guía del modelo de imagen: máscara y latentes de un vídeo con la imagen y el resto vacío."""
    vae = load_vae(model, device, "encoder")
    height, width = image.shape[1:]
    video = torch.zeros(1, 3, frames, height, width)
    video[:, :, 0] = image
    for i, tile in enumerate((None, (256, 256, 192, 192), (192, 192, 128, 128))):
        if tile is None and device.type == "cuda" and height * width > 320 * 256:
            continue
        if tile:
            vae.enable_tiling(*tile)
        try:
            z = vae.encode(video.to(device)).latent_dist.mode().cpu()
            break
        except torch.cuda.OutOfMemoryError:
            if i == 2:
                raise
        vae.clear_cache()
        release()
    shape = (1, -1, 1, 1, 1)
    z = (z - z.new_tensor(vae.config.latents_mean).view(shape)) / z.new_tensor(vae.config.latents_std).view(shape)
    mask = torch.zeros(1, 4, *z.shape[2:])
    mask[:, :, 0] = 1  # solo el primer fotograma es conocido
    return torch.cat((mask, z), 1)


def decode(model, latents, device, info):
    """Latentes a imágenes. En una GPU pequeña, por mosaicos que se solapan y se funden."""
    vae = load_vae(model, device, "decoder")
    shape = (1, -1, 1, 1, 1)
    z = latents.to(device).float() * latents.new_tensor(vae.config.latents_std).to(device).view(shape)
    z = z + latents.new_tensor(vae.config.latents_mean).to(device).view(shape)
    height, width = 8 * z.shape[3], 8 * z.shape[4]
    # De mayor a menor: menos mosaicos significa menos uniones.
    options = [None, (height, 320, height, 256), (256, 256, 192, 192), (192, 192, 128, 128)]
    if device.type == "cuda" and height * width > 320 * 256:
        options.pop(0)
    for i, option in enumerate(options):
        if option:
            vae.enable_tiling(*option)
        try:
            frames = vae.decode(z, return_dict=False)[0]
            info["tiles"] = option
            break
        except torch.cuda.OutOfMemoryError:
            if i + 1 == len(options):
                raise
        vae.clear_cache()
        release()
        print("Poca memoria de vídeo: mosaicos más pequeños", flush=True)
    if not torch.isfinite(frames).all():
        raise FloatingPointError("El decodificador produjo valores no válidos")
    return ((frames[0].permute(1, 2, 3, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy()


@torch.inference_mode()
def run(a, governor=None):
    from safetensors.torch import load_file, save_file

    from PIL import Image

    from .export import export

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else a.device.replace("auto", "cpu"))
    settings = {k: str(getattr(a, k)) for k in ("model", "prompt", "width", "height", "frames", "seed")}
    if a.image:
        settings["image"] = hashlib.sha256(Path(a.image).read_bytes()).hexdigest()
    if bool(a.image) != from_image(a.model):
        raise ValueError("Este modelo necesita una imagen de partida" if not a.image else "Este modelo no admite una imagen de partida")
    state, path = a.output / "estado.safetensors", a.output / "metricas.json"
    info, start, held = dict(settings=settings, status="running", steps=[], sessions=0, seconds={}), 0, {}
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["settings"] != settings:
            raise ValueError(f"{a.output} tiene otro vídeo. Usa otra carpeta")
        if state.exists():
            # Copias propias: Windows no deja reemplazar un archivo que sigue asignado.
            held = {k: v.clone() for k, v in load_file(state).items()}
            gc.collect()
            start = int(held.pop("step"))
            print(f"Continúa desde el paso {start} de 4", flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    info["sessions"] += 1
    info["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        # Sin límite, Windows pasaría el exceso a la RAM y todo iría muy lento sin avisar.
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1.0, 0.93 * free / total))
        info["vram_free_mib"] = free // MIB
    if a.convivencia != "maximo":
        torch.set_num_threads(max(1, (psutil.cpu_count(logical=False) or 2) // 2))

    def write():
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def lap(name, began):
        info["seconds"][name] = round(info["seconds"].get(name, 0) + time.perf_counter() - began, 1)
        write()

    try:
        began = time.perf_counter()
        text = held.get("text")
        if text is None:
            text = encode(a, device, info, governor)
            release()
        shape = 1, 16, (a.frames - 1) // 4 + 1, a.height // 8, a.width // 8
        latents = held.get("latents")
        if latents is None:
            latents = torch.randn(shape, generator=torch.Generator().manual_seed(a.seed), dtype=torch.float32)

        guide = held.get("guide")
        if a.image and guide is None:
            print("Leyendo la imagen de partida", flush=True)
            guide = look(a.model, fit(a.image, a.width, a.height), a.frames, device)
            release()

        def save(x, step):
            part = state.with_suffix(".part")
            kept = {"latents": x.cpu().contiguous(), "text": text.contiguous(), "step": torch.tensor(step)}
            save_file(kept if guide is None else {**kept, "guide": guide.contiguous()}, part)
            part.replace(state)
            write()

        save(latents, start)
        lap("text", began)
        began = time.perf_counter()
        try:
            latents = diffuse(a, latents.to(device), text.to(device), device, info, save, start, governor, guide if guide is None else guide.to(device)).cpu()
        finally:
            lap("diffusion", began)
        release()
        began = time.perf_counter()
        print("Convirtiendo a imágenes", flush=True)
        frames = decode(a.model, latents, device, info)
        lap("decode", began)
        info["video"] = export(frames, a.output, fps=FPS)
        Image.fromarray(frames[-1]).save(a.output / "ultimo.png")  # sin pérdida, para continuar la toma
        info["status"] = "complete"
    except BaseException as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        info.update(peaks(device), courtesy=governor.report() if governor else None)
        info["total_minutes"] = round(sum(info["seconds"].values()) / 60, 1)
        write()
    print(f"Listo en {info['total_minutes']} minutos: {a.output / 'wan.mp4'}", flush=True)
    return info


def check(model, text_model):
    """Comprueba nombres, formas y tamaños de todos los archivos sin leer los pesos."""
    for weights, adapter in locate(model):
        with Expert(weights, adapter) as e:
            total = sum(t.nbytes for t in e.store.info.values())
            kinds = sorted({t.dtype for t in e.store.info.values()})
            scale = sorted({round(d[2], 4) for d in e.deltas.values()})
            print(f"{weights.name}: {total / 1e9:.1f} GB {kinds}, {e.layers} capas de {e.dim}. Adaptador: {len(e.deltas)} pesos, escala {scale}")
            if e.channels != (36 if from_image(model) else 16):
                raise ValueError(f"El modelo tiene {e.channels} canales de entrada: no es el esperado")
    for path in (Path(model) / "vae/config.json", Path(text_model) / "text_encoder/config.json"):
        if not path.exists():
            raise FileNotFoundError(f"Falta {path}")
    print("Archivos correctos", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine video-grande", description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--text-model", type=Path, default=TEXT, help="Wan 2.2 5B, por su codificador de texto")
    p.add_argument("--prompt")
    p.add_argument("--image", type=Path, help="Primer fotograma. Necesita el modelo I2V")
    p.add_argument("--output", type=Path, help="Si ya existe con las mismas opciones, continúa donde quedó")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=33, help="4k+1, a 16 por segundo")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--check", action="store_true", help="Solo comprueba los archivos")
    add_coexistence(p)
    a = p.parse_args(argv)
    try:
        if a.check:
            return check(a.model, a.text_model)
        if not a.prompt or a.output is None:
            p.error("Hacen falta --prompt y --output")
        if a.width % 16 or a.height % 16 or min(a.width, a.height) < 64 or a.frames < 1 or (a.frames - 1) % 4:
            p.error("El ancho y el alto deben ser múltiplos de 16, y los fotogramas 4k+1")
        with coexist(None, a.convivencia) as governor:
            run(a, governor)
    except (ValueError, FileNotFoundError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
        raise SystemExit(f"{exc}") from exc


if __name__ == "__main__":
    main()
