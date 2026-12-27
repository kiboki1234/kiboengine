"""python -m kiboengine 3d IMAGEN: una malla GLB.

Con TripoSG la forma sale de una imagen y las demás fotos solo dan color. Con Hunyuan3D-2mv todas dan forma.
"""

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch

from ..courtesy import MODES, add_coexistence, coexist
from . import hunyuan, mesh
from .color import SIDES, paint
from .image import advice, pixels, prepare
from .model import MIB, Decoder, Denoiser

NAMES = {"atras": "La foto de detrás", "izquierda": "La foto del lado izquierdo", "derecha": "La foto del lado derecho"}
WORK = 700 * MIB  # Activaciones de un paso con guía, con margen.


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def allowance(device, mode):
    """Bytes de vídeo para bloques fijos. Con convivencia deja libre parte de la GPU."""
    if device.type != "cuda":
        return None
    free = torch.cuda.mem_get_info(device)[0]
    share = MODES[mode].share if MODES[mode] else 1.0
    return max(0, int(min(free * share, free - 300 * MIB)) - WORK)


def encode(folder, image, device, dtype):
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(folder, torch_dtype=dtype).to(device).eval()
    return model(pixels(image).to(device, dtype)).last_hidden_state


def sample(model, context, *, steps, guidance, seed, tokens, pause, report):
    """Flujo rectificado de Euler. Los estados se guardan en FP32."""
    device = model.weights.device
    generator = torch.Generator().manual_seed(seed)
    channels = model.weights.rest["proj_in.weight"].shape[1]
    x = torch.randn(1, tokens, channels, generator=generator).to(device)
    guided = guidance > 1
    both = torch.cat((torch.zeros_like(context), context)) if guided else context
    for i in range(steps):
        now, after = 1 - i / steps, 1 - (i + 1) / steps
        while True:
            try:
                flow = model(x.expand(len(both), -1, -1), now * 1000, both, pause).float()
                break
            except torch.cuda.OutOfMemoryError:
                failed = True
            if failed and not model.weights.shrink():
                raise MemoryError("Falta memoria de vídeo incluso sin bloques fijos")
            release()
            print("Poca memoria de vídeo: se fijan menos bloques", flush=True)
        if guided:
            empty, seen = flow.chunk(2)
            flow = empty + guidance * (seen - empty)
        x = x + (now - after) * flow
        if not torch.isfinite(x).all():
            raise FloatingPointError("La difusión produjo valores no válidos")
        report(i + 1)
    return x


def query(decoder, pause, chunk=20000):
    def ask(points):
        nonlocal chunk
        found, start = [], 0
        while start < len(points):
            part = points[start : start + chunk].to(decoder.weights.device)
            try:
                found.append(decoder(part).cpu())
            except torch.cuda.OutOfMemoryError:
                if chunk <= 1000:
                    raise
                chunk //= 2
                torch.cuda.empty_cache()
                continue
            start += len(part)
            pause()
        return torch.cat(found)

    return ask


@torch.inference_mode()
def run(args, governor=None):
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device.replace("auto", "cpu")
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pause = governor.step if governor else lambda: None
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    times, start = {}, time.perf_counter()

    def lap(name):
        nonlocal start
        if device.type == "cuda":
            torch.cuda.synchronize()
        times[name] = round(time.perf_counter() - start, 2)
        start = time.perf_counter()

    image, mask = prepare(args.image)
    image.save(out / "entrada.png")
    for line in advice(args.image):
        print(f"Aviso: {line}", flush=True)
    others = {}
    many = hunyuan.installed(args.model)
    for name in SIDES if args.color or many else ():
        if path := getattr(args, name):
            try:
                others[name] = prepare(path)
            except ValueError as exc:
                raise ValueError(f"{NAMES[name]}: {exc}") from exc
            others[name][0].save(out / f"entrada-{name}.png")
    if many:
        config, weights = hunyuan.find(args.model)
        views = [v for v in hunyuan.VIEWS if v == "frente" or v in others]
        shown = {name: prepare(path, hunyuan.PADDING)[0] for name, path in [("frente", args.image), *((v, getattr(args, v)) for v in views[1:])]}
        print(f"Fotos que dan forma: {', '.join(views)}", flush=True)
        encoder = hunyuan.Encoder(weights, config, device, dtype, allowance(device, args.convivencia))
        context = encoder([shown[v] for v in views], views, pause)
        del encoder
    else:
        context = encode(args.model / "image_encoder_dinov2", image, device, dtype)
    release()
    lap("image")

    budget = allowance(device, args.convivencia)
    if many:
        model = hunyuan.Denoiser(weights, config, device, dtype, budget)
    else:
        model = Denoiser(args.model / "transformer" / "diffusion_pytorch_model.safetensors", device, dtype, budget)
    guidance = args.guidance if args.guidance is not None else 5.0 if many else 7.0
    kept = model.weights.report()
    print(
        f"Forma: {kept['weights_mib']} MiB de pesos, {kept['fixed']} de {kept['blocks']} bloques"
        f" fijos en {device.type}",
        flush=True,
    )
    lap("load")
    began = time.perf_counter()

    def report(i):
        if i in (1, args.steps) or i % 5 == 0:
            each = (time.perf_counter() - began) / i
            print(f"Paso {i}/{args.steps}, {each:.1f} s por paso", flush=True)

    common = dict(steps=args.steps, guidance=guidance, seed=args.seed, pause=pause, report=report)
    if many:
        latents = hunyuan.sample(model, config, context, tokens=config["vae"]["params"]["num_latents"], release=release, **common)
    else:
        latents = sample(model, context, tokens=args.tokens, **common)
    kept = model.weights.report()
    del model
    release()
    torch.save(latents.cpu(), out / "forma.pt")
    lap("diffusion")

    print(f"Superficie a {args.resolution} celdas por lado", flush=True)
    if many:
        decoder = hunyuan.Decoder(weights, config, device, dtype)
    else:
        decoder = Decoder(args.model / "vae" / "diffusion_pytorch_model.safetensors", device, dtype)
    decoder.prepare(latents, pause)
    ask, asked = query(decoder, pause), 0

    def count(points):
        nonlocal asked
        asked += len(points)
        return ask(points)

    vertices, faces = mesh.surface(count, args.resolution)
    del decoder, ask
    release()
    lap("surface")
    colors = painted = None
    if args.color:
        print("Color a partir de la imagen", flush=True)
        colors, painted = paint(vertices, faces, mesh.normals(vertices, faces), image, mask, others)
        if painted["silhouette_match"] < 0.75:
            print("Aviso: la silueta no encaja bien y el color puede quedar desplazado", flush=True)
        for name, found in painted["others"].items():
            if not found["used"]:
                print(f"Aviso: {NAMES[name].lower()} no se usó porque su silueta no encaja con la forma", flush=True)
        lap("color")
    mesh.write_glb(out / "modelo.glb", vertices, faces, colors)
    mesh.preview(out / "vista.png", vertices, faces, colors=colors)
    lap("export")

    memory = psutil.Process().memory_info()
    metrics = dict(
        image=str(args.image),
        model=args.model.name,
        shape_photos=views if many else ["frente"],
        seed=args.seed,
        steps=args.steps,
        guidance=guidance,
        resolution=args.resolution,
        device=device.type,
        dtype=str(dtype),
        seconds=times,
        total_seconds=round(sum(times.values()), 2),
        weights=kept,
        color=painted,
        points=asked,
        dense_points=(args.resolution + 1) ** 3,
        vertices=len(vertices),
        triangles=len(faces),
        peak_ram_mib=round(getattr(memory, "peak_wset", memory.rss) / MIB),
        peak_vram_mib=round(torch.cuda.max_memory_reserved() / MIB) if device.type == "cuda" else 0,
        courtesy=governor.report() if governor else None,
    )
    (out / "metricas.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8")
    print(f"Listo en {metrics['total_seconds']} s: {out / 'modelo.glb'}", flush=True)
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(prog="kiboengine 3d", description=__doc__)
    p.add_argument("image", type=Path, help="PNG transparente o foto con fondo liso")
    p.add_argument("--atras", type=Path, help="foto por detrás")
    p.add_argument("--izquierda", type=Path, help="foto del lado izquierdo del objeto")
    p.add_argument("--derecha", type=Path, help="foto del lado derecho del objeto")
    p.add_argument("--model", type=Path, default=Path("models/TripoSG"))
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, help="7 con TripoSG y 5 con Hunyuan3D-2mv si no se indica")
    p.add_argument("--resolution", type=int, choices=(128, 256, 512), default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--no-color", dest="color", action="store_false", help="solo la forma")
    p.set_defaults(tokens=2048)
    add_coexistence(p)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps debe ser al menos 1")
    for path in (args.image, args.atras, args.izquierda, args.derecha):
        if path and not path.is_file():
            p.error(f"No existe la imagen {path}")
    if not (args.model / "transformer").is_dir() and not hunyuan.installed(args.model):
        p.error(f"Falta el modelo en {args.model}. Descárgalo en la Biblioteca de la aplicación")
    args.output = args.output or Path("artifacts") / f"3d-{datetime.now():%Y%m%d-%H%M%S}"
    with coexist(None, args.convivencia) as governor:
        try:
            run(args, governor)
        except (ValueError, MemoryError) as exc:
            raise SystemExit(str(exc)) from exc
