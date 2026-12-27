"""Wan placement estimates based on local measurements."""

import math
from dataclasses import asdict

from ..resources import MIB, Resources

# Width, height, frames. Only unset generation parameters are selected automatically.
PROFILES = (
    (832, 480, 33),
    (640, 384, 33),
    (640, 384, 17),
    (512, 288, 17),
    (448, 256, 13),
    (384, 224, 9),
    (256, 256, 9),
)


def compact_time(width, height, frames, videos):
    return videos > 1 or width * height // 1024 * ((frames - 1) // 4 + 1) > 1200


def requirements(width, height, frames, videos=1):
    pixels = width * height
    if min(width, height) < 32 or width % 32 or height % 32 or frames < 1 or (frames - 1) % 4:
        raise ValueError("Wan requiere lados múltiplos de 32 y 4k+1 fotogramas")
    patches = pixels // 1024 * ((frames - 1) // 4 + 1)
    # Include FP32 workspace, temporal activation caches and decoded RGB frames.
    return dict(
        diffusion=math.ceil(
            768 + patches * videos * (0.29 if compact_time(width, height, frames, videos) else 0.48)
        ),
        decode_cuda=math.ceil(300 + 1216 * pixels / 65536 + pixels * frames * 12 / MIB),
        decode_cpu=math.ceil(
            1600 + (4300 + 19 * max(0, frames - 17)) * pixels / (640 * 384) + pixels * frames * 12 / MIB
        ),
        output=math.ceil(96 + videos * (pixels * frames * 12 + patches * 48 * 4 * 4 * 12) / MIB),
    )


def fixed_video(args, hw: Resources):
    """Lock quality before selecting a placement. Try striped decoding when needed."""
    for name, value in dict(
        width=832, height=480, frames=33, steps=24, guidance=4.5, flow_shift=3.0
    ).items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    try:
        return plan_video(args, hw)
    except MemoryError as exc:
        if (
            args.detail
            or args.device == "cpu"
            or args.vae_cpu
            or args.cache_mib
            or args.extra_prompt
            or args.vae_history_mib is not None
            or args.resume_from
            or not hw.vram
            or (args.width, args.height) not in ((832, 480), (384, 224))
            or args.frames > 81
        ):
            raise
        args.detail = True
        try:
            return plan_video(args, hw)
        except (ValueError, MemoryError) as retry:
            raise MemoryError(f"Sin reducir calidad: {exc}. Por franjas: {retry}") from retry


def plan_video(args, hw: Resources):
    ram, gpu = hw.budgets(args, video=True)
    if args.detail:
        if args.device == "cpu" or args.vae_cpu or args.extra_prompt:
            raise ValueError("--detail requiere CUDA y una escena por ejecución")
        grid = (832 if args.width is None else args.width, 480 if args.height is None else args.height)
        if grid not in ((832, 480), (384, 224)) or (args.frames or 33) > 81:
            raise ValueError("--detail usa 832x480 o 384x224 y hasta 81 fotogramas")
        if args.cache_mib not in (0, None):
            raise ValueError("--detail requiere una caché de pesos de 0 MiB")
    if args.device == "cuda" and not gpu:
        raise ValueError("CUDA no disponible. Usa --device auto o cpu")
    if ram < max(2048, hw.rss + 512):
        raise MemoryError("RAM disponible insuficiente para Wan. Libera memoria o aumenta --ram-mib")
    reason = ""
    # Prefer a viable GPU run over attempting a much larger job entirely on CPU.
    devices = [True, False] if args.device == "auto" else [args.device == "cuda"]
    if args.detail and not gpu:
        raise ValueError("CUDA no disponible para --detail")
    profiles = PROFILES
    if args.detail:
        devices, profiles = [True], [(832, 480, 33), (832, 480, 17)]
    for use_cuda, (w, h, f) in ((cuda, profile) for cuda in devices for profile in profiles):
        if use_cuda and not gpu:
            continue
        if args.width is None and args.height is None:
            if use_cuda and w > 640 and gpu < 6144 and not args.detail:
                continue
            if not use_cuda and w > (512 if hw.cores >= 6 else 448):
                continue
        width = args.width if args.width is not None else w
        height = args.height if args.height is not None else h
        frames = args.frames if args.frames is not None else f
        videos = 2 if args.extra_prompt else 1
        if args.frames is None and frames > 17 and (videos > 1 or width * height < 640 * 384):
            continue
        need = requirements(width, height, frames, videos)
        # Per-layer batching avoids intermediate disk writes but retains more FP32 activations.
        long_clip = args.detail and frames > 33
        extra_ram = math.ceil(max(0, frames - 33) * width * height * 3 / MIB)
        # The 384x224 draft uses 21.5% of the native pixels. Keep a fixed
        # 3 GiB floor for the runtime and reserve 512 MiB for its striped maps.
        draft = args.detail and (width, height) == (384, 224)
        layer_ram = 3584 if draft else 4864
        per_layer = args.detail and ram >= layer_ram + extra_ram
        if args.detail:
            # Keep the native grid. A shorter latent sequence also reduces attention memory.
            need.update(
                diffusion=1480 if long_clip else 1450 if frames > 17 else 1350,
                decode_cpu=(layer_ram if per_layer or draft else 4352) + extra_ram,
                decode_cuda=1280,
                output=need["output"] + 8192,
            )
        if hw.disk_free < need["output"]:
            reason = f"Espacio insuficiente en la salida, se estiman {need['output']} MiB"
            continue
        if use_cuda and gpu < need["diffusion"] + (args.cache_mib or 0):
            reason = "VRAM insuficiente para la difusión. Reduce resolución, fotogramas o caché"
            continue
        on_cpu = args.detail or args.vae_cpu or not use_cuda or gpu < need["decode_cuda"]
        history = 0
        if on_cpu and use_cuda and width * height >= 640 * 384 and not args.detail:
            history = min(1152, max(0, gpu - 320))
            need["decode_cpu"] -= history
        override = getattr(args, "vae_history_mib", None)
        if override is not None:
            if not use_cuda or not on_cpu or args.detail:
                raise ValueError("--vae-history-mib requiere CUDA, --vae-cpu y modo sin --detail")
            if not 0 <= override <= max(0, gpu - 320):
                raise ValueError("Presupuesto CUDA insuficiente para el historial del VAE")
            # A ceiling does not imply the decoder can move all of those bytes.
            # Do not relax the previous RAM estimate for a larger custom limit.
            need["decode_cpu"] += max(0, history - override)
            history = override
        if on_cpu and ram < need["decode_cpu"]:
            reason = f"El VAE requiere unos {need['decode_cpu']} MiB de RAM. Libera memoria o reduce el tamaño"
            continue
        if use_cuda:
            spare = gpu - need["diffusion"]
        else:
            spare = ram - max(2048, hw.rss) - need["diffusion"]
        if spare < (args.cache_mib or 0):
            reason = "No cabe la caché de pesos. Reduce --cache-mib o libera memoria"
            continue
        cache = (
            args.cache_mib if args.cache_mib is not None else min(19100, (spare * 3 // 4) // 32 * 32)
        )
        # Preserve the original 256 preset when explicitly reproducing the early experiment.
        steps, guidance, shift = 24, 4.5, 3.0
        if width <= 256 and height <= 256:
            steps, guidance, shift = 20, 5.0, 5.0
        elif args.low_memory and width * height < 640 * 384:
            steps, guidance, shift = 18, 4.0, 2.5
        settings = dict(
            device="cuda" if use_cuda else "cpu",
            vae_cpu=on_cpu,
            ram_mib=ram,
            vram_mib=gpu if use_cuda else 0,
            cache_mib=0 if args.detail else cache,
            threads=args.threads or hw.threads,
            width=width,
            height=height,
            frames=frames,
            steps=args.steps if args.steps is not None else steps,
            guidance=args.guidance if args.guidance is not None else guidance,
            flow_shift=args.flow_shift if args.flow_shift is not None else shift,
        )
        return dict(
            hardware_mib=asdict(hw),
            estimated_mib=need,
            settings=settings,
            ffn_chunk=512 if args.detail else 0,
            split_guidance=long_clip,
            rgb_chunks=long_clip,
            striped_vae=args.detail,
            vae_per_layer=per_layer,
            compact_time=compact_time(width, height, frames, videos),
            history_mib=history,
            videos=videos,
            warnings=(
                ["Resolución experimental baja. La escena puede resultar irreconocible."]
                if width * height < 640 * 384
                else []
            )
            + (["Difusión en CPU. La generación puede tardar mucho."] if not use_cuda else [])
            + (
                [
                    "VAE en CPU con convoluciones CUDA por franjas. El historial temporal se escribe en el disco de salida."
                ]
                if args.detail
                else []
            ),
            automatic_device=args.device == "auto" and not args.detail,
            automatic_cache=args.cache_mib is None,
        )
    raise MemoryError(reason)
