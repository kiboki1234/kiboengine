"""Local video CLI with separate artifacts and telemetry per generation."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from ..courtesy import add_coexistence, coexist
from ..resources import add_memory_mode, detect
from ..telemetry import Monitor
from .planner import plan_video
from .runtime import run_stage

DEFAULT_MODEL = Path("models/Wan2.2-TI2V-5B-Diffusers")
FAST_MODEL = Path("models/FastWan2.2-TI2V-5B")
DEFAULT_PROMPT = (
    "A single bright orange goldfish with flowing translucent fins swims gracefully from left to right "
    "in clear deep blue water, its tail gently swaying. Close-up underwater nature cinematography, "
    "soft sunlight from above, tiny bubbles, detailed scales, vivid colors, fixed camera."
)
NEGATIVE = "blurry, static, still image, distorted, deformed fish, extra fins, text, watermark, low quality, flicker"


def parse(argv):
    p = argparse.ArgumentParser(prog="kiboengine video")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument(
        "--predictive", type=Path, help="Read lossless Wan weights created by video.pack_wan"
    )
    p.add_argument(
        "--online-predictive",
        action="store_true",
        help="Compress repeated transformer weights in RAM on first use. No weight package.",
    )
    p.add_argument(
        "--vae-history-mib", type=int, help="CUDA storage for temporal state during CPU decoding"
    )
    p.add_argument(
        "--lean-vae",
        action="store_true",
        help="Release text state, skip unused CPU copies or compress predictive detail history",
    )
    p.add_argument(
        "--fast",
        type=Path,
        nargs="?",
        const=FAST_MODEL,
        help="FastWan 2.2 destilado: tres pasos sin guía. Reutiliza el texto y el decodificador de Wan",
    )
    p.add_argument("--output", type=Path, help="New experiment directory")
    p.add_argument(
        "--resume-from", type=Path, help="Previous directory with matching settings and UniPC state"
    )
    p.add_argument("--prompt", default=None)
    p.add_argument("--extra-prompt", help="Generate a second video in the same diffusion pass")
    p.add_argument("--negative", default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument(
        "--vae-cpu", action="store_true", help="Decode on CPU to free GPU memory for large frames"
    )
    add_memory_mode(p)
    add_coexistence(p)
    p.add_argument(
        "--detail",
        action="store_true",
        help="Striped CUDA, default 832x480. Use --frames 13 --steps 10 for a short test. Up to 81 frames.",
    )
    p.add_argument(
        "--lossless", action="store_true", help="Also save and verify an RGB lossless master"
    )
    p.add_argument("--threads", type=int)
    p.add_argument("--vae-threads", type=int, help="Override PyTorch CPU threads for decoding only")
    p.add_argument("--flow-shift", type=float, help="UniPC flow shift for this experiment")
    p.add_argument("--guidance", type=float)
    for flag in ("width", "height", "frames", "steps", "seed", "vram-mib", "ram-mib", "cache-mib"):
        p.add_argument("--" + flag, type=int)
    args = p.parse_args(argv)
    if args.online_predictive:
        if args.predictive or not args.detail or args.extra_prompt:
            p.error("--online-predictive requires one --detail scene without --predictive")
        if args.resume_from and not (args.resume_from / "metrics.json").is_file():
            p.error("Missing Wan checkpoint metadata")
        args.lean_vae = True
    if args.fast:
        if (
            args.online_predictive
            or args.predictive
            or args.resume_from
            or args.steps not in (None, 3)
            or args.guidance not in (None, 1.0)
            or args.flow_shift not in (None, 5.0)
        ):
            p.error("--fast fija tres pasos, guía 1 y flow-shift 5, sin packs ni reanudación")
        args.steps, args.guidance, args.flow_shift = 3, 1.0, 5.0
        if not args.plan and not (args.fast / "transformer/config.json").is_file():
            p.error(f"Falta FastWan en {args.fast}")
    if args.predictive or args.online_predictive:
        if args.predictive and not (args.predictive / "predict.json").is_file():
            p.error("Pack predictivo incompleto. Ejecuta python -m kiboengine.video.pack_wan")
        try:
            from .. import _predict  # noqa: F401
        except ImportError:
            p.error("Falta el lector nativo x86-64 con SSE4.2")
    if not args.plan and args.output is None:
        p.error("--output is required for generation")
    if args.resume_from:
        previous = json.loads((args.resume_from / "metrics.json").read_text(encoding="utf-8"))[
            "options"
        ]
        if args.online_predictive and (
            not previous.get("online_predictive")
            or not previous.get("detail")
            or previous.get("extra_prompt")
        ):
            p.error("Expected a single online Wan scene to resume")
        args.detail = args.detail or previous.get("detail", False)
        if args.extra_prompt is None:
            args.extra_prompt = previous.get("extra_prompt")
        if args.extra_prompt != previous.get("extra_prompt"):
            p.error("Resume option differs: extra_prompt")
        for key in (
            "model",
            "prompt",
            "negative",
            "steps",
            "width",
            "height",
            "frames",
            "seed",
            "guidance",
            "flow_shift",
        ):
            prior = previous.get(key, 5.0)
            if getattr(args, key) is None:
                setattr(args, key, Path(prior) if key == "model" else prior)
            elif str(getattr(args, key)) != str(prior):
                p.error(f"Resume option differs: {key}")
    for key, default in dict(
        model=DEFAULT_MODEL, prompt=DEFAULT_PROMPT, negative=NEGATIVE, seed=2026
    ).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if (
        not args.prompt.strip()
        or (args.extra_prompt is not None and not args.extra_prompt.strip())
        or (args.steps is not None and not 1 <= args.steps <= 1000)
        or (args.guidance is not None and not 1 <= args.guidance <= 100)
    ):
        p.error("Invalid prompt, steps or guidance")
    if any(
        x is not None and x <= 0 for x in (args.threads, args.vae_threads, args.ram_mib, args.vram_mib)
    ) or (args.cache_mib is not None and args.cache_mib < 0):
        p.error("Invalid resource budget")
    if args.flow_shift is not None and not 0 < args.flow_shift <= 100:
        p.error("Invalid flow shift")
    return args


@torch.inference_mode()
def run(a, plan, governor=None):
    from safetensors.torch import save_file

    from .export import export
    from .wan import Wan, latent_shape

    prompts = [a.prompt] + ([a.extra_prompt] if a.extra_prompt else [])
    shape = (len(prompts), *latent_shape(a.width, a.height, a.frames)[1:])
    index = json.loads((a.model / "model_index.json").read_text(encoding="utf-8"))
    if (
        index.get("_class_name") != "WanPipeline"
        or not index.get("expand_timesteps")
        or index.get("transformer_2") != [None, None]
    ):
        raise ValueError("Expected Wan 2.2 TI2V-5B Diffusers")
    cuda = a.device == "cuda"
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if cuda:
        free, total = torch.cuda.mem_get_info()
        limit = min(int(free * 0.85), a.vram_mib * 2**20)
        if limit < (a.cache_mib + 512) * 2**20:
            raise MemoryError("Reduce GPU cache or free VRAM")
        torch.cuda.set_per_process_memory_fraction(limit / total)
    a.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    info = dict(
        options=vars(a),
        plan=plan,
        latent_shape=shape,
        status="running",
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        precision="FP32",
        source_index_sha256=hashlib.sha256((a.model / "model_index.json").read_bytes()).hexdigest(),
    )

    def save(latents=None, scheduler=None):
        if latents is not None:
            from .checkpoint import checkpoint

            checkpoint(a.output, latents, scheduler)
        temp = a.output / "metrics.json.part"
        temp.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        temp.replace(a.output / "metrics.json")

    engine = Wan(a.model, a.device, a.ram_mib, a.cache_mib, info, governor)
    monitor = Monitor(cuda)
    save()
    try:
        with monitor:
            texts = prompts + ([a.negative] * len(prompts) if a.guidance > 1 else [])
            context = run_stage("text_encoder", engine, lambda: engine.encode(texts))
            save_file({"context": context.cpu().contiguous()}, str(a.output / "context.safetensors"))
            save()
            if cuda:
                torch.cuda.empty_cache()

            def diffuse():
                resume = a.output if (a.output / "progress.safetensors").exists() else a.resume_from
                return engine.denoise(
                    context.to(engine.device),
                    shape,
                    a.steps,
                    a.guidance,
                    a.seed,
                    save,
                    resume,
                    a.flow_shift,
                )

            latents = run_stage("transformer", engine, diffuse)
            save_file({"latents": latents.cpu().contiguous()}, str(a.output / "latents.safetensors"))
            save()
            if a.lean_vae:
                import gc

                del context
                gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            if cuda and a.vae_cpu:
                latents = latents.cpu()
                engine = Wan(a.model, "cpu", a.ram_mib, 0, info, governor)
            if a.vae_threads is not None:
                torch.set_num_threads(a.vae_threads)
            info["vae_threads"] = torch.get_num_threads()
            for i, sample in enumerate(latents.split(1)):
                output = a.output if i == 0 else a.output / "second"
                if i:
                    output.mkdir()
                frames = run_stage(
                    "vae", engine, lambda sample=sample: engine.decode(sample.to(engine.device))
                )
                if frames.shape != (a.frames, a.height, a.width, 3):
                    raise ValueError(f"Unexpected decoded video shape {frames.shape}")
                info["video" if i == 0 else "second_video"] = export(
                    frames, output, lossless=a.lossless
                )
                if len(prompts) > 1:
                    info.setdefault("decoders", []).append(
                        dict(**info["vae"], device=engine.device.type)
                    )
                del frames
                save()
            info["status"] = "complete"
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        if a.vae_threads is not None:
            torch.set_num_threads(a.threads)
        info.update(
            elapsed_s=perf_counter() - start,
            resources=monitor.samples,
            convivencia=governor.report() if governor else dict(mode="maximo"),
        )
        save()
        print(info["status"], info["elapsed_s"], info["resources"], flush=True)


def main(argv, auto=None):
    args = parse(argv)
    if not args.plan:
        # Include library memory in the snapshot used for the actual run.
        from .wan import Wan  # noqa: F401
    try:
        hw = detect(args.output, args.device)
        if auto:
            from .planner import fixed_video

            plan = fixed_video(args, hw)
            plan["model"] = auto
        else:
            plan = plan_video(args, hw)
    except (MemoryError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return
    vars(args).update(plan["settings"])
    with coexist(None, args.convivencia) as governor:
        run(args, plan, governor)
