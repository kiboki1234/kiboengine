"""Wan 2.2 TI2V-5B text-to-video. Kibo storage and placement with official model classes."""

import os
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from ..store import Store
from .detail import decode_rgb_chunks, feed_forward, final_residuals, long_block, striped_decoder
from .history import History
from .stream import Weights


def latent_shape(width, height, frames):
    if min(width, height) < 32 or width % 32 or height % 32:
        raise ValueError("Height and width must be positive multiples of 32")
    if frames < 1 or (frames - 1) % 4:
        raise ValueError("Wan expects 4k+1 frames")
    return (1, 48, (frames - 1) // 4 + 1, height // 16, width // 16)


def predict(model, latents, t, context, guidance, compact=False):
    # T2V has one constant timestep for all patches. A singleton broadcasts over them.
    n = 1 if compact else latents.shape[2] * (latents.shape[3] // 2) * (latents.shape[4] // 2)
    batch = context.shape[0]
    step = t.float().expand(batch, n)
    guided = batch == 2 * latents.shape[0]
    if not guided and batch != latents.shape[0]:
        raise ValueError("Inconsistent prompt and latent batches")
    inputs = torch.cat([latents, latents]) if guided else latents
    pred = model(inputs, step, context, return_dict=False)[0]
    if not guided:
        return pred
    positive, negative = pred.chunk(2)
    return negative + guidance * (positive - negative)


class Wan:
    def __init__(self, root, device, ram_mib, cache_mib, metrics, governor=None):
        self.root = Path(root)
        self.device = torch.device(device)
        self.ram = ram_mib * 2**20
        self.cache = cache_mib * 2**20
        self.metrics = metrics
        self.governor = governor

    @contextmanager
    def stage(self, name, cls):
        start = perf_counter()
        print(f"Loading {name}", flush=True)
        folder = self.root / name
        fast = self.metrics.get("options", {}).get("fast")
        if fast and name == "transformer":
            folder = Path(fast) / name
        source = folder / "diffusion_pytorch_model.safetensors" if name == "vae" else folder
        packed = self.metrics.get("options", {}).get("predictive")
        online = name == "transformer" and self.metrics.get("options", {}).get("online_predictive")
        if online:
            from .online import OnlineStore, fixed_text

            reader = OnlineStore(source, self.ram)
        elif packed:
            from .predictive import PredictiveStore

            reader = PredictiveStore(Path(packed), name, folder)
        else:
            from ..core.stream import AheadStore

            # KIBO_SIN_ADELANTO=1 usa el lector anterior, para comparar.
            plain = os.environ.get("KIBO_SIN_ADELANTO") == "1"
            reader = Store(source) if plain else AheadStore(source, ram_bytes=self.ram)
        with reader as store:
            # The VAE needs the available memory for its temporal activations.
            cache = self.cache if name == "transformer" else 0
            loader = Weights(store, self.device, self.ram, cache)
            loader.governor = self.governor
            skip = set()
            with init_empty_weights(include_buffers=False):
                if name == "text_encoder":
                    model = cls(UMT5Config.from_pretrained(folder, local_files_only=True))
                    skip = {"shared.weight", "encoder.embed_tokens.weight"}
                else:
                    config = cls.load_config(folder, local_files_only=True)
                    model = cls.from_config(config)
            model.eval()
            chunk = self.metrics.get("plan", {}).get("ffn_chunk", 0)
            if name == "transformer" and chunk:
                for i, block in enumerate(model.blocks):
                    if self.metrics["plan"].get("split_guidance"):
                        block.forward = partial(long_block, block, loader)
                    if block.ffn.net[0].approximate != "tanh":
                        raise ValueError("Unsupported Wan FFN activation")
                    block.ffn.forward = partial(
                        feed_forward, prefix=f"blocks.{i}.ffn", loader=loader, chunk=chunk
                    )
            try:
                with loader.bind(model, skip), fixed_text(model, store) if online else nullcontext():
                    yield model, loader
            finally:
                if name == "transformer" and self.metrics.get("plan", {}).get("split_guidance"):
                    for block in model.blocks:
                        del block.forward
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                self.metrics[name] = dict(**loader.metrics(), elapsed_s=perf_counter() - start)
                print(name, self.metrics[name], flush=True)

    def encode(self, prompts):
        tokenizer = T5TokenizerFast.from_pretrained(self.root / "tokenizer", local_files_only=True)
        batch = tokenizer(
            [prompt_clean(p) for p in prompts],
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_attention_mask=True,
        )
        if batch.input_ids.shape[1] > 512:
            raise ValueError("Wan supports at most 512 text tokens, including EOS")
        self.metrics["text_token_counts"] = batch.attention_mask.sum(-1).tolist()
        with self.stage("text_encoder", UMT5EncoderModel) as (model, loader):
            embeds = loader.embeddings(batch.input_ids)
            mask = batch.attention_mask.to(self.device)
            result = model(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
            out = result.new_zeros(len(prompts), 512, result.size(-1))
            out[:, : result.size(1)] = result.masked_fill(~mask.bool().unsqueeze(-1), 0)
            if not torch.isfinite(out).all():
                raise FloatingPointError("Invalid UMT5 embeddings")
            return out

    def denoise(self, context, shape, steps, guidance, seed, save, resume_from=None, flow_shift=5.0):
        scheduler = UniPCMultistepScheduler.from_pretrained(
            self.root / "scheduler", local_files_only=True, flow_shift=flow_shift
        )
        scheduler.set_timesteps(steps, device=self.device)
        self.metrics["iterations"] = []
        if self.metrics.get("options", {}).get("fast"):
            return self.denoise_fast(context, shape, seed)
        offset = 0
        if resume_from is None:
            latents = torch.randn(
                shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
            ).to(self.device)
        else:
            from .checkpoint import restore

            latents = restore(resume_from, scheduler, shape, self.metrics)
            offset = scheduler.step_index
            if offset == steps:
                return latents
        with self.stage("transformer", WanTransformer3DModel) as (model, loader):
            online = self.metrics.get("options", {}).get("online_predictive")
            for index, t in enumerate(scheduler.timesteps[offset:], start=offset):
                before = loader.store.read_bytes
                start = perf_counter()
                compact = self.metrics.get("plan", {}).get("compact_time", False)
                if online:
                    loader.store.start_step()
                noise = predict(model, latents, t, context, guidance, compact)
                if online:
                    loader.store.end_step()
                latents = scheduler.step(noise, t, latents, return_dict=False)[0]
                if not torch.isfinite(latents).all():
                    raise FloatingPointError("Non-finite latent")
                row = dict(
                    step=index + 1,
                    timestep=float(t.item()),
                    elapsed_s=perf_counter() - start,
                    read_bytes=loader.store.read_bytes - before,
                )
                self.metrics["iterations"].append(row)
                print(f"{index + 1}/{steps}", row, flush=True)
                save(latents, scheduler)
        return latents

    def denoise_fast(self, context, shape, seed):
        """Tres pasos de FastWan. Sin guía, así que cada paso evalúa el modelo una vez."""
        from .fast import sample

        generator = torch.Generator().manual_seed(seed)
        latents = torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device)
        compact = self.metrics.get("plan", {}).get("compact_time", False)
        with self.stage("transformer", WanTransformer3DModel) as (model, loader):

            @contextmanager
            def report(index, total):
                before, start = loader.store.read_bytes, perf_counter()
                yield
                row = dict(
                    step=index + 1,
                    elapsed_s=perf_counter() - start,
                    read_bytes=loader.store.read_bytes - before,
                )
                self.metrics["iterations"].append(row)
                print(f"{index + 1}/{total}", row, flush=True)

            return sample(
                lambda x, t: predict(model, x, t, context, 1.0, compact), latents, generator, report
            )

    def decode(self, latents):
        with self.stage("vae", AutoencoderKLWan) as (model, loader):
            mean = latents.new_tensor(model.config.latents_mean).view(1, -1, 1, 1, 1)
            inv_std = 1.0 / latents.new_tensor(model.config.latents_std).view(1, -1, 1, 1, 1)
            limit = self.metrics.get("plan", {}).get("history_mib", 0)
            history = History(limit)
            hook = None
            if self.device.type == "cpu" and limit:
                hook = model.decoder.register_forward_pre_hook(history.bind, with_kwargs=True)
            try:
                striped = self.metrics.get("plan", {}).get("striped_vae", False)
                # Diffusers 0.37.1 clones the input even when there is no shortcut.
                if (
                    not striped
                    and self.device.type == "cpu"
                    and self.metrics.get("options", {}).get("lean_vae")
                ):
                    final = model.decoder.up_blocks[-1]
                    if final.upsampler is None and final.avg_shortcut is None:
                        final.forward = partial(final_residuals, final.resnets)
                        self.metrics["skip_unused_final_clone"] = True
                manager = (
                    striped_decoder(
                        model,
                        self.metrics["options"]["output"],
                        self.metrics,
                        per_layer=self.metrics["plan"]["vae_per_layer"],
                        loader=loader if self.metrics["options"].get("lean_vae") else None,
                        packed=bool(
                            (
                                self.metrics["options"].get("predictive")
                                or self.metrics["options"].get("online_predictive")
                            )
                            and self.metrics["options"].get("lean_vae")
                        ),
                        chunks=latents.shape[2] if self.metrics["plan"].get("rgb_chunks") else None,
                    )
                    if striped
                    else nullcontext()
                )
                with manager:
                    if striped and self.metrics["plan"].get("rgb_chunks"):
                        return decode_rgb_chunks(model, latents / inv_std + mean)
                    decoded = model.decode(latents / inv_std + mean, return_dict=False)[0]
            finally:
                if hook is not None:
                    hook.remove()
                    self.metrics.setdefault("history", []).append(
                        dict(peak_bytes=history.peak, misses=history.misses)
                    )
                    history.values = None
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("Non-finite video output")
            return (
                ((decoded[0].permute(1, 2, 3, 0).float() / 2 + 0.5).clamp(0, 1) * 255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
