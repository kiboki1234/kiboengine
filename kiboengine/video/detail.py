"""Bound intermediate storage while keeping global attention and complete convolution inputs."""

from collections import ChainMap
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from ..resources import MIB


def decode_rgb_chunks(model, z):
    """Keep one decoded group in FP32 and store finished frames directly in RGB8."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

    if z.shape[0] != 1 or model.use_tiling:
        raise ValueError("Expected one untiled Wan sequence")
    model.clear_cache()
    try:
        x = model.post_quant_conv(z)
        total = 1 + 4 * (x.shape[2] - 1)
        cursor = 0
        for i, latent in enumerate(x.split(1, dim=2)):
            group = model.decoder(latent, feat_cache=model._feat_map, feat_idx=[0], first_chunk=i == 0)
            group = unpatchify(group, patch_size=model.config.patch_size).clamp_(-1, 1)
            if not torch.isfinite(group).all():
                raise FloatingPointError("Non-finite video output")
            pixels = ((group[0].permute(1, 2, 3, 0) / 2 + 0.5) * 255).round().byte()
            if i == 0:
                output = pixels.new_empty(total, *pixels.shape[1:])
            output[cursor : cursor + len(pixels)].copy_(pixels)
            cursor += len(pixels)
            print(f"VAE {cursor}/{total}", flush=True)
            del pixels, group
        if cursor != total:
            raise ValueError("Unexpected Wan frame count")
        return output.cpu().numpy()
    finally:
        model.clear_cache()


def long_block(block, loader, hidden_states, encoder_hidden_states, temb, rotary_emb):
    """Wan T2V inference. The two guidance branches attend independently to the full clip."""
    if temb.ndim != 4 or hidden_states.dtype != torch.float32 or torch.is_grad_enabled():
        raise ValueError("Long Wan clips require FP32 inference with per-patch time conditioning")
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        block.scale_shift_table.unsqueeze(0) + temb.float()
    ).unbind(dim=2)
    # Only the transformer's private residual stream is updated in place.
    with loader.share_projections(145 * MIB if hidden_states.shape[0] > 1 else 0):
        for i in range(hidden_states.shape[0]):
            stream = hidden_states[i : i + 1]
            norm = block.norm1(stream).mul_(1 + scale[i]).add_(shift[i])
            update = block.attn1(norm, None, None, rotary_emb)
            stream.add_(update.mul_(gate[i]))
            del update, norm
    hidden_states.add_(block.attn2(block.norm2(hidden_states), encoder_hidden_states, None, None))
    norm = block.norm3(hidden_states).mul_(1 + ff_scale).add_(ff_shift)
    hidden_states.add_(block.ffn(norm).mul_(ff_gate))
    return hidden_states


def feed_forward(x, *, prefix, loader, chunk):
    """Wan FFN is independent per token. Fetch both dense projections once per block."""
    left, bias, right, out_bias = (
        loader.load(prefix + suffix)
        for suffix in (".net.0.proj.weight", ".net.0.proj.bias", ".net.2.weight", ".net.2.bias")
    )
    flat = x.flatten(0, 1)
    out = torch.empty_like(flat)
    for source, target in zip(flat.split(chunk), out.split(chunk)):
        gate = F.linear(source, left, bias)
        target.copy_(F.linear(F.gelu(gate, approximate="tanh"), right, out_bias))
    return out.view_as(x)


def stripe_conv(module, x, cache_x=None, *, device, stripe_mib, upsample=False, ready=None):
    """Evaluate exact output rows with their full source halo, including causal history."""
    spatial = x.ndim == 4
    if any(s != 1 for s in module.stride + module.dilation) or module.groups != 1:
        raise ValueError("Unsupported Wan convolution geometry")
    radius = module.kernel_size[-2] // 2
    height, width = x.shape[-2:]
    if upsample:
        if not spatial:
            raise ValueError("Only spatial 2x interpolation can be streamed")
        height *= 2
        width *= 2
    depth = 1 if spatial else x.shape[2]
    past = 0 if spatial else module.kernel_size[0] - 1
    if cache_x is not None and past:
        past -= cache_x.shape[2]
    if past < 0:
        raise ValueError("Invalid Wan temporal history")
    rows = max(1, int(stripe_mib * MIB // (x.element_size() * x.shape[0] * x.shape[1] * width * depth)))
    result = x.new_empty(x.shape[0], module.out_channels, *x.shape[2:-2], height, width)
    weight = module.weight.to(device)
    bias = module.bias.to(device) if module.bias is not None else None
    for start in range(0, height, rows):
        end = min(start + rows, height)
        lo, hi = max(0, start - radius), min(height, end + radius)
        if upsample:
            # Nearest-exact 2x has no dependence on neighbouring input pixels.
            # Include the original convolution halo even for odd stripe starts.
            patch = F.interpolate(
                x[..., lo // 2 : (hi + 1) // 2, :], scale_factor=2, mode="nearest-exact"
            )
            source = patch[..., lo % 2 : lo % 2 + hi - lo, :].to(device)
            del patch
        else:
            source = x[..., lo:hi, :].to(device)
        if spatial:
            part = F.conv2d(source, weight, bias, padding=module.padding)
        else:
            if cache_x is not None and module.kernel_size[0] > 1:
                source = torch.cat((cache_x[..., lo:hi, :].to(device), source), dim=2)
            if past:
                source = F.pad(source, (0, 0, 0, 0, past, 0))
            part = F.conv3d(source, weight, bias, padding=(0, radius, module.kernel_size[-1] // 2))
        if ready is not None:
            ready.record(torch.cuda.current_stream(device))
            ready.synchronize()
        result[..., start:end, :].copy_(part[..., start - lo : end - lo, :])
        del part, source
    return result


def final_residuals(layers, x, feat_cache=None, feat_idx=None, first_chunk=False):
    """Wan's last up block has no shortcut. Keep every frame and skip the unused x.clone()."""
    for layer in layers:
        if feat_cache is None:
            x = layer(x)
        else:
            x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx)
    return x


def per_frame(layer, x, feat_cache, feat_idx, first_chunk=False, *, reuse=False, release=None):
    """Reuse the same causal slots on each frame. This block has no temporal resampling."""
    start = feat_idx[0]
    output = None
    for i, frame in enumerate(x.split(1, dim=2)):
        feat_idx[0] = start
        value = layer(frame, feat_cache=feat_cache, feat_idx=feat_idx)
        # The final residual block has no remaining skip consumer. Its temporal
        # states were cloned by the layer before this frame is overwritten.
        if output is None and reuse and not torch.is_grad_enabled():
            if x.is_contiguous() and value.shape == frame.shape:
                output = x
            elif (
                x.transpose(1, 2).is_contiguous()
                and value.shape[1] < frame.shape[1]
                and value.shape[2:] == frame.shape[2:]
                and x.size(0) == 1
            ):
                # The first residual reduces the channel count. Borrow only
                # channels belonging to this already-consumed frame, then
                # restore the original layout after flushing the temporal state.
                output = x[:, : value.shape[1]]
        if output is None:
            output = value.new_empty(value.shape[0], value.shape[1], x.shape[2], *value.shape[3:])
        output[:, :, i : i + 1].copy_(value)
        del value
        if release:
            # Reads for both convolutions now resolve through the new state.
            # Release the previous decoded slot before the next frame.
            release()
    return output


def rolling_residual(layer, x, feat_cache, feat_idx):
    """Single-frame inference. Rotate private causal states after the convolution finishes."""
    if torch.is_grad_enabled() or x.shape[2] != 1 or x.device.type != "cpu":
        raise ValueError("Expected a private CPU frame in inference mode")
    residual = layer.conv_shortcut(x)
    for norm, conv in ((layer.norm1, layer.conv1), (layer.norm2, layer.conv2)):
        # The input of each convolution is a private normalized activation.
        current = layer.nonlinearity(norm(x))
        index = feat_idx[0]
        previous = feat_cache[index]
        x = conv(current, previous)
        if previous is None:
            state = current
        elif previous.size(2) == 1:
            state = torch.cat((previous, current), dim=2)
        else:
            if previous.size(2) != 2:
                raise ValueError("Unexpected Wan convolution history")
            previous[:, :, :1].copy_(previous[:, :, 1:])
            previous[:, :, 1:].copy_(current)
            state = previous
        feat_cache[index] = state
        feat_idx[0] += 1
        del previous, current, state
    return x.add_(residual)


def last_block(layers, x, feat_cache, feat_idx, first_chunk=False, *, loader=None):
    """The final block has no resampling or shortcut. Flush state only between chunks."""
    for layer in layers:
        # Keep two convolution states for this layer until its last frame.
        pending = {}
        local = ChainMap(pending, feat_cache)
        # Reuse this layer's two kernels only for the current group of frames.
        scope = loader.share_projections(16 * MIB) if loader is not None else nullcontext()
        with scope:
            x = per_frame(
                layer,
                x,
                local,
                feat_idx,
                reuse=loader is not None,
                release=getattr(feat_cache, "release_read", None),
            )
        for index in list(pending):
            feat_cache[index] = pending.pop(index)
        if loader is not None:
            x = x.contiguous()
    return x


def before_spatial_upsample(layers, x, feat_cache, feat_idx, first_chunk=False):
    """Hold both branches at half resolution until the next frame needs them."""
    shortcut = x
    for layer in layers:
        x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx)
    return x, shortcut


def spatial_residual(block, x, feat_cache, feat_idx, first_chunk=False):
    """Fuse DupUp3D(2C -> C, temporal factor 1) into the new upsampled result."""
    hidden, shortcut = before_spatial_upsample(block.resnets, x, feat_cache, feat_idx)
    result = block.upsampler(hidden, feat_cache=feat_cache, feat_idx=feat_idx)
    b, channels, t, h, w = shortcut.shape
    # The two copies of each input channel become adjacent columns. Odd/even
    # channels map to odd/even output rows. No full repeat_interleave or clone.
    pairs = shortcut.unflatten(1, (channels // 2, 2)).permute(0, 1, 3, 4, 2, 5)
    result.view(b, channels // 2, t, h, 2, w, 2).add_(pairs.unsqueeze(-1))
    return result


def can_fuse_spatial(block):
    up = block.upsampler
    skip = block.avg_shortcut
    return (
        up is not None
        and up.mode == "upsample2d"
        and skip is not None
        and skip.factor_t == 1
        and skip.factor_s == 2
        and skip.repeats == 2
        and skip.in_channels == 2 * skip.out_channels
        and len(up.resample) == 2
        and up.resample[0].mode == "nearest-exact"
        and up.resample[0].scale_factor == (2.0, 2.0)
        and isinstance(up.resample[1], torch.nn.Conv2d)
    )


def finish_by_frame(spatial, layers, pair, feat_cache, feat_idx, first_chunk=False):
    """The last spatial upsample has no temporal state. Fuse it with the last block."""
    x, shortcut = pair
    start = feat_idx[0]
    output = None
    for i in range(x.shape[2]):
        feat_idx[0] = start
        value = spatial.upsampler(x[:, :, i : i + 1])
        value.add_(spatial.avg_shortcut(shortcut[:, :, i : i + 1], first_chunk=first_chunk and i == 0))
        for layer in layers:
            value = layer(value, feat_cache=feat_cache, feat_idx=feat_idx)
        if output is None:
            output = value.new_empty(value.shape[0], value.shape[1], x.shape[2], *value.shape[3:])
        output[:, :, i : i + 1].copy_(value)
        del value
    return output


class FileHistory:
    """Keep only small temporal features resident. Reopen large tensors as read-only inputs."""

    def __init__(self, root, minimum=8 * MIB, chunks=None, packed=False):
        self.root = Path(root)
        self.minimum = minimum
        self.slots = {}
        self.bytes_written = 0
        self.generation = {}
        self.file_sizes = {}
        self.peak_bytes = 0
        self.chunks = chunks
        self.current = 0
        self.finished = set()
        self.codec = None
        self.last = None
        if packed:
            from .packed_history import PackedHistory

            self.codec = PackedHistory()

    def bind(self, module, inputs, kwargs):
        self.current += 1
        kwargs["feat_cache"] = self
        return inputs, kwargs

    def release_read(self):
        self.last = None

    def __getitem__(self, index):
        if index in self.finished:
            raise RuntimeError("Unexpected reuse of final Wan state")
        value = self.slots.get(index)
        if isinstance(value, tuple):
            path, shape, count = value
            if self.codec:
                # Diffusers can inspect the same slot several times in one convolution.
                if self.last is None or self.last[0] != index:
                    self.last = None
                    self.last = (index, self.codec.read(path, shape, count))
                return self.last[1]
            return torch.from_file(str(path), shared=False, size=count, dtype=torch.float32).view(shape)
        return value

    def __setitem__(self, index, value):
        self.last = None
        previous = self.slots.get(index)
        # Per-layer decoding writes a slot only after it has consumed its last input.
        if self.current == self.chunks:
            self.finished.add(index)
            value = None
        if isinstance(value, torch.Tensor) and value.nbytes >= self.minimum:
            if value.dtype != torch.float32 or value.device.type != "cpu":
                raise ValueError("Expected a CPU FP32 activation")
            # Alternate filenames so the previous mapping can still be live during assignment.
            self.generation[index] = 1 - self.generation.get(index, 0)
            path = self.root / f"state-{index}-{self.generation[index]}.bin"
            if self.codec:
                descriptor, size = self.codec.write(path, value)
            else:
                value.contiguous().numpy().tofile(path)
                descriptor, size = value.numel(), value.nbytes
            self.bytes_written += size
            self.file_sizes[path] = size
            self.peak_bytes = max(self.peak_bytes, sum(self.file_sizes.values()))
            value = (path, value.shape, descriptor)
        self.slots[index] = value
        if isinstance(previous, tuple):
            # Some Windows mappings may outlive the call. TemporaryDirectory cleans these up.
            try:
                previous[0].unlink()
                self.file_sizes.pop(previous[0], None)
            except PermissionError:
                pass


def normalize_once(module, x):
    # F.normalize creates a private output. Keep the FP32 operation order
    # of WanRMS_norm but avoid three full-size temporary feature maps.
    y = F.normalize(x, dim=1 if module.channel_first else -1)
    return y.mul_(module.scale).mul_(module.gamma).add_(module.bias)


@contextmanager
def striped_decoder(
    model,
    root,
    metrics,
    device="cuda",
    stripe_mib=32,
    spill_bytes=8 * MIB,
    per_layer=True,
    chunks=None,
    packed=False,
    loader=None,
):
    """Install instance-local forwards only during the VAE call."""
    with TemporaryDirectory(dir=root, prefix="vae-") as directory:
        history = FileHistory(
            directory, minimum=spill_bytes, chunks=chunks if per_layer else None, packed=packed
        )
        decoder = model.decoder
        if (
            decoder.up_blocks[-1].upsampler is not None
            or decoder.up_blocks[-1].avg_shortcut is not None
        ):
            raise ValueError("Expected final Wan residual block without resampling")
        handle = decoder.register_forward_pre_hook(history.bind, with_kwargs=True)
        changed = []

        def replace(module, forward):
            changed.append((module, vars(module).get("forward")))
            module.forward = forward

        try:
            online = bool(metrics.get("options", {}).get("online_predictive") and packed)
            ready = (
                torch.cuda.Event(blocking=True)
                if online and torch.device(device).type == "cuda"
                else None
            )
            for module in decoder.modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
                    replace(
                        module,
                        partial(stripe_conv, module, device=device, stripe_mib=stripe_mib, ready=ready),
                    )
            final = decoder.up_blocks[-1]
            if per_layer:
                replace(final, partial(last_block, final.resnets, loader=loader))
                spatial = decoder.up_blocks[-2]
                if loader is not None and not torch.is_grad_enabled() and can_fuse_spatial(spatial):
                    from diffusers.models.autoencoders.autoencoder_kl_wan import (
                        WanResidualBlock,
                        WanRMS_norm,
                    )

                    for module in decoder.modules():
                        if isinstance(module, WanRMS_norm):
                            replace(module, partial(normalize_once, module))
                    if online:
                        for module in [
                            decoder,
                            *[m for m in decoder.modules() if isinstance(m, WanResidualBlock)],
                        ]:
                            if isinstance(module.nonlinearity, torch.nn.SiLU):
                                replace(module.nonlinearity, partial(F.silu, inplace=True))
                        for layer in final.resnets:
                            if not isinstance(layer, WanResidualBlock) or layer.training:
                                raise ValueError("Expected inference-only Wan residuals")
                            replace(layer, partial(rolling_residual, layer))
                        metrics["rolling_history"] = True
                    resize, conv = spatial.upsampler.resample
                    replace(resize, lambda x: x)
                    replace(
                        conv,
                        partial(
                            stripe_conv,
                            conv,
                            device=device,
                            stripe_mib=stripe_mib,
                            upsample=True,
                            ready=ready,
                        ),
                    )
                    replace(spatial, partial(spatial_residual, spatial))
                    metrics["fused_spatial_2x"] = True
            else:
                spatial = decoder.up_blocks[-2]
                if spatial.upsampler.mode != "upsample2d" or spatial.avg_shortcut.factor_t != 1:
                    raise ValueError("Expected spatial-only Wan upsampling")
                replace(spatial, partial(before_spatial_upsample, spatial.resnets))
                replace(final, partial(finish_by_frame, spatial, final.resnets))
            yield
        finally:
            metrics.setdefault("striped_decoder", []).append(
                dict(
                    device=device,
                    per_layer=per_layer,
                    stripe_mib=stripe_mib,
                    history_bytes_written=history.bytes_written,
                    history_peak_bytes=history.peak_bytes,
                    history_final_bytes=sum(history.file_sizes.values()),
                    **(history.codec.metrics() if history.codec else {}),
                )
            )
            handle.remove()
            # Undo nested replacements in LIFO order, including the fused Conv2d.
            for module, original in reversed(changed):
                if original is None:
                    del module.forward
                else:
                    module.forward = original
