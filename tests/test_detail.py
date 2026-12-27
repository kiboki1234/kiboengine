"""Equivalence under token streaming and spatial convolution striping."""

from dataclasses import replace
from functools import partial
from importlib.util import find_spec

import pytest
import torch
from safetensors.torch import save_file

from kiboengine.resources import Resources
from kiboengine.store import Store
from kiboengine.video.cli import parse
from kiboengine.video.detail import (
    FileHistory,
    decode_rgb_chunks,
    feed_forward,
    final_residuals,
    stripe_conv,
    striped_decoder,
)
from kiboengine.video.planner import plan_video
from kiboengine.video.stream import Weights


def test_detail_budgets():
    hw = Resources(8, 15724, 5400, 645, 4096, 3200, 72000)
    plan = plan_video(parse(["--detail", "--low-memory", "--plan"]), hw)
    assert plan["striped_vae"] and plan["ffn_chunk"] == 512
    assert (plan["settings"]["width"], plan["settings"]["height"], plan["settings"]["frames"]) == (
        832,
        480,
        33,
    )
    assert plan["settings"]["vram_mib"] == 1480 and plan["settings"]["cache_mib"] == 0
    assert not plan["automatic_device"]
    assert plan["vae_per_layer"] and plan["estimated_mib"]["decode_cpu"] == 4864
    limited = plan_video(parse(["--detail", "--plan", "--ram-mib", "4352"]), hw)
    assert not limited["vae_per_layer"] and limited["estimated_mib"]["decode_cpu"] == 4352
    short = plan_video(parse(["--detail", "--plan", "--vram-mib", "1400"]), hw)
    assert short["settings"]["frames"] == 17
    with pytest.raises(MemoryError):
        plan_video(parse(["--detail", "--plan", "--vram-mib", "1400", "--frames", "33"]), hw)
    with pytest.raises(ValueError):
        plan_video(parse(["--detail", "--plan", "--device", "cpu"]), hw)
    with pytest.raises(MemoryError):
        plan_video(parse(["--detail", "--plan", "--vram-mib", "900"]), hw)
    for constrained in (replace(hw, disk_free=8000), replace(hw, ram_free=3000)):
        with pytest.raises(MemoryError):
            plan_video(parse(["--detail", "--plan"]), constrained)
    for args in (
        ["--frames", "85"],
        ["--frames", "80"],
        ["--extra-prompt", "test"],
        ["--vae-cpu"],
        ["--cache-mib", "32"],
    ):
        with pytest.raises(ValueError):
            plan_video(parse(["--detail", "--plan", *args]), hw)


def test_smaller_online_grid_is_explicit():
    hw = Resources(8, 15724, 5400, 645, 4096, 3200, 72000)
    base = ["--detail", "--low-memory", "--plan", "--frames", "81", "--width", "384"]
    with pytest.raises(ValueError):
        plan_video(parse(base), hw)
    plan = plan_video(parse(base + ["--height", "224", "--steps", "10"]), hw)
    opt = plan["settings"]
    assert (opt["width"], opt["height"], opt["frames"], opt["steps"]) == (384, 224, 81, 10)
    assert plan["compact_time"] and plan["split_guidance"] and plan["striped_vae"]
    assert plan["estimated_mib"]["decode_cpu"] == 3596
    assert plan["warnings"]
    with pytest.raises(MemoryError):
        plan_video(parse(base + ["--height", "224", "--ram-mib", "3500"]), hw)


def test_long_clip_preserves_requested_duration():
    hw = Resources(8, 15724, 5400, 645, 4096, 3200, 72000)
    args = ["--detail", "--low-memory", "--plan", "--frames", "81"]
    plan = plan_video(parse(args), hw)
    assert plan["split_guidance"] and plan["compact_time"]
    assert plan["settings"]["frames"] == 81
    assert plan["estimated_mib"]["decode_cpu"] == 4919 and plan["rgb_chunks"]
    assert not plan_video(parse(args + ["--ram-mib", "4700"]), hw)["vae_per_layer"]
    for budget in (["--ram-mib", "4400"], ["--vram-mib", "1400"]):
        with pytest.raises(MemoryError):
            plan_video(parse(args + budget), hw)


@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 3, 8, 25])
def test_spatial_halo_matches_full_nearest_exact(rows):
    conv = torch.nn.Conv2d(8, 5, 3, padding=1)
    x = torch.randn(2, 8, 11, 17)
    mib = rows * x.element_size() * x.shape[0] * x.shape[1] * x.shape[-1] * 2 / 2**20
    full = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest-exact")
    expected = stripe_conv(conv, full, device="cpu", stripe_mib=mib)
    actual = stripe_conv(conv, x, device="cpu", stripe_mib=mib, upsample=True)
    assert torch.equal(expected, actual)


@torch.inference_mode()
@pytest.mark.parametrize("guidance", [1.0, 5.0])
def test_long_clip_matches_original_attention(tmp_path, guidance):
    pytest.importorskip("diffusers")
    from diffusers import WanTransformer3DModel

    from kiboengine.video.wan import Wan, predict

    torch.manual_seed(73)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=48,
        out_channels=48,
        text_dim=32,
        ffn_dim=64,
        freq_dim=16,
        num_layers=2,
    ).eval()
    path = tmp_path / "transformer"
    model.save_config(path)
    save_file(model.state_dict(), str(path / "model.safetensors"))
    latent = torch.randn(1, 48, 21, 4, 6)
    original = latent.clone()
    text = torch.randn(2 if guidance > 1 else 1, 16, 32)
    t = torch.tensor(500)
    expected = predict(model, latent, t, text, guidance)
    engine = Wan(tmp_path, "cpu", 8192, 0, {"plan": {"split_guidance": True, "ffn_chunk": 17}})
    with engine.stage("transformer", WanTransformer3DModel) as (streamed, loader):
        actual = predict(streamed, latent, t, text, guidance, compact=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        assert torch.equal(latent, original)
        assert all(p.is_meta for p in streamed.parameters())
        assert loader.shared is None
        assert (loader.shared_hits > 0) == (guidance > 1)
        assert loader.store.read_bytes == sum(p.nbytes for p in model.parameters())


def test_projection_scope_limit_and_exception(tmp_path):
    save_file({"a": torch.ones(4), "b": torch.ones(5)}, str(tmp_path / "model.safetensors"))
    with Store(tmp_path) as store:
        loader = Weights(store, "cpu", 8 * 2**30)
        with pytest.raises(RuntimeError, match="end test"):
            with loader.share_projections(16):
                assert loader.load("a") is loader.load("a")
                assert loader.load("b") is not loader.load("b")
                raise RuntimeError("end test")
        assert loader.shared is None and loader.shared_peak == 16
        assert store.read_bytes == 56


def test_history_reclaims_files_and_skips_final_write(tmp_path):
    h = FileHistory(tmp_path, minimum=1, chunks=3)
    for i in range(3):
        h.bind(None, (), {})
        if i:
            assert torch.equal(h[0], torch.full((4,), float(i - 1)))
        h[0] = torch.full((4,), float(i))
        assert len(list(tmp_path.iterdir())) == int(i != 2)
    assert h.bytes_written == 32 and h.peak_bytes == 32
    with pytest.raises(RuntimeError, match="Unexpected reuse"):
        _ = h[0]


def test_file_history_two_generations(tmp_path):
    history = FileHistory(tmp_path, minimum=16)
    history[0] = "Rep"
    assert history[0] == "Rep" and history[2] is None
    x = torch.randn(2, 3, 4).transpose(1, 2)
    history[1] = x
    first = history[1]
    history[1] = -x
    assert torch.equal(first, x) and torch.equal(history[1], -x)
    del first
    history[1] = x
    assert history.bytes_written == 3 * x.nbytes


@torch.inference_mode()
def test_ffn_project_once(tmp_path):
    pytest.importorskip("diffusers")
    from diffusers.models.attention import FeedForward

    layer = FeedForward(24, inner_dim=64, activation_fn="gelu-approximate").eval()
    weights = {"ffn." + k: v for k, v in layer.state_dict().items()}
    save_file(weights, str(tmp_path / "model.safetensors"))
    x = torch.randn(2, 17, 24)
    with Store(tmp_path) as store:
        out = feed_forward(x, prefix="ffn", loader=Weights(store, "cpu", 8 * 2**30), chunk=5)
        assert store.read_bytes == sum(v.nbytes for v in weights.values())
        torch.testing.assert_close(out, layer(x), rtol=1e-5, atol=1e-6)


@torch.inference_mode()
@pytest.mark.parametrize("past", [0, 1, 2])
def test_uneven_stripes_and_causal_edges(past):
    pytest.importorskip("diffusers")
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    conv = WanCausalConv3d(8, 6, 3, padding=1)
    x = torch.randn(1, 8, 4, 31, 28)
    cache = torch.randn(1, 8, past, 31, 28) if past else None
    y = stripe_conv(conv, x, cache, device="cpu", stripe_mib=0.02)
    torch.testing.assert_close(y, conv(x, cache), rtol=1e-5, atol=1e-6)
    image = torch.randn(4, 8, 31, 28)
    spatial = torch.nn.Conv2d(8, 7, 3, padding=1)
    torch.testing.assert_close(
        stripe_conv(spatial, image, device="cpu", stripe_mib=0.02), spatial(image)
    )


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("per_layer", [False, True])
def test_decoder_output_before_quantizing_pixels(tmp_path, device, per_layer):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(73)
    model = AutoencoderKLWan(
        base_dim=16,
        decoder_base_dim=16,
        dim_mult=[1, 2, 4, 4],
        z_dim=48,
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_spatial=16,
        latents_mean=[0.1] * 48,
        latents_std=[0.5] * 48,
    ).eval()
    x = torch.randn(1, 48, 3, 4, 6)
    expected = model.decode(x, return_dict=False)[0]
    if device == "cpu" and per_layer:
        final = model.decoder.up_blocks[-1]
        assert final.avg_shortcut is None and final.upsampler is None
        final.forward = partial(final_residuals, final.resnets)
        try:
            assert torch.equal(model.decode(x, return_dict=False)[0], expected)
        finally:
            del final.forward
    metrics = {}
    with striped_decoder(
        model, tmp_path, metrics, device=device, stripe_mib=0.05, spill_bytes=1024, per_layer=per_layer
    ):
        actual = model.decode(x, return_dict=False)[0]
    with striped_decoder(
        model,
        tmp_path,
        metrics,
        device=device,
        stripe_mib=0.05,
        spill_bytes=1024,
        per_layer=per_layer,
        chunks=x.shape[2],
    ):
        streamed = decode_rgb_chunks(model, x)
    reference = ((actual[0].permute(1, 2, 3, 0) / 2 + 0.5) * 255).round().byte()
    assert torch.equal(torch.from_numpy(streamed), reference)
    if per_layer and find_spec("kiboengine._predict") is not None:
        weights = Weights(None, "cpu", 1024**3)
        with striped_decoder(
            model,
            tmp_path,
            metrics,
            device=device,
            stripe_mib=0.05,
            spill_bytes=1024,
            chunks=x.shape[2],
            packed=True,
            loader=weights,
        ):
            result = decode_rgb_chunks(model, x)
        assert torch.equal(torch.from_numpy(result), reference)
        assert metrics["fused_spatial_2x"]
        assert metrics["striped_decoder"][-1]["history_final_bytes"] == 0
        metrics["options"] = {"online_predictive": True}
        with striped_decoder(
            model,
            tmp_path,
            metrics,
            device=device,
            stripe_mib=0.05,
            spill_bytes=1024,
            chunks=x.shape[2],
            packed=True,
            loader=weights,
        ):
            online = decode_rgb_chunks(model, x)
        assert torch.equal(torch.from_numpy(online), reference)
        assert metrics["rolling_history"] and not metrics["striped_decoder"][-1]["history_final_bytes"]
    assert metrics["striped_decoder"][0]["device"] == device
    assert metrics["striped_decoder"][0]["history_bytes_written"] > 0
    assert all("forward" not in vars(m) for m in model.decoder.modules())
    assert not list(tmp_path.iterdir())
    print(device, "max delta", float((expected - actual).abs().max()))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
