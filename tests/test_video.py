"""Offline checks, including a tiny randomly initialized Wan and the real UniPC solver."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from kiboengine.store import Store
from kiboengine.video.checkpoint import checkpoint, restore
from kiboengine.video.cli import parse
from kiboengine.video.stream import Weights

RAM = 8 * 2**30


def test_diffusion_shards_and_embedding_rows(tmp_path):
    emb = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
    save_file({"shared.weight": emb}, str(tmp_path / "weights.safetensors"))
    index = tmp_path / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"shared.weight": "weights.safetensors"}}))
    with Store(tmp_path) as store:
        weights = Weights(store, "cpu", RAM)
        ids = torch.tensor([[3, 1, 3], [1, 6, 3]])
        assert torch.equal(weights.embeddings(ids), emb[ids].float())
        assert store.read_bytes == 3 * 4 * 2
        with pytest.raises(ValueError, match="vocabulary"):
            weights.embeddings(torch.tensor([8]))
        with pytest.raises(MemoryError):
            Weights(store, "cpu", 1).load("shared.weight")


def test_meta_cleanup_after_failed_forward(tmp_path):
    ref = nn.Linear(8, 8)
    save_file(ref.state_dict(), str(tmp_path / "model.safetensors"))
    model = nn.Linear(8, 8, device="meta")
    with Store(tmp_path) as store:
        loader = Weights(store, "cpu", RAM, 1024)
        with loader.bind(model):
            with pytest.raises(RuntimeError):
                model(torch.ones(4))
            assert all(p.is_meta for p in model.parameters())
            x = torch.ones(1, 8)
            assert torch.equal(model(x), ref(x))
            assert loader.hits == 288
        assert not loader.resident and not model._forward_hooks


def test_invalid_cli(tmp_path):
    for arg in ("--steps", "--ram-mib", "--vram-mib", "--guidance", "--flow-shift"):
        with pytest.raises(SystemExit):
            parse(["--output", str(tmp_path), arg, "0"])


def test_grid():
    pytest.importorskip("diffusers")
    from kiboengine.video.wan import latent_shape

    assert latent_shape(512, 288, 17) == (1, 48, 5, 18, 32)
    for invalid in [(255, 256, 9), (256, 0, 9), (256, 256, 6)]:
        with pytest.raises(ValueError):
            latent_shape(*invalid)


@torch.inference_mode()
def test_wan_streamed_cfg_vs_two_resident_calls(tmp_path):
    pytest.importorskip("diffusers")
    from accelerate import init_empty_weights
    from diffusers import WanTransformer3DModel

    from kiboengine.video.wan import predict

    def tiny():
        return WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=16,
            in_channels=48,
            out_channels=48,
            text_dim=32,
            ffn_dim=64,
            freq_dim=16,
            num_layers=1,
        ).eval()

    torch.manual_seed(7)
    reference = tiny()
    save_file(reference.state_dict(), str(tmp_path / "model.safetensors"))
    with init_empty_weights(include_buffers=False):
        model = tiny()
    x = torch.randn(1, 48, 2, 4, 4)
    txt = torch.randn(2, 16, 32)
    t = torch.tensor(500)
    ts = t.float().expand(1, 8)
    pos, neg = [reference(x, ts, c, return_dict=False)[0] for c in txt.chunk(2)]
    with Store(tmp_path) as store, Weights(store, "cpu", RAM).bind(model):
        actual = predict(model, x, t, txt, 5.0)
        torch.testing.assert_close(actual, neg + 5 * (pos - neg), rtol=1e-4, atol=1e-5)
        assert all(p.is_meta for p in model.parameters())
        torch.testing.assert_close(predict(model, x, t, txt[:1], 1), pos, rtol=0, atol=0)
        pair = torch.cat([x, -x])
        contexts = torch.cat([txt, txt.flip(0)])
        other = predict(reference, -x, t, txt.flip(0), 5)
        together = predict(model, pair, t, contexts, 5)
        compact = predict(model, pair, t, contexts, 5, compact=True)
        torch.testing.assert_close(compact, together, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(together, torch.cat([actual, other]), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            predict(model, pair, t, txt, 1),
            reference(pair, t.float().expand(2, 8), txt, return_dict=False)[0],
        )


@pytest.mark.parametrize("pause", [1, 3, 5])
def test_unipc_resume_exact(tmp_path, pause):
    pytest.importorskip("diffusers")
    from diffusers import UniPCMultistepScheduler

    def solver():
        scheduler = UniPCMultistepScheduler(
            use_flow_sigmas=True, flow_shift=5, prediction_type="flow_prediction"
        )
        scheduler.set_timesteps(5)
        return scheduler

    def advance(s, x, start, end):
        for t in s.timesteps[start:end]:
            x = s.step(x.sin() * 0.13, t, x, return_dict=False)[0]
        return x

    options = vars(parse(["--output", str(tmp_path), "--steps", "5", "--flow-shift", "5"]))
    metrics = {"options": options, "source_index_sha256": "tiny"}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics, default=str))
    initial = torch.randn(1, 48, 2, 4, 4)
    expected = advance(solver(), initial, 0, 5)
    first = solver()
    x = advance(first, initial, 0, pause)
    checkpoint(tmp_path, x, first)
    second = solver()
    saved = restore(tmp_path, second, x.shape, metrics)
    assert metrics["resumed_after_step"] == pause
    assert torch.equal(expected, advance(second, saved, second.step_index, 5))
    options["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        restore(tmp_path, solver(), x.shape, metrics)


@torch.inference_mode()
def test_streamed_umt5_matches_padded_batch(tmp_path):
    pytest.importorskip("diffusers")
    from transformers import UMT5Config, UMT5EncoderModel

    from kiboengine.video.wan import Wan

    root = tmp_path / "text_encoder"
    config = UMT5Config(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
    )
    ref = UMT5EncoderModel(config).eval()
    config.save_pretrained(root)
    # Model the actual BF16 storage and the tied input embedding alias.
    weights = {
        k: v.bfloat16() for k, v in ref.state_dict().items() if k != "encoder.embed_tokens.weight"
    }
    save_file(weights, str(root / "model.safetensors"))
    ref.bfloat16().float()
    ids = torch.tensor([[2, 3, 5, 1, 0], [4, 1, 0, 0, 0]])
    mask = ids.ne(0).long()
    expected = ref(input_ids=ids, attention_mask=mask).last_hidden_state
    engine = Wan(tmp_path, "cpu", 8192, 0, {})
    with engine.stage("text_encoder", UMT5EncoderModel) as (model, loader):
        inputs = loader.embeddings(ids[:, :4])
        actual = model(inputs_embeds=inputs, attention_mask=mask[:, :4]).last_hidden_state
        valid = mask[:, :4].bool()
        torch.testing.assert_close(actual[valid], expected[:, :4][valid], rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_streamed_vae_matches_resident_cpu(tmp_path):
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan

    from kiboengine.video.wan import Wan

    root = tmp_path / "vae"
    vae = AutoencoderKLWan(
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
    vae.save_config(root)
    save_file(vae.state_dict(), str(root / "diffusion_pytorch_model.safetensors"))
    x = torch.randn(1, 48, 3, 2, 4)
    expected = vae.decode(x / 2 + 0.1, return_dict=False)[0]
    expected = ((expected[0].permute(1, 2, 3, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().numpy()
    engine = Wan(tmp_path, "cpu", 8192, 384, {})
    actual = engine.decode(x)
    assert engine.metrics["vae"]["resident_bytes"] == 0
    assert np.array_equal(actual, expected)
    if torch.cuda.is_available():
        engine.metrics["plan"] = {"history_mib": 8}
        assert np.array_equal(engine.decode(x), expected)
        assert 0 < engine.metrics["history"][0]["peak_bytes"] <= 8 * 2**20


def test_mp4_roundtrip(tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    from kiboengine.video.export import export
    from scripts.verify_video import compare_rgb, inspect_clip

    frames = np.zeros((9, 3, 32, 64), dtype=np.uint8).transpose(0, 2, 3, 1)
    assert not frames.flags.c_contiguous
    frames[:, :, :, 1] = np.arange(9)[:, None, None] * 24
    result = export(frames, tmp_path, lossless=True)
    assert result["master"]["frames"] == len(frames)
    assert result["unique_frames"] == 9 and result["seconds"] == 0.375
    with imageio.get_reader(tmp_path / "wan-6fps.mp4") as reader:
        assert reader.get_meta_data()["fps"] == 6 and sum(1 for _ in reader) == 9
    assert np.array_equal(imageio.imread(tmp_path / "frame-004.png"), frames[4])
    verified = inspect_clip(tmp_path, result, result)
    assert verified["wan-rgb.mkv"]["distinct_decoded"] == 9
    assert verified["wan.mp4"]["mean_absolute_rgb_error"] >= 0
    master = tmp_path / "wan-rgb.mkv"
    assert compare_rgb(master, master)["changed"] == 0
    second = tmp_path / "modified"
    second.mkdir()
    frames[4, 1, 1, 0] += 1
    export(frames, second, lossless=True)
    diff = compare_rgb(master, second / master.name)
    assert diff["samples"] == frames.size and diff["changed"] == diff["max_absolute_error"] == 1
    imageio.imwrite(tmp_path / "frame-004.png", frames[0])
    with pytest.raises(ValueError, match="PNG differs"):
        inspect_clip(tmp_path, result, result)
