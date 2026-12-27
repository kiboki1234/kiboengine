"""Hunyuan3D-2mv con pesos aleatorios diminutos. La comparación con el código oficial está en scripts/compare_hunyuan3d.py."""

import json

import pytest
import torch
import yaml
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from kiboengine.run import inspect
from kiboengine.shape import cli, hunyuan

W, C, H = 32, 24, 4  # ancho de la difusión, ancho del codificador y cabezas


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(5)
    out = {}

    def lin(name, a, b, bias=True):
        out[name + ".weight"] = torch.randn(b, a) / a**0.5
        if bias:
            out[name + ".bias"] = torch.randn(b) / 10

    def ln(name, n):
        out[name + ".weight"], out[name + ".bias"] = torch.ones(n), torch.zeros(n)

    e = hunyuan.Encoder.PREFIX
    out[e + "embeddings.cls_token"] = torch.randn(1, 1, C)
    out[e + "embeddings.position_embeddings"] = torch.randn(1, 5, C)
    out[e + "embeddings.patch_embeddings.projection.weight"] = torch.randn(C, 3, 14, 14) / 14
    out[e + "embeddings.patch_embeddings.projection.bias"] = torch.zeros(C)
    ln(e + "layernorm", C)
    for i in range(2):
        b = f"{e}encoder.layer.{i}."
        ln(b + "norm1", C), ln(b + "norm2", C)
        for n in ("query", "key", "value"):
            lin(f"{b}attention.attention.{n}", C, C)
        lin(b + "attention.output.dense", C, C), lin(b + "mlp.weights_in", C, 2 * C), lin(b + "mlp.weights_out", C, C)
        out[b + "layer_scale1.lambda1"] = out[b + "layer_scale2.lambda1"] = torch.ones(C)
        out[b + "layer_scale2.lambda1"] = torch.ones(C)
    lin("model.latent_in", 8, W), lin("model.cond_in", C, W), lin("model.time_in.in_layer", 256, W), lin("model.time_in.out_layer", W, W)
    lin("model.final_layer.linear", W, 8), lin("model.final_layer.adaLN_modulation.1", W, 2 * W)
    for i in range(2):
        for s in ("img", "txt"):
            b = f"model.double_blocks.{i}.{s}_"
            lin(b + "mod.lin", W, 6 * W), lin(b + "attn.qkv", W, 3 * W), lin(b + "attn.proj", W, W), lin(b + "mlp.0", W, 2 * W), lin(b + "mlp.2", 2 * W, W)
            for n in ("query", "key"):
                out[f"{b}attn.norm.{n}_norm.scale"] = torch.ones(W // H)
    for i in range(11):  # más de diez: el orden es numérico, no alfabético
        b = f"model.single_blocks.{i}."
        lin(b + "modulation.lin", W, 3 * W), lin(b + "linear1", W, 5 * W), lin(b + "linear2", 3 * W, W)
        for n in ("query", "key"):
            out[f"{b}norm.{n}_norm.scale"] = torch.ones(W // H)
    lin("vae.post_kl", 8, W), lin("vae.encoder.no_se_lee", 2, 2)
    b = "vae.transformer.resblocks.0."
    ln(b + "ln_1", W), ln(b + "ln_2", W), lin(b + "attn.c_qkv", W, 3 * W, False), lin(b + "attn.c_proj", W, W), lin(b + "mlp.c_fc", W, W), lin(b + "mlp.c_proj", W, W)
    g = "vae.geo_decoder."
    b = g + "cross_attn_decoder."
    lin(g + "query_proj", 51, W), lin(g + "output_proj", W, 1), ln(g + "ln_post", W)
    for n in ("ln_1", "ln_2", "ln_3"):
        ln(b + n, W)
    lin(b + "attn.c_q", W, W, False), lin(b + "attn.c_kv", W, 2 * W, False), lin(b + "attn.c_proj", W, W), lin(b + "mlp.c_fc", W, W), lin(b + "mlp.c_proj", W, W)

    root = tmp_path / "Hunyuan3D-2mv"
    folder = root / "hunyuan3d-dit-v2-mv"
    folder.mkdir(parents=True)
    dino = dict(num_attention_heads=H, layer_norm_eps="1.e-6", image_size=28, patch_size=14)
    config = dict(
        model=dict(params=dict(num_heads=H, hidden_size=W, in_channels=8)),
        vae=dict(params=dict(heads=H, num_freqs=8, include_pi=False, num_latents=12, scale_factor=0.99)),
        conditioner=dict(params=dict(main_image_encoder=dict(kwargs=dict(config=dino)))),
        scheduler=dict(target="x.FlowMatchEulerDiscreteScheduler", params=dict(num_train_timesteps=1000)),
    )
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    save_file({k: v.clone() for k, v in out.items()}, folder / "model.fp16.safetensors")
    return root


@torch.inference_mode()
def test_blocks_wait_in_ram_without_changing_the_result(model):
    config, path = hunyuan.find(model)
    x, c = torch.randn(1, 12, 8), torch.randn(1, 9, C)
    whole = hunyuan.Denoiser(path, config, "cpu", torch.float32)
    loose = hunyuan.Denoiser(path, config, "cpu", torch.float32, budget=0)
    assert loose.weights.report()["fixed"] == 0 and loose.weights.report()["blocks"] == 13
    assert torch.equal(whole(x, 0.3, c), loose(x, 0.3, c))
    assert not any(n.startswith(("vae.", "conditioner.")) for n in whole.weights.rest)


@torch.inference_mode()
def test_every_photo_counts_and_the_corner_is_outside(model):
    config, path = hunyuan.find(model)
    encoder = hunyuan.Encoder(path, config, "cpu", torch.float32)
    photo = Image.new("RGB", (64, 64), "red")
    same = encoder([photo, photo], ["frente", "atras"])
    assert same.shape == (1, 10, C) and not torch.allclose(same[:, :5], same[:, 5:])
    decoder = hunyuan.Decoder(path, config, "cpu", torch.float32)
    decoder.prepare(torch.randn(1, 12, 8))
    assert decoder(torch.tensor([[1.0, 1, 1], [-1, 1, 1], [1, -1, -1], [-1, -1, -1]])).median() <= 0


def test_turbo_uses_its_own_instants():
    config = dict(scheduler=dict(target="ConsistencyFlowMatchEulerDiscreteScheduler", params=dict(num_train_timesteps=1000, pcm_timesteps=100)))
    times = hunyuan.schedule(config, 5)
    assert times[0] == 0 and times[-1] == 1 and times[1] == pytest.approx(199 / 999)


def test_from_photos_to_a_file(model, tmp_path, monkeypatch, capsys):
    plan = inspect(model)
    assert plan["mode"] == "3d" and plan["photos"]
    for name in ("frente", "atras"):
        image = Image.new("RGB", (300, 300), "white")
        ImageDraw.Draw(image).ellipse((80, 40, 220, 260), fill="blue")
        image.save(tmp_path / f"{name}.png")
    monkeypatch.setattr(cli.mesh, "surface", lambda query, n, real=cli.mesh.surface: real(lambda p: query(p) * 0 + 0.6 - p.norm(dim=1), 64))
    cli.main([str(tmp_path / "frente.png"), "--atras", str(tmp_path / "atras.png"), "--model", str(model), "--output", str(tmp_path / "o"), "--steps", "2", "--device", "cpu", "--convivencia", "maximo"])
    found = json.loads((tmp_path / "o" / "metricas.json").read_text("utf-8"))
    assert found["shape_photos"] == ["frente", "atras"] and found["guidance"] == 5.0 and found["triangles"] > 1000
    assert "Fotos que dan forma: frente, atras" in capsys.readouterr().out


def test_incomplete_model_is_reported(model):
    next(model.rglob("*.safetensors")).unlink()
    with pytest.raises(ValueError, match="Faltan los pesos"):
        inspect(model)
