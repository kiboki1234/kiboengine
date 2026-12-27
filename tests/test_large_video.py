"""Wan A14B por trozos frente a la implementación oficial de diffusers, con pesos diminutos."""

import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("diffusers")
from diffusers import AutoencoderKLWan, WanTransformer3DModel  # noqa: E402

from kiboengine.video import large  # noqa: E402

NAMES = [
    ("condition_embedder.time_embedder.linear_1", "time_embedding.0"),
    ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
    ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
    ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
    ("condition_embedder.time_proj", "time_projection.1"),
    ("attn1", "self_attn"), ("attn2", "cross_attn"), (".to_out.0.", ".o."),
    (".to_q.", ".q."), (".to_k.", ".k."), (".to_v.", ".v."),
    ("proj_out", "head.head"), ("ffn.net.0.proj", "ffn.0"), ("ffn.net.2", "ffn.2"), (".norm2.", ".norm3."),
]  # fmt: skip


def original(name):
    if name == "scale_shift_table":
        return "head.modulation"
    for a, b in NAMES:
        name = name.replace(a, b)
    return name.replace("scale_shift_table", "modulation")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(3)
    model = WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=24, in_channels=16, out_channels=16, text_dim=32,
        freq_dim=256, ffn_dim=80, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
    ).eval()  # fmt: skip
    root = tmp_path_factory.mktemp("wan")
    state = {original(k): v.half() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    path = root / "files" / "wan2.2_t2v_high_noise_14B_fp16.safetensors"
    path.parent.mkdir()
    save_file(state, path)
    save_file(state, path.with_name(path.name.replace("high", "low")))
    return root, model, state, path


def inputs():
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 16, 3, 8, 12, generator=g), torch.randn(1, 20, 32, generator=g)


def ours(path, adapter=None, dtype=torch.float32, **kw):
    x, text = inputs()
    with torch.inference_mode(), large.Expert(path, adapter, dtype=dtype, heads=2) as e:
        return [large.Transformer(e, **kw)(x, 937.5, text, large.rope_table(x, 2, e.dim, "cpu")) for _ in range(2)]


@pytest.mark.parametrize("tokens,work", [(4096, 1.5e12), (7, 1.0)])
def test_matches_the_official_model(tiny, tokens, work):
    _, model, _, path = tiny
    x, text = inputs()
    with torch.inference_mode():
        expected = model(x, torch.tensor([937.5]), text, return_dict=False)[0]
    assert expected.std() > 0.01
    for got in ours(path, tokens=tokens, work=work):
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-4)


def test_bf16_matches_the_official_precision_split(tiny, tmp_path):
    _, model, _, path = tiny
    x, text = inputs()
    model.save_pretrained(tmp_path)
    half = WanTransformer3DModel.from_pretrained(tmp_path, torch_dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        exact = model(x, torch.tensor([937.5]), text, return_dict=False)[0]
        expected = half(x.bfloat16(), torch.tensor([937.5]), text.bfloat16(), return_dict=False)[0].float()
    got = ours(path, dtype=torch.bfloat16)[0].float()
    # Los trozos cambian el redondeo, pero el error frente a FP32 debe ser como el oficial.
    assert (got - exact).norm() < 1.3 * (expected - exact).norm()


@pytest.mark.parametrize("names", [("lora_down.weight", "lora_up.weight"), ("lora_A.weight", "lora_B.weight")])
def test_adapter_equals_merged_weights(tiny, tmp_path, names):
    root, _, state, path = tiny
    g, extra, merged = torch.Generator().manual_seed(5), {}, dict(state)
    for k, v in state.items():
        if v.ndim == 2 and k.startswith("blocks.") and k.endswith(".weight"):
            down, up = torch.randn(4, v.shape[1], generator=g) / 20, torch.randn(v.shape[0], 4, generator=g) / 20
            stem = "diffusion_model." + k[: -len("weight")]
            extra |= {stem + names[0]: down, stem + names[1]: up, stem + "alpha": torch.tensor(8)}  # entero, como el adaptador publicado
            merged[k] = v.float() + 2 * up @ down
    save_file(extra, tmp_path / "lora.safetensors")
    save_file({k: v.float().contiguous() for k, v in merged.items()}, tmp_path / "merged.safetensors")
    got, expected = ours(path, tmp_path / "lora.safetensors")[1], ours(tmp_path / "merged.safetensors")[1]
    torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-4)
    assert not torch.allclose(got, ours(path)[0], atol=1e-3)
    save_file({**extra, "blocks.0.self_attn.q.diff": torch.ones(2)}, tmp_path / "raro.safetensors")
    with pytest.raises(ValueError, match="no sé aplicar"):
        large.Expert(path, tmp_path / "raro.safetensors", heads=2)


@pytest.fixture(scope="module")
def pictured(tmp_path_factory):
    """La variante que parte de una imagen: 36 canales de entrada."""
    torch.manual_seed(4)
    model = WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=24, in_channels=36, out_channels=16, text_dim=32,
        freq_dim=256, ffn_dim=80, num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
    ).eval()  # fmt: skip
    root = tmp_path_factory.mktemp("wan-imagen")
    state = {original(k): v.half() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    folder = root / large.IMAGE_ADAPTER
    folder.mkdir()
    for level in ("high", "low"):
        save_file(state, root / f"wan2.2_i2v_{level}_noise_14B_fp16.safetensors")
        zero = {"blocks.0.ffn.0.lora_down.weight": torch.zeros(1, 48), "blocks.0.ffn.0.lora_up.weight": torch.zeros(80, 1)}
        save_file(zero, folder / f"{level}_noise_model.safetensors")
    torch.manual_seed(0)
    AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1, temperal_downsample=[False, True, True]).save_pretrained(root / "vae")
    return root, model


def test_image_guide_and_model_match_the_official_pipeline(pictured, tmp_path):
    from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline
    from PIL import Image

    root, model = pictured
    g = torch.Generator().manual_seed(2)
    pixels = (torch.rand(64, 96, 3, generator=g) * 255).byte().numpy()
    Image.fromarray(pixels).save(tmp_path / "a.png")
    image = large.fit(tmp_path / "a.png", 96, 64)
    vae = AutoencoderKLWan.from_pretrained(root / "vae")
    pipe = WanImageToVideoPipeline(None, None, vae, UniPCMultistepScheduler(), transformer=model)
    noise = torch.randn(1, 16, 3, 8, 12, generator=g)
    with torch.inference_mode():
        _, expected = pipe.prepare_latents(image[None], 1, 16, 64, 96, 9, torch.float32, torch.device("cpu"), None, noise)
        guide = large.look(root, image, 9, torch.device("cpu"))
        torch.testing.assert_close(guide, expected, atol=1e-5, rtol=1e-5)
        text = inputs()[1]
        x = torch.cat((noise, guide), 1)
        flow = model(x, torch.tensor([937.5]), text, return_dict=False)[0]
        with large.Expert(*large.locate(root)[0], dtype=torch.float32, heads=2) as e:
            assert e.channels == 36
            got = large.Transformer(e)(x, 937.5, text, large.rope_table(noise, 2, e.dim, "cpu"))
    torch.testing.assert_close(got, flow, atol=2e-5, rtol=2e-4)
    wide = tmp_path / "ancha.png"
    Image.fromarray(pixels).resize((400, 100)).save(wide)
    assert large.fit(wide, 96, 64).shape == (3, 64, 96)


def test_a_take_continues_from_the_last_frame(pictured, tiny, tmp_path, monkeypatch):
    pytest.importorskip("imageio.v2")
    from PIL import Image

    root = pictured[0]
    real = large.Expert
    monkeypatch.setattr(large, "Expert", lambda *x, **kw: real(*x, **{**kw, "heads": 2}))
    monkeypatch.setattr(large, "encode", lambda *x: inputs()[1])
    Image.new("RGB", (128, 64), "red").save(tmp_path / "rojo.png")
    Image.new("RGB", (128, 64), "blue").save(tmp_path / "azul.png")

    def go(name, image, model=root):
        extra = ["--image", str(image)] if image else []
        large.main(
            ["--model", str(model), "--prompt", "x", "--output", str(tmp_path / name), "--width", "128", "--height", "64",
             "--frames", "5", "--device", "cpu", "--convivencia", "maximo", *extra]
        )  # fmt: skip
        return json.loads((tmp_path / name / "metricas.json").read_text())["video"]["sha256"]

    red = go("a", tmp_path / "rojo.png")
    assert go("b", tmp_path / "azul.png") != red and go("c", tmp_path / "rojo.png") == red
    assert Image.open(tmp_path / "a" / "ultimo.png").size == (128, 64)
    with pytest.raises(SystemExit, match="otro vídeo"):
        go("a", tmp_path / "azul.png")
    with pytest.raises(SystemExit, match="necesita una imagen"):
        go("d", None)
    with pytest.raises(SystemExit, match="no admite"):
        go("e", tmp_path / "rojo.png", tiny[0])


def test_schedule_and_experts():
    s = large.sigmas(4, large.SHIFT)
    assert [round(1000 * v, 1) for v in s] == [1000.0, 937.5, 833.3, 625.0, 0.0]
    assert [v >= large.BOUNDARY for v in s[:4]] == [True, True, False, False]


def test_whole_run_resumes_with_the_same_result(tiny, tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio.v2")
    root, _, state, _ = tiny
    torch.manual_seed(0)
    AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).save_pretrained(root / "vae")
    folder = root / large.ADAPTER
    folder.mkdir(exist_ok=True)
    k = "blocks.0.ffn.0"
    a, b = state[k + ".weight"].shape
    for level in ("high", "low"):
        save_file(
            {k + ".lora_down.weight": torch.ones(2, b) / 50, k + ".lora_up.weight": torch.ones(a, 2) / 50},
            folder / f"{level}_noise_model.safetensors",
        )
    real = large.Expert
    monkeypatch.setattr(large, "Expert", lambda *x, **kw: real(*x, **{**kw, "heads": 2}))
    monkeypatch.setattr(large, "encode", lambda *x: inputs()[1])

    def go(name):
        large.main(
            ["--model", str(root), "--prompt", "x", "--output", str(tmp_path / name), "--width", "128", "--height", "64",
             "--frames", "5", "--device", "cpu", "--convivencia", "maximo"]
        )  # fmt: skip
        return large.json.loads((tmp_path / name / "metricas.json").read_text())

    whole = go("a")
    assert whole["status"] == "complete" and [s["expert"] for s in whole["steps"]] == ["ruido alto"] * 2 + ["ruido bajo"] * 2
    with imageio.get_reader(tmp_path / "a" / "wan.mp4") as r:
        assert r.get_meta_data()["fps"] == 16
    step, calls = large.Transformer.__call__, []

    def breaks(self, *x):
        calls.append(1)
        if len(calls) == 3:
            raise MemoryError("corte")
        return step(self, *x)

    monkeypatch.setattr(large.Transformer, "__call__", breaks)
    with pytest.raises(SystemExit, match="corte"):
        go("b")
    monkeypatch.setattr(large.Transformer, "__call__", step)
    again = go("b")
    assert again["sessions"] == 2 and len(again["steps"]) == 4
    assert again["video"]["sha256"] == whole["video"]["sha256"]
    assert json.dumps(again["settings"]) == json.dumps(whole["settings"])
