"""Qwen-Image por capas frente a las implementaciones oficiales de diffusers y transformers, con pesos diminutos."""

import json
import math
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("diffusers")
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline, QwenImageTransformer2DModel  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402

from kiboengine.core import stream  # noqa: E402
from kiboengine.image import qwen  # noqa: E402

PROMPT = "a red house near the sea"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Un Qwen-Image completo en miniatura, guardado como el real."""
    root = tmp_path_factory.mktemp("qwen") / "modelo"
    torch.manual_seed(4)
    painter = QwenImageTransformer2DModel(num_layers=3, attention_head_dim=24, num_attention_heads=2, joint_attention_dim=32, axes_dims_rope=(8, 8, 8)).eval()
    text = dict(vocab_size=200, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                rope_theta=1e6, rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}, max_position_embeddings=4096)  # fmt: skip
    sight = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32, patch_size=14)
    reader = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(text_config=text, vision_config=sight)).eval()
    vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval()
    for m in (painter, reader, vae):
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(p.bfloat16().float())
    painter.bfloat16().save_pretrained(root / "transformer", max_shard_size="150KB")
    reader.bfloat16().save_pretrained(root / "text_encoder", max_shard_size="100KB")
    vae.save_pretrained(root / "vae")
    words = sorted(set(qwen.TEMPLATE.format(PROMPT).replace("<|im_end|>", " <|im_end|> ").split()))
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate([*words, "?"])}, unk_token="?"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?", pad_token="?").save_pretrained(root / "tokenizer")
    lora, g = {}, torch.Generator().manual_seed(9)
    for k, v in painter.state_dict().items():
        if k.endswith(("to_q.weight", "add_v_proj.weight", "img_mod.1.weight", "net.2.weight")):
            stem = k.removesuffix(".weight")
            lora[stem + ".lora_down.weight"] = torch.randn(4, v.shape[1], generator=g) * 0.1
            lora[stem + ".lora_up.weight"] = torch.randn(v.shape[0], 4, generator=g) * 0.1
            lora[stem + ".alpha"] = torch.tensor(2.0)
    save_file(lora, root / qwen.ADAPTER)
    return root


def official(root, dtype, merged=True):
    painter = QwenImageTransformer2DModel.from_pretrained(root / "transformer", torch_dtype=torch.float32)
    if merged:
        extra, state = load_file(root / qwen.ADAPTER), painter.state_dict()
        for k in [k for k in extra if k.endswith("down.weight")]:
            stem = k.removesuffix(".lora_down.weight")
            state[stem + ".weight"] += 0.5 * extra[stem + ".lora_up.weight"] @ extra[k]
    reader = Qwen2_5_VLForConditionalGeneration.from_pretrained(root / "text_encoder", torch_dtype=dtype).eval()
    vae = AutoencoderKLQwenImage.from_pretrained(root / "vae", torch_dtype=torch.float32)
    plan = FlowMatchEulerDiscreteScheduler(base_shift=math.log(3), max_shift=math.log(3), shift=1.0, shift_terminal=None, use_dynamic_shifting=True)
    words = PreTrainedTokenizerFast.from_pretrained(root / "tokenizer")
    return QwenImagePipeline(plan, vae, reader, words, painter.to(dtype).eval())


@pytest.mark.parametrize("merged", [False, True])
def test_painter_matches_the_official_model(tiny, merged, monkeypatch):
    monkeypatch.setattr(stream, "SMALL", 1)  # todo por el lector del núcleo, como los pesos reales
    g = torch.Generator().manual_seed(1)
    x, text = torch.randn(1, 6 * 5, 64, generator=g), torch.randn(1, 9, 32, generator=g)
    with torch.inference_mode():
        expected = official(tiny, torch.float32, merged).transformer(x, text, timestep=torch.tensor([0.9]), img_shapes=[(1, 6, 5)], return_dict=False)[0]
    assert expected.std() > 0.01
    with qwen.Painter(tiny / "transformer", tiny / qwen.ADAPTER if merged else None, dtype=torch.float32, heads=2) as p:
        rope = qwen.positions(6, 5, 9, (8, 8, 8), "cpu")
        for work in (1.5e12, 1.0):  # de una vez y por trozos
            torch.testing.assert_close(p(x, 0.9, text, rope, work=work), expected, atol=2e-5, rtol=2e-4)
        done = p.store.stats()
        assert done["ahead_ready"] > 50 * done["ahead_missed"], done


@pytest.mark.parametrize("dtype,room", [(torch.float32, 1e-4), (torch.bfloat16, 0.03)])
def test_reader_matches_the_official_model(tiny, dtype, room):
    ids = torch.randint(0, 200, (1, 40), generator=torch.Generator().manual_seed(2))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(tiny / "text_encoder", torch_dtype=dtype).eval()
    with torch.inference_mode():
        expected = model(input_ids=ids, output_hidden_states=True).hidden_states[-1].float()
    with qwen.Reader(tiny / "text_encoder", dtype=dtype) as r:
        got = r(ids[0].tolist(), 4, 2, eps=1e-5).float()
    assert (got - expected).norm() < room * expected.norm()


def test_packing_is_the_official_one():
    z = torch.randn(1, 16, 8, 12)
    x = qwen.pack(z)
    assert torch.equal(x, QwenImagePipeline._pack_latents(z, 1, 16, 8, 12)) and torch.equal(qwen.unpack(x, 4, 6), z)


def order(tiny, folder, **more):
    a = dict(model=tiny, prompt=PROMPT, output=folder, width=48, height=32, seed=5, device="cpu", convivencia="maximo", **more)
    return type("Args", (), a)()


def test_whole_image_matches_the_official_program(tiny, tmp_path, monkeypatch):
    from PIL import Image

    real = qwen.Painter.__init__
    monkeypatch.setattr(qwen.Painter, "__init__", lambda self, *a, **k: real(self, *a, heads=2, **k))
    monkeypatch.setattr(qwen, "SKIP", 5)
    info = qwen.run(order(tiny, tmp_path / "a"))
    got = np.asarray(Image.open(tmp_path / "a/imagen.png")).astype(float)
    assert info["status"] == "complete" and len(info["steps"]) == 4
    pipe = official(tiny, torch.bfloat16)
    pipe.prompt_template_encode, pipe.prompt_template_encode_start_idx = qwen.TEMPLATE, 5
    noise = qwen.pack(torch.randn(1, 16, 4, 6, generator=torch.Generator().manual_seed(5)))
    image = pipe(PROMPT, height=32, width=48, num_inference_steps=4, true_cfg_scale=1.0, latents=noise, output_type="np").images[0] * 255
    assert got.shape == image.shape == (32, 48, 3) and image.std() > 1
    assert np.abs(got - image).mean() < 1.5

    # Cortada a mitad, continúa y da la misma imagen.
    folder, begin = tmp_path / "b", qwen.Painter.__call__

    def broken(self, x, t, *a, **k):
        if t < 0.8:
            raise KeyboardInterrupt
        return begin(self, x, t, *a, **k)

    monkeypatch.setattr(qwen.Painter, "__call__", broken)
    with pytest.raises(KeyboardInterrupt):
        qwen.run(order(tiny, folder))
    monkeypatch.setattr(qwen.Painter, "__call__", begin)
    assert json.loads((folder / "metricas.json").read_text())["status"] == "failed"
    qwen.run(order(tiny, folder))
    assert np.array_equal(np.asarray(Image.open(folder / "imagen.png")), got.astype(np.uint8))


def test_files_are_checked_before_starting(tiny, tmp_path, capsys):
    qwen.check(tiny)
    assert "Archivos correctos" in capsys.readouterr().out
    from kiboengine.app.library import DRAWING, Library
    from kiboengine.run import inspect

    assert inspect(tiny)["mode"] == "imagen" and DRAWING == qwen.ADAPTER
    bad = tmp_path / "malo"
    shutil.copytree(tiny, bad)
    (bad / qwen.ADAPTER).unlink()
    with pytest.raises(FileNotFoundError):
        qwen.check(bad)
    assert "adaptador" in Library(tmp_path).describe(bad)["problem"]
