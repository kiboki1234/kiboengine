"""Compara kiboengine.shape.hunyuan con el código oficial de Hunyuan3D-2 usando pesos aleatorios diminutos.

Uso: python scripts/compare_hunyuan3d.py CARPETA_DE_HUNYUAN3D-2
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[1])]

from hy3dgen.shapegen.models.autoencoders import ShapeVAE  # noqa: E402
from hy3dgen.shapegen.models.conditioner import SingleImageEncoder  # noqa: E402
from hy3dgen.shapegen.models.denoisers.hunyuan3ddit import Hunyuan3DDiT  # noqa: E402
from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402
from hy3dgen.shapegen.preprocessors import MVImageProcessorV2  # noqa: E402
from hy3dgen.shapegen.schedulers import ConsistencyFlowMatchEulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler  # noqa: E402

from kiboengine.shape import hunyuan as mine  # noqa: E402

worst = 0.0


def check(name, a, b):
    global worst
    error = ((a - b).abs().max() / a.abs().max()).item()
    worst = max(worst, error)
    print(f"{name}: diferencia relativa máxima {error:.2e}")


def build(guided):
    torch.manual_seed(1)
    dino = dict(
        hidden_size=48, num_hidden_layers=3, num_attention_heads=4, image_size=56, patch_size=14, mlp_ratio=4, use_swiglu_ffn=True,
        qkv_bias=True, layer_norm_eps=1e-6, hidden_act="gelu", layerscale_value=1.0, model_type="dinov2", num_channels=3,
    )  # fmt: skip
    encoder = dict(type="DinoImageEncoderMV", kwargs=dict(config=dino, image_size=56))
    dit = dict(in_channels=8, context_in_dim=48, hidden_size=64, mlp_ratio=4.0, num_heads=4, depth=2, depth_single_blocks=3, axes_dim=[16], qkv_bias=True, guidance_embed=guided)
    vae = dict(num_latents=20, embed_dim=8, num_freqs=8, include_pi=False, heads=4, width=64, num_decoder_layers=2, num_encoder_layers=1, qkv_bias=False, qk_norm=True, scale_factor=0.9990943042622529)
    sched = ("ConsistencyFlowMatchEulerDiscreteScheduler", dict(num_train_timesteps=1000, pcm_timesteps=100)) if guided else ("FlowMatchEulerDiscreteScheduler", dict(num_train_timesteps=1000))
    config = dict(model=dict(params=dit), vae=dict(params=vae), conditioner=dict(params=dict(main_image_encoder=encoder)), scheduler=dict(target=sched[0], params=sched[1]))
    kinds = dict(ConsistencyFlowMatchEulerDiscreteScheduler=ConsistencyFlowMatchEulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler=FlowMatchEulerDiscreteScheduler)
    official = Hunyuan3DDiTFlowMatchingPipeline(
        ShapeVAE(**vae).eval(), Hunyuan3DDiT(**dit).eval(), kinds[sched[0]](**sched[1]), SingleImageEncoder(encoder).eval(), MVImageProcessorV2(512, 0.15), "cpu", torch.float32
    )
    return config, official


with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
    for guided in (True, False):
        config, official = build(guided)
        root = Path(folder) / str(guided) / "hunyuan3d-dit-prueba"
        root.mkdir(parents=True)
        (root / "config.yaml").write_text(yaml.safe_dump(config))
        parts = dict(model=official.model, vae=official.vae, conditioner=official.conditioner)
        save_file({f"{k}.{n}": t.contiguous().clone() for k, m in parts.items() for n, t in m.state_dict().items()}, root / "model.fp16.safetensors")
        config, path = mine.find(root.parent)
        print("Con guía integrada" if guided else "Con guía clásica")

        rng = np.random.default_rng(0)
        photos = [Image.fromarray(rng.integers(0, 255, (512, 512, 3), np.uint8)) for _ in range(3)]
        views = ["frente", "izquierda", "atras"]
        encoder = mine.Encoder(path, config, "cpu", torch.float32)
        # Mismos píxeles para los dos: aquí se comparan los pesos, no el redimensionado.
        given = mine.pixels(photos, 56)
        official.conditioner.main_image_encoder.transform = lambda x: x
        theirs = official.conditioner(given[None] * 2 - 1, view_idxs=[(0, 1, 2)])["main"]
        context = encoder(photos, views)
        check("  codificador con tres fotos", theirs, context)

        denoiser = mine.Denoiser(path, config, "cpu", torch.float32)
        x = torch.randn(1, 20, 8)
        check("  difusión", official.model(x, torch.tensor([0.37]), dict(main=context), guidance=torch.tensor([5.0])), denoiser(x, 0.37, context, 5.0))

        decoder = mine.Decoder(path, config, "cpu", torch.float32)
        points = torch.rand(300, 3) * 2 - 1
        decoder.prepare(x)
        check("  decodificador", official.vae.geo_decoder(points[None], latents=official.vae(x / official.vae.scale_factor))[0, :, 0], decoder.sign * decoder(points))

        got = mine.sample(denoiser, config, context, steps=5, guidance=5.0, seed=3, tokens=20, pause=lambda: None, report=lambda _: None)
        official.prepare_image = lambda _: dict(image=given[None] * 2 - 1, view_idxs=[(0, 1, 2)])
        want = official(None, num_inference_steps=5, guidance_scale=5.0, generator=torch.Generator().manual_seed(3), output_type="latent", enable_pbar=False)
        check("  cinco pasos completos", want, got)
print(f"Peor diferencia: {worst:.2e}")
raise SystemExit(worst > 1e-4)
