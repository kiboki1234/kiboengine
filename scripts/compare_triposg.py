"""Compara kiboengine.shape con el código oficial de TripoSG usando pesos aleatorios diminutos.

Uso: python scripts/compare_triposg.py CARPETA_DE_TRIPOSG
"""

import sys
import tempfile
import types
from pathlib import Path

import torch

SOURCE = Path(sys.argv[1])
# diso solo interviene al extraer la malla oficial, que aquí no se compara.
stub = types.ModuleType("diso")
stub.DiffDMC = None
sys.modules["diso"] = stub
sys.path[:0] = [str(SOURCE), str(Path(__file__).resolve().parents[1])]

from triposg.models.autoencoders import TripoSGVAEModel  # noqa: E402
from triposg.models.transformers import TripoSGDiTModel  # noqa: E402
from triposg.schedulers import RectifiedFlowScheduler  # noqa: E402

from kiboengine.shape.cli import sample  # noqa: E402
from kiboengine.shape.model import Decoder, Denoiser  # noqa: E402

torch.manual_seed(0)
NAME = "diffusion_pytorch_model.safetensors"
worst = 0.0


def check(name, a, b):
    global worst
    error = ((a - b).abs().max() / a.abs().max()).item()
    worst = max(worst, error)
    print(f"{name}: diferencia relativa máxima {error:.2e}")


with tempfile.TemporaryDirectory() as folder, torch.no_grad():
    folder = Path(folder)
    dit = TripoSGDiTModel(
        num_attention_heads=4, width=64, in_channels=8, num_layers=5, cross_attention_dim=32
    ).eval()
    vae = TripoSGVAEModel(
        latent_channels=8,
        num_attention_heads=4,
        width_encoder=32,
        width_decoder=64,
        num_layers_encoder=1,
        num_layers_decoder=3,
    ).eval()
    dit.save_pretrained(folder / "transformer")
    vae.save_pretrained(folder / "vae")
    mine = Denoiser(folder / "transformer" / NAME, "cpu", torch.float32, heads=4)
    x, c = torch.randn(2, 50, 8), torch.randn(2, 17, 32)
    t = torch.tensor([640.0, 640.0])
    check("transformador", dit(x, t, encoder_hidden_states=c).sample, mine(x, 640.0, c))

    z, q = torch.randn(1, 50, 8), torch.rand(1, 300, 3) * 2 - 1
    decoder = Decoder(folder / "vae" / NAME, "cpu", torch.float32, heads=4)
    decoder.prepare(z)
    check("decodificador", -vae.decode(z, q).sample[0, :, 0], decoder(q[0]))

    c = c[:1]
    got = sample(
        mine,
        c,
        steps=6,
        guidance=7.0,
        seed=3,
        tokens=50,
        pause=lambda: None,
        report=lambda i: None,
    )
    scheduler = RectifiedFlowScheduler()
    scheduler.set_timesteps(6)
    w = torch.randn(1, 50, 8, generator=torch.Generator().manual_seed(3))
    both = torch.cat((torch.zeros_like(c), c))
    for t in scheduler.timesteps:
        flow = dit(torch.cat([w] * 2), t.expand(2), encoder_hidden_states=both).sample
        u, v = flow.chunk(2)
        w = scheduler.step(u + 7 * (v - u), t, w, return_dict=False)[0]
    check("muestreo completo", w, got)

sys.exit(0 if worst < 1e-3 else 1)
