"""Tres pasos de FastWan frente a la tabla del planificador de diffusers y una referencia directa."""

import pytest
import torch

diffusers = pytest.importorskip("diffusers")

from kiboengine.video.cli import parse
from kiboengine.video.fast import SHIFT, TIMESTEPS, levels, sample


def test_levels_match_training_table():
    table = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=SHIFT)
    for t, sigma in zip(TIMESTEPS, levels()):
        i = (table.timesteps - t).abs().argmin()
        assert sigma == pytest.approx(float(table.sigmas[i]), abs=1e-6)
        assert abs(sigma - t / 1000) < 3e-3


def test_exact_velocity_recovers_the_clean_video():
    """Con la velocidad real, ruido − limpio, cualquier paso debe devolver el vídeo limpio."""
    from contextlib import nullcontext

    clean = torch.randn(1, 4, 2, 3, 3)
    start = torch.randn_like(clean)
    seen = []

    def predict(x, t):
        sigma = levels((float(t),))[0]
        seen.append(float(t))
        return ((x.double() - clean.double()) / sigma).float()

    out = sample(predict, start, torch.Generator().manual_seed(0), lambda i, n: nullcontext())
    assert seen == list(map(float, TIMESTEPS))
    torch.testing.assert_close(out, clean, atol=1e-5, rtol=0)


def test_fast_fixes_sampler_options(tmp_path):
    args = parse(["--plan", "--fast"])
    assert (args.steps, args.guidance, args.flow_shift) == (3, 1.0, 5.0)
    for extra in (["--steps", "10"], ["--guidance", "4"], ["--online-predictive", "--detail"]):
        with pytest.raises(SystemExit):
            parse(["--plan", "--fast", *extra])
    with pytest.raises(SystemExit):
        parse(["--fast", str(tmp_path), "--output", str(tmp_path / "x")])
    assert parse(["--plan"]).steps is None
