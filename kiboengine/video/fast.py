"""Muestreo de FastWan 2.2 TI2V-5B, una versión destilada de Wan 2.2 que usa tres pasos sin guía.

Sigue la etapa DMD de FastVideo: en cada paso se estima el vídeo limpio y, salvo en el
último, se vuelve a añadir ruido nuevo hasta el nivel del paso siguiente.
https://github.com/hao-ai-lab/FastVideo (Apache 2.0)
"""

import torch

TIMESTEPS = (1000, 757, 522)
SHIFT = 8.0  # tabla de entrenamiento de DMD, independiente del flow-shift de inferencia


def levels(timesteps=TIMESTEPS):
    """Nivel de ruido más próximo de la tabla de 1000 niveles usada al entrenar."""
    s = torch.arange(1000, 0, -1, dtype=torch.float64) / 1000
    s = SHIFT * s / (1 + (SHIFT - 1) * s)
    t = torch.tensor(timesteps, dtype=torch.float64)
    return s[(1000 * s[None] - t[:, None]).abs().argmin(1)].tolist()


def sample(predict, latents, generator, report):
    """``predict(latents, t)`` devuelve la velocidad. El cálculo intermedio usa FP64."""
    sigmas = levels()
    for i, (t, sigma) in enumerate(zip(TIMESTEPS, sigmas)):
        with report(i, len(sigmas)):
            flow = predict(latents, torch.tensor(float(t), device=latents.device))
            clean = latents.double() - sigma * flow.double()
            if i + 1 < len(sigmas):
                noise = torch.randn(latents.shape, generator=generator, dtype=torch.float32)
                clean = (1 - sigmas[i + 1]) * clean + sigmas[i + 1] * noise.to(latents.device).double()
            latents = clean.float()
            if not torch.isfinite(latents).all():
                raise FloatingPointError("Non-finite latent")
    return latents
