"""Cómo se elige cada palabra a partir de las puntuaciones del modelo."""

import math

import numpy as np


def check(temperature=None, top_p=None, seed=None):
    """Valida las opciones. ``None`` si toca elegir siempre la palabra más probable."""

    def number(name, value, low, high):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and low <= value <= high):
            raise ValueError(f"{name} debe ser un número entre {low} y {high}")
        return float(value)

    temperature = number("temperature", 0 if temperature is None else temperature, 0, 2)
    top_p = number("top_p", 1 if top_p is None else top_p, 0, 1)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed debe ser un número entero")
    return dict(temperature=temperature, top_p=top_p, seed=seed) if temperature > 0 else None


def sampler(options):
    """Función que elige un token de un vector de puntuaciones, o ``None`` para el más probable."""
    if not options:
        return None
    temperature, top_p = options["temperature"], options["top_p"]
    seed = options["seed"]
    rng = np.random.default_rng(None if seed is None else seed % 2**64)

    def pick(logits):
        z = np.asarray(logits, np.float64)
        p = np.exp((z - z.max()) / temperature)
        p /= p.sum()
        if top_p < 1:  # el grupo más pequeño que suma ``top_p``, con la más probable siempre dentro
            order = np.argsort(-p, kind="stable")
            total = np.cumsum(p[order])
            keep = order[: int(np.searchsorted(total, top_p)) + 1]
            return int(keep[min(np.searchsorted(np.cumsum(p[keep]), rng.random() * p[keep].sum(), side="right"), len(keep) - 1)])
        return int(min(np.searchsorted(np.cumsum(p), rng.random(), side="right"), len(p) - 1))

    return pick
