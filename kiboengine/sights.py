"""Imágenes dentro del texto: lo que tienen en común los modelos que las leen."""

import numpy as np

# Una casilla de una imagen ocupa el sitio de una palabra. Su número, mayor que cualquier palabra, dice de qué imagen es y cuál es:
# así, lo que se guarda por el texto leído (``memo``) distingue unas imágenes de otras.
SIGHT, CELLS = 2**60, 2**12


def spans(tokens):
    """[(primera, última + 1)] de las casillas seguidas de cada imagen."""
    if max(tokens, default=0) < SIGHT:
        return []
    owner = [t // CELLS if t >= SIGHT else -1 for t in tokens]
    edges = [0, *(i for i in range(1, len(owner)) if owner[i] != owner[i - 1]), len(owner)]
    return [(a, b) for a, b in zip(edges, edges[1:], strict=False) if owner[a] >= 0]


class Sees:
    """Lo que añade un modelo que lee imágenes."""

    sights, shapes, images = {}, {}, ()  # lo que se vio, cuántas casillas a lo alto y a lo ancho, y las imágenes de esta lectura

    def show(self, name, cells, shape=None):
        """Los números que ocupan en el texto las casillas ``cells`` de una imagen. ``name``: un resumen suyo, en bytes."""
        if not len(cells) or len(cells) > CELLS or cells.shape[1] != self.h or (shape and shape[0] * shape[1] != len(cells)):
            raise ValueError("La imagen no encaja en este modelo")
        first = SIGHT + int.from_bytes(name[:6], "big") * CELLS
        self.sights = {**self.sights, first // CELLS: np.ascontiguousarray(cells, np.float32)}
        self.shapes = {**self.shapes, first // CELLS: shape}
        return list(range(first, first + len(cells)))

    def keep_sights(self, firsts):
        """Olvida las imágenes que no empiezan en uno de esos números."""
        names = {f // CELLS for f in firsts}
        self.sights = {k: v for k, v in self.sights.items() if k in names}
        self.shapes = {k: v for k, v in self.shapes.items() if k in names}

    def cuts(self, tokens, starts):
        """Una imagen no se parte entre dos tandas."""
        pictures = spans(tokens)
        return sorted({next((a for a, b in pictures if a < s < b), s) for s in starts})

    def mixed(self, tokens, words):
        """Valores de un texto con imágenes. ``words``: cómo se obtienen los de las palabras."""
        ids = np.asarray(tokens)
        self.images = spans(tokens)
        if not self.images:
            return words(ids)
        x, plain = np.empty((len(ids), self.h), np.float32), ids < SIGHT
        if plain.any():
            x[plain] = words(ids[plain])
        for a, b in self.images:
            x[a:b] = self.sights[tokens[a] // CELLS][ids[a:b] % CELLS]
        return x
