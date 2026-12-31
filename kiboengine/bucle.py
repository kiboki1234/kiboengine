"""El bucle de escritura en Rust (``rust/src/lib.rs``), visto desde Python.

Mientras se escribe, las ranuras de los expertos son suyas. En cuanto otra parte del motor mira ``model.cache``, vuelven a
Python tal como estén. Si falta la biblioteca o el modelo pide algo que no sabe hacer, sigue el camino de siempre.
"""

import ctypes
import os
from pathlib import Path

import numpy as np

from .core.native import ARM, Layer
from .core.store import CHUNK, SECTOR, Slot

CALLS = "load", "state", "wait", "raise", "cancel", "forget", "guess", "learn", "board_experts", "layer_end"
CALLS += "layer_begin", "layer_choose", "norm", "brief_input", "gates3", "blend3", "errand", "vigil_touch"
READY = 24  # ranuras vacías que se preparan de antemano, si aún caben más


class Fixed(ctypes.Structure):
    _fields_ = [
        ("engine", ctypes.c_void_p),
        *((k, ctypes.c_int64) for k in ("layers", "experts", "top", "parts", "chunk", "bands")),
        *((k, ctypes.c_double) for k in ("fade", "sure")),
        *((k, ctypes.c_void_p) for k in ("score", "used", "reads", "near", "file", "offset", "size", "here", "card", "seen", "right", "logits", "ids")),
    ]


class Start(ctypes.Structure):
    """Cómo empieza una capa."""

    _fields_ = [
        ("kind", ctypes.c_int64),
        *((k, ctypes.c_void_p) for k in ("step", "norm", "mixer", "first")),
        ("firsts", ctypes.c_int64),
        ("second", ctypes.c_void_p),
        *((k, ctypes.c_int64) for k in ("seconds", "stride", "wide", "gates")),
    ]


class Word(ctypes.Structure):
    """Lo común a todas las capas de una palabra."""

    _fields_ = [
        *((k, ctypes.c_void_p) for k in ("state", "plain", "mixed", "packet", "back", "desk", "board", "broken", "vigil")),
        *((k, ctypes.c_uint64) for k in ("sent", "raw", "reply")),
        *((k, ctypes.c_int64) for k in ("h", "more")),
        ("eps", ctypes.c_double),
        *((k, ctypes.c_int64) for k in ("stage", "code", "attention", "experts")),
    ]


class Counts(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int64) for k in ("limit", "made", "hits", "misses", "guessed", "guessed_right", "card_hits", "spare")]


def library():
    """La biblioteca, o None si no está o es de otra versión."""
    name = "_bucle.dll" if os.name == "nt" else "_bucle-arm64.so" if ARM else "_bucle.so"
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name(name)))
        if lib.bucle_version() != 2:
            return None
    except (OSError, AttributeError):
        return None
    P, L, I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    for name, result, *args in (
        ("abrir", P, P, P, L, L),
        ("tomar", None, P, L, P, P, P, P, P, P, P, P),
        ("devolver", L, P, P, P, P, P, P, P, P),
        ("pedir", I, P, L, P, P, I, I),
        ("acabar", I, P, P),
        ("palabra", L, P, P, L, P),
        ("cuentas", P, P),
        ("crecer", None, P, P),
        ("tarjeta", L, P, ctypes.c_double, L, L, P),
        ("cerrar", None, P),
    ):
        function = getattr(lib, "bucle_" + name)
        function.restype, function.argtypes = result, args
    return lib


class Loop:
    """``held``: si ahora mismo las ranuras son del bucle."""

    def __init__(self, model, fade):
        self.held, self.handle = False, None
        self.model, self.lib = model, library()
        m, look = model, model.look
        if self.lib is None or look is None or look.reach != 1 or m.forecast is not None or m.gpu is not None or m.trace:
            raise ValueError("El bucle nativo no sirve para este modelo o estos ajustes")
        rows = [[(m.numbers[p[0]], p[1], p[2] if len(p) > 2 else s) for p, s in zip(places, m._cache.sizes, strict=True)] for w in m.layers for places in w["experts"]]
        self.parts = len(rows[0])
        table = np.array(rows, np.int64)
        self.file, self.offset, self.size = np.ascontiguousarray(table[:, :, 0], np.int32), np.ascontiguousarray(table[:, :, 1]), np.ascontiguousarray(table[:, :, 2])
        self.near = np.ascontiguousarray(m._cache.near[:, :, 0], np.float64)
        self.card = np.zeros((m.n, m.experts), np.uint64)
        self.none = np.zeros(0)
        calls = (ctypes.c_void_p * len(CALLS))(*(ctypes.cast(getattr(m.lib, "kibo_" + n), ctypes.c_void_p) for n in CALLS))
        address = lambda a: a.ctypes.data  # noqa: E731
        fixed = Fixed(
            m.engine[1], m.n, m.experts, m.top, self.parts, CHUNK, look.BINS, fade, look.limit[1],
            *map(address, (m.score, m.use, m.reads, self.near, self.file, self.offset, self.size, m._cache.items.here, self.card, look.seen[1:], look.right[1:], m.ahead_logits, m.picked)),
        )  # fmt: skip
        self.alive = m.score, m.use, m.reads, m._cache.items.here, look.seen, look.right, m.ahead_logits, m.picked
        self.handle = self.lib.bucle_abrir(calls, ctypes.byref(fixed), Layer.third.offset, Layer.board.offset)
        self.counts = Counts.from_address(self.lib.bucle_cuentas(self.handle))
        self.slots, self.moves = [], np.empty((64, 3), np.int64)

    def same(self):
        """Si las tablas siguen siendo las que conoce."""
        m = self.model
        now = m.score, m.use, m.reads, m._cache.items.here, m.look.seen, m.look.right, m.ahead_logits, m.picked
        return all(a is b for a, b in zip(self.alive, now, strict=True))

    def tables(self, n):
        return (np.empty(n, np.uint8), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.uint8), np.empty(n, np.uint64), np.empty((n, self.parts), np.int64))

    def take(self):
        """El bucle se queda con las ranuras."""
        m, cache = self.model, self.model._cache
        cache.busy -= m.kept
        m.kept.clear()
        e = m.experts
        held = [(0, l * e + x, s) for (l, x), s in cache.items.items()] + [(1, -1, s) for s in cache.free] + [(2, -1, s) for s in cache.leaving]
        self.slots = [s for _, _, s in held]
        kind, key, state, guess, ticket, address = self.tables(len(held))
        bases = np.empty((len(held), self.parts), np.int64)
        for i, (k, at, s) in enumerate(held):
            kind[i], key[i], state[i], guess[i], ticket[i], bases[i] = k, at, s.state, s.guess, s.ticket or 0, s.places
            address[i] = getattr(s, "address", s.places)
        counts = Counts(cache.limit, cache.made, cache.hits, cache.misses, m.guessed, m.guessed_right, 0, 0)
        self.places()
        self.lib.bucle_tomar(self.handle, len(held), *(a.ctypes.data for a in (kind, key, state, guess, ticket, bases, address)), ctypes.byref(counts))
        self.held = True

    def places(self):
        """Dónde está cada experto en la tarjeta."""
        self.card[:] = 0
        if self.model.card:
            for key, place in self.model.card.items.items():
                self.card[key] = place

    def dress(self, i, key, address):
        """Deja la ranura ``i`` como la espera Python: con sus partes a la vista."""
        slot = self.slots[i]
        slot.address = address
        slot.parts = [slot.data[a - slot.base : a - slot.base + n] for a, n in zip(address, self.size[key].tolist(), strict=True)]
        return slot

    def release(self):
        """Python recupera las ranuras."""
        self.held = False
        m, cache, e = self.model, self.model._cache, self.model.experts
        kind, key, state, guess, ticket, address = self.tables(len(self.slots))
        counts = Counts()
        self.lib.bucle_devolver(self.handle, *(a.ctypes.data for a in (kind, key, state, guess, ticket, address)), ctypes.byref(counts))
        dict.clear(cache.items)  # ``here`` ya está al día
        cache.free, cache.leaving, cache.busy = [], [], set()
        m.hoped = [set() for _ in range(m.n)]
        for i, (k, at, s, g, t, a) in enumerate(zip(*(x.tolist() for x in (kind, key, state, guess, ticket, address)), strict=True)):
            slot = self.slots[i]
            slot.ticket, slot.state, slot.guess = t or None, s, bool(g)
            if k == 0:
                where = divmod(at, e)
                dict.__setitem__(cache.items, where, self.dress(i, at, a))
                if g:
                    m.hoped[where[0]].add(where)
            else:
                (cache.free if k == 1 else cache.leaving).append(slot)
        cache.limit, cache.made, cache.hits, cache.misses = counts.limit, counts.made, counts.hits, counts.misses
        m.guessed, m.guessed_right = counts.guessed, counts.guessed_right
        if m.card:
            m.card.hits += counts.card_hits
        self.slots = []

    def grow(self):
        """Prepara ranuras vacías mientras quepan."""
        c = self.counts
        while c.spare < READY and c.made < c.limit:
            slot = Slot(self.model._cache.sizes, self.model.engine)
            self.slots.append(slot)
            self.lib.bucle_crecer(self.handle, slot.places.ctypes.data)

    def refresh(self, card, slow):
        """Tras una palabra: pasa a la tarjeta los expertos que más se usan."""
        room = len(card.free)
        n = self.lib.bucle_tarjeta(self.handle, slow, room, card.FILL, self.moves.ctypes.data)
        e = self.model.experts
        for gone, key, i in self.moves[:n].tolist():
            if gone >= 0:
                old = divmod(gone, e)
                card.here[old], self.card[old] = False, 0
                card.free.append(card.items.pop(old))
            slot, new = self.slots[i], divmod(key, e)
            address = [b + o % SECTOR for b, o in zip(slot.places.tolist(), self.offset[key].tolist(), strict=True)]
            card.keep(new, self.dress(i, key, address).parts)
            card.here[new], self.card[new] = True, card.items[new]

    def close(self):
        if self.held:
            self.release()
        if self.handle:
            self.lib.bucle_cerrar(self.handle)
            self.handle = None
