"""Qwen3.5 y 3.6 con expertos, en GGUF: tres de cada cuatro capas llevan atención lineal.

Una capa lineal no guarda las palabras leídas: las resume en una matriz por cabeza, que siempre ocupa lo mismo. Los expertos se
leen del disco como en ``quant.py``. Además, cada capa tiene un experto fijo que atiende a todas las palabras y vive en la RAM.
"""

import ctypes
import os
import time

import numpy as np

from .bucle import Start, Word
from .core.native import Dense3, Layer
from .core.store import Packed
from .gemma_gpu import Board
from .quant import Quant
from .sights import CELLS, Sees, spans
from .swarm import Lost
from .swarm_gpu import GpuError

PIECE = 512  # tokens que pasan juntos por una atención


class Hybrid(Sees, Quant):
    card = None

    def __init__(self, root, **options):
        self.desk, self.lost = None, False
        self.plain = self.early = None
        self.heard = []  # las tandas leídas: si falla la tarjeta, se repiten en la CPU
        options["memo"] = None  # lo leído no se puede guardar por tramos: las capas lineales solo conservan el resumen final
        super().__init__(root, **options)
        if self.seat:  # ya viven en la tarjeta
            for w in self.layers:
                w["asks"] = w["o"] = None
        if self.card and self.card.says:  # y la tabla de palabras: su RAM queda para expertos
            room, self.head = self.head.nbytes // self.expert_bytes, None
            self.cache.limit = max(self.cache.limit, min(self.most, self.cache.limit + room))

    head_there = os.environ.get("KIBO_PALABRAS") == "1"  # la palabra final en la tarjeta: medido, solo empata y quita sitio a los expertos

    def scores(self, x):
        if self.card and self.card.says:
            t = time.perf_counter()
            try:
                y = self.card.scores(np.ascontiguousarray(x[0], np.float32))
                self.times["head"] += time.perf_counter() - t
                return y
            except GpuError as exc:
                self.lose_card(str(exc))
        return super().scores(x)

    @staticmethod
    def card_class():
        from .hybrid_gpu import HybridCard

        return HybridCard

    @property
    def seat(self):
        """La tarjeta, si lleva la atención."""
        return self.card if self.card and self.card.spots else None

    def lose_card(self, reason):
        gone = self.seat is not None
        super().lose_card(reason)
        if self.head is None:
            self.head = self.packed(self.head_key)
        if gone:
            self.lost = True
            for l, w in enumerate(self.layers):
                w.update(self.matrices(l))
                self.steps[l].g_fixed = 0

    def close(self):
        super().close()
        if self.desk:
            self.lib.kibo_desk_free(self.desk)
            self.desk = None

    def setup_rope(self, c):
        f = self.family
        self.rope_scale = 1.0
        self.inv = np.float32(1) / np.float32(f.theta) ** (np.arange(0, f.turn, 2, dtype=np.float32) / f.turn)
        # Cada giro sigue uno de los tres números del sitio de una palabra: orden, fila o columna. En el texto los tres son iguales.
        self.side = np.zeros(len(self.inv), np.int64)
        for k in (1, 2):
            self.side[k : 3 * f.sections[k] : 3] = k

    def matrix(self, name, shape):
        if self.files.info.get(name, (0, 0, ()))[2] != shape:
            raise ValueError(f"Falta {name} o tiene otra forma")
        return self.packed(name), None

    def asks(self, l):
        """Matrices de entrada de la atención, con sus filas."""
        f = self.family
        if f.linear[l]:
            keys, wide = f.state_groups * f.state, f.state_heads * f.state
            return ("attn_qkv", 2 * keys + wide), ("attn_gate", wide)
        wide, keys = self.q * self.d, self.k * self.d
        return ("attn_q", 2 * wide), ("attn_k", keys), ("attn_v", keys)

    def matrices(self, l):
        linear, f = self.family.linear[l], self.family
        out, wide = ("ssm_out", f.state_heads * f.state) if linear else ("attn_output", self.q * self.d)
        return dict(asks=[self.matrix(f"blk.{l}.{n}.weight", (rows, self.h)) for n, rows in self.asks(l)], o=self.matrix(f"blk.{l}.{out}.weight", (self.h, wide)))

    def load_layer(self, l):
        self.desk = self.desk or self.lib.kibo_desk()
        if self.plain is None:
            self.plain = np.empty((1, self.h), np.float32)
        f, info, p, h = self.family, self.files.info, f"blk.{l}.", self.h
        small = lambda name: np.ascontiguousarray(self.floats(p + name), np.float32)  # noqa: E731
        w = dict(norm1=small("attn_norm.weight"), norm2=small("post_attention_norm.weight"), router=small("ffn_gate_inp.weight"))
        d = Dense3(h=h, eps=self.eps, turn=f.turn, linear=f.linear[l], mid=0)
        if f.linear[l]:
            wide = f.state_heads * f.state
            d.heads, d.groups, d.d = f.state_heads, f.state_groups, f.state
            names = dict(alpha="ssm_alpha.weight", beta="ssm_beta.weight", bias="ssm_dt.bias", decay="ssm_a", conv="ssm_conv1d.weight", head_norm="ssm_norm.weight")
        else:
            wide = self.q * self.d
            d.heads, d.groups, d.d = self.q, self.k, self.d
            names = dict(q_norm="attn_q_norm.weight", k_norm="attn_k_norm.weight")
            w["sinks"] = np.full(self.q, -1e30, np.float32)
        d.wide = wide
        for i, (_, rows) in enumerate(self.asks(l)):
            d.ask_rows[i] = rows
        for name, long in names.items():
            w[name] = small(long)
        if "conv" in w:
            w["conv"] = np.ascontiguousarray(w["conv"].T)  # por antigüedad y después por canal
        for name in (*names, "sinks"):
            if name in w:
                setattr(d, name, w[name].ctypes.data)
        w.update(self.matrices(l))
        for name, shape in (("gate", (f.shared, h)), ("up", (f.shared, h)), ("down", (h, f.shared))):
            w["fixed_" + name] = self.matrix(f"{p}ffn_{name}_shexp.weight", shape)
        w.update(fixed=small("ffn_gate_inp_shexp.weight").reshape(-1), router_bias=np.zeros(self.experts, np.float32), experts=f.expert_table(info, l), extras=[], mixer=d)
        codes = [Packed.CODES[info[f"{p}{n}.weight"][3]] for n in f.packs]
        w["format"] = sum(c << 8 * (i + 1) for i, c in enumerate(codes))
        for path in {path for row in w["experts"] for path, _, _ in row}:
            self.number(path)
        return w

    def forget(self):
        super().forget()
        self.heard = []
        self.places, self.turned = None, 0  # sitios de las palabras de esta lectura, y el de la próxima
        if self.early:  # una lectura que se interrumpió
            self.early[1].exception()
            self.early = None
        if self.seat:
            try:
                self.card.clear()
            except GpuError as exc:
                self.lose_card(str(exc))
        self.lost = False
        # Por capa lineal: los tres últimos tokens de la convolución y el resumen de cada cabeza.
        self.states = self.blank()

    def blank(self):
        f = self.family
        both = (2 * f.state_groups + f.state_heads) * f.state
        return {l: (np.zeros((3, both), np.float32), np.zeros((f.state_heads, f.state, f.state), np.float32)) for l in range(self.n) if f.linear[l]}

    # ----- Varias conversaciones a la vez: el resumen de cada una vive en la tarjeta, si la atención está allí -----

    OWNED = "pos", "memory", "images", "states", "places", "turned"

    def lane(self, before=None):
        own = super().lane(before)
        own.images, own.places, own.turned = (), None, before.turned if before else 0
        own.states = {l: (a.copy(), b.copy()) for l, (a, b) in before.states.items()} if before else self.blank()
        own.home = None
        if self.seat:
            try:
                own.home = self.card.home(before and before.home)
            except GpuError as exc:
                self.lose_card(str(exc))
                raise Lost from None
        return own

    def swap(self, own):
        super().swap(own)
        if own.home and self.card:
            own.home = self.card.move(own.home)

    def settle_in(self, tokens):
        self.places, self.turned = self.place(tokens)

    def together(self, parts):
        if self.lost:
            raise Lost
        out = super().together(parts)
        if self.lost:
            raise Lost
        return out

    def step_alone(self, own, token):
        if self.lost:
            raise Lost
        with self.inside(own):
            out = self.go([token])  # sin ``run``: lo que hay que repetir si falla la tarjeta no es esta conversación
        if self.lost:
            raise Lost
        return out

    def let_go(self, lanes):
        if self.card and (homes := [own.home for own in lanes if own.home]):
            try:
                self.card.vacate(homes)
            except GpuError as exc:
                self.lose_card(str(exc))

    def memory_bytes(self, tokens):
        return super().memory_bytes(tokens) + sum(a.nbytes + b.nbytes for a, b in self.states.values())

    def foresee(self, l, x):
        """Al leer: la tarjeta empieza la atención mientras aquí se piden al disco los expertos que harán falta."""
        n = len(x)
        if self.seat and not self.lanes and self.family.linear[l] and n > 1 and n % PIECE != 1:
            w, crew = self.layers[l], self.card.crew
            x1, d = np.ascontiguousarray(self.rms(x, w["norm1"]), np.float32), w["mixer"]
            small = np.empty((n, 2 * d.heads), np.float32)
            self.lib.kibo_gates3(self.engine[1], ctypes.byref(d), x1.ctypes.data, n, small.ctypes.data)
            self.early = l, crew.submit(self.timed_gpu, crew.blend, l, x1, small)
        super().foresee(l, x)

    def attention(self, l, x):
        if self.early:
            (_, job), self.early = self.early, None
            try:
                return job.result()
            except GpuError as exc:
                self.lose_card(str(exc))
                raise Lost from None
        parts = [self.blend(l, x[a : a + PIECE], self.pos + a) for a in range(0, len(x), PIECE)]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def blend(self, l, x, start):
        x = np.ascontiguousarray(x, np.float32)
        if self.seat:
            try:
                return self.blend_there(l, x, start)
            except GpuError as exc:
                self.lose_card(str(exc))
        if self.lost:
            raise Lost
        w = self.layers[l]
        return self.linear(self.compare_all(l, x, self.linears(x, *w["asks"]), start), *w["o"])

    def blend_there(self, l, x, start):
        """Con las matrices en la tarjeta. Una capa lineal es un solo viaje."""
        card, d, n = self.card, self.layers[l]["mixer"], len(x)
        crew, stride = card.crew, sum(d.ask_rows)
        if d.linear:
            small = np.empty((n, 2 * d.heads), np.float32)
            self.lib.kibo_gates3(self.engine[1], ctypes.byref(d), x.ctypes.data, n, small.ctypes.data)
            if n > 1:
                return crew.submit(self.timed_gpu, crew.blend, l, x, small).result()
            return card.errand(card.plans[l][0], x[0], self.h, card.reply, small)[None].copy()
        asks, last = card.spots[l]
        if n > 1:
            raw = crew.submit(self.timed_gpu, crew.fixed, asks, x).result()
            seen = self.compare_all(l, x, raw, start)
            if self.lost:
                raise Lost
            return crew.submit(self.timed_gpu, crew.fixed, [last], seen).result()[0]
        raw = card.errand(card.plans[l][0], x[0], stride, card.raw)[None]
        return card.errand(card.plans[l][1], self.compare_all(l, x, raw, start)[0], self.h, card.reply)[None].copy()

    def compare_all(self, l, x, raw, start):
        """La atención en la CPU, con las proyecciones ``raw`` ya hechas."""
        w, n = self.layers[l], len(x)
        d = w["mixer"]
        if self.family.linear[l]:
            d.past, d.state = (a.ctypes.data for a in self.states[l])
        else:
            memory = self.memory[l]
            d.at = memory.room(start, n)
            d.keys, d.values, d.room = memory.keys.ctypes.data, memory.values.ctypes.data, memory.keys.shape[1]
            if self.places is None:
                angle = np.arange(start, start + n, dtype=np.float32)[:, None] * self.inv
            else:
                first = start - self.pos
                angle = np.ascontiguousarray(self.places[first : first + n, self.side]) * self.inv  # escoger columnas las deja giradas en la memoria
            cos, sin = np.cos(angle), np.sin(angle)
            d.cos, d.sin = cos.ctypes.data, sin.ctypes.data
            if n > 1:  # comparar muchos con muchos también puede ir a la tarjeta
                queries = self.pool.take((n, self.q, self.d))
                self.lib.kibo_ask3(self.engine[1], ctypes.byref(d), *(r.ctypes.data for r in raw), n, queries.ctypes.data)
                out = self.compare_tokens(l, queries, memory, d.at, self.d**-0.5)
                self.lib.kibo_leave3(self.engine[1], ctypes.byref(d), raw[0].ctypes.data, n, out.ctypes.data)
                return out.reshape(n, -1)
        raw = np.concatenate(raw, 1) if isinstance(raw, list) else raw
        out = np.empty((n, d.wide), np.float32)
        self.lib.kibo_blend3(self.engine[1], ctypes.byref(d), self.desk, x.ctypes.data, raw.ctypes.data, n, out.ctypes.data)
        return out

    def fixed(self, l, x):
        """El experto que atiende a todas las palabras."""
        w = self.layers[l]
        x = np.ascontiguousarray(x, np.float32)
        share = 1 / (1 + np.exp(-self.steady(x, w["fixed"][None])))
        if len(x) > 1 and self.seat and self.card.fixed:
            place, form = self.card.fixed[l]
            crew = self.card.crew
            crew.form = form
            try:
                return crew.submit(self.timed_gpu, crew.expert, place, x).result() * share
            except GpuError as exc:
                self.lose_card(str(exc))
        return self.fixed_here(l, x) * share

    def fixed_here(self, l, x):
        w = self.layers[l]
        parts = [w["fixed_" + k][0] for k in ("gate", "up", "down")]
        if self.integers and len(x) > 1 and all(p.code in (8, 12, 13, 14) for p in parts):  # como lo hace la tarjeta
            return self.in_integers(x, *parts)
        gate, up = self.linears(x, w["fixed_gate"], w["fixed_up"])
        mid = np.empty_like(gate)
        self.lib.kibo_silu(gate.ctypes.data, up.ctypes.data, gate.size, mid.ctypes.data)
        return self.linear(mid, *w["fixed_down"])

    def mixture(self, l, x):
        logits = self.steady(x, self.layers[l]["router"])
        ids, share = np.empty((len(x), self.top), np.int64), np.empty((len(x), self.top), np.float32)
        self.lib.kibo_picks(self.engine[1], logits.ctypes.data, len(x), self.experts, self.top, ids.ctypes.data, share.ctypes.data)
        return self.mix(l, x, ids, share) + self.fixed(l, x)

    def embedding(self, tokens):
        return self.mixed(tokens, super().embedding)

    def place(self, tokens):
        """Los tres números del sitio de cada palabra. Las casillas de una imagen comparten orden, y detrás se sigue por su lado mayor."""
        out, at = np.empty((len(tokens), 3), np.float32), self.turned
        last = 0
        for a, b in (*spans(tokens), (len(tokens), len(tokens))):
            out[last:a] = np.arange(at, at + a - last, dtype=np.float32)[:, None]
            at += a - last
            if b > a:
                rows, cols = self.shapes[tokens[a] // CELLS]
                cell = np.asarray(tokens[a:b]) % CELLS
                out[a:b] = np.stack([np.zeros(b - a), cell // cols, cell % cols], 1) + at
                at += max(rows, cols)
            last = b
        return out, at

    def go(self, tokens):
        self.places, after = self.place(tokens)
        out = super().run(tokens)
        self.turned = after
        return out

    def run(self, tokens):
        try:
            if self.lost:
                raise Lost
            out = self.go(tokens)
            if self.lost:
                raise Lost
        except Lost:  # todo desde el principio, en la CPU y con las mismas tandas
            before = self.heard
            self.forget()
            for some in (*before, tokens):
                out = self.go(some)
            self.heard = before
        self.heard.append(list(tokens))
        return out

    # ----- Un solo token -----

    def prepare(self, l):
        w, after = self.layers[l], self.layers[l + 1] if l + 1 < self.n else None
        step = Layer(h=self.h, inner=self.i, experts=self.experts, top=self.top, eps=self.eps, form=w["format"] >> 8)
        plain = dict(x=self.state, mix=self.feed, ids=self.picked, weight=self.shares, guess=self.ahead_logits, ffn_norm=w["norm2"], router=w["router"], share=w["fixed"])
        if after:
            plain["next_norm"] = after["norm2"]
        for k, a in plain.items():
            setattr(step, k, a.ctypes.data)
        return step

    def begin(self, l, step, soon):
        w, plain = self.layers[l], self.plain
        self.lib.kibo_norm(self.engine[1], self.state.ctypes.data, 1, self.h, w["norm1"].ctypes.data, self.h, self.eps, plain.ctypes.data)
        got = np.ascontiguousarray(self.blend(l, plain, self.pos), np.float32)
        step.next = self.layers[l + 1]["router"].ctypes.data if soon else None
        self.lib.kibo_layer_choose(self.engine[1], ctypes.byref(step), got.ctypes.data)

    def starts(self):
        """Para el bucle nativo: cómo empieza cada capa. None si algo sigue en la CPU."""
        card = self.seat
        if not card or card.board.broken or not all(s.g_fixed for s in self.steps):
            return None
        if self.route_plan is None or self.route_plan[0] is not card.plans:  # cada conversación tiene los suyos
            rows = (Start * self.n)()
            for l, (row, w, plan) in enumerate(zip(rows, self.layers, card.plans, strict=True)):
                d, step = w["mixer"], self.steps[l]
                row.kind, row.step, row.norm, row.mixer = 2 if d.linear else 3, ctypes.addressof(step), w["norm1"].ctypes.data, ctypes.addressof(d)
                row.first, row.firsts, row.stride, row.wide, row.gates = ctypes.addressof(plan[0]), len(plan[0]), sum(d.ask_rows), d.wide, 8 * d.heads
                if len(plan) > 1:
                    row.second, row.seconds = ctypes.addressof(plan[1]), len(plan[1])
                step.next = self.layers[l + 1]["router"].ctypes.data if l + 1 < self.n else None
            mixed = np.empty(max(w["mixer"].wide for w in self.layers), np.float32)
            if self.plain is None:
                self.plain = np.empty((1, self.h), np.float32)
            word = Word(
                state=self.state.ctypes.data, plain=self.plain.ctypes.data, mixed=mixed.ctypes.data, packet=card.packet.ctypes.data, back=card.back.ctypes.data, desk=self.desk,
                board=ctypes.addressof(card.board), broken=ctypes.addressof(card.board) + Board.broken.offset, vigil=card.vigil.handle if card.vigil else None,
                sent=card.sent, raw=card.raw, reply=card.reply, h=self.h, more=1, eps=self.eps,
            )  # fmt: skip
            self.route_plan = card.plans, rows, word, mixed
        return self.route_plan[1:3]

    def all_layers(self):
        ready = self.starts() if self.native and self.whole else None
        if not ready:
            return self.each_layer()
        angle = np.float32(self.pos) * self.inv if self.places is None else np.ascontiguousarray(self.places[0, self.side]) * self.inv
        cos, sin = np.cos(angle), np.sin(angle)
        for l, w in enumerate(self.layers):
            if not self.family.linear[l]:
                d, memory = w["mixer"], self.memory[l]
                d.at = memory.room(self.pos, 1)
                d.keys, d.values, d.room, d.cos, d.sin = memory.keys.ctypes.data, memory.values.ctypes.data, memory.keys.shape[1], cos.ctypes.data, sin.ctypes.data
        l, stage = self.whole_word(*ready)
        if stage == 1:
            self.lose_card(f"error {ready[1].code} de la GPU en la atención")
            raise Lost
        self.after_word(l, stage)

    def meanwhile(self, l):
        """El experto fijo, si no lo lleva la tarjeta."""
        return None if self.steps[l].board and self.steps[l].g_fixed else self.fixed_here(l, self.feed)

    def finish(self, l, more):
        share = np.array([self.lib.kibo_share(self.feed.ctypes.data, self.layers[l]["fixed"].ctypes.data, self.h)], np.float32)
        token = np.zeros(1, np.int64)
        self.lib.kibo_add(self.state.ctypes.data, self.h, token.ctypes.data, share.ctypes.data, more.ctypes.data, 1)

    def in_turns(self, l, step):
        alone = step.board and step.g_fixed  # lo encargado a la tarjeta se tira, también esto
        good = super().in_turns(l, step)
        if alone and good == 1:
            self.finish(l, self.fixed_here(l, self.feed))
        return good
