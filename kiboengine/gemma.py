"""Gemma 4 con expertos sobre el motor de ``swarm``.

Usa el archivo GGUF Q4_0 que publica Google. Sus pesos se multiplican tal como vienen, en FP32 y
sin recortar las activaciones. Solo los expertos elegidos se leen del disco.
"""

import ctypes
import math
import time

import numpy as np

from .core.native import Attend, Layer
from .core.store import Slot
from .gemma_gpu import Card
from .sights import SIGHT, Sees, spans  # noqa: F401
from .swarm import FADE, Swarm
from .swarm_gpu import GpuError

SHARED = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
PLACES = dict(zip(SHARED, ("q", "k", "v", "o", "gate", "up", "down"), strict=True))  # su nombre en el núcleo
NORMS = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_ffw_norm_1")
NORMS += ("post_ffw_norm_2", "pre_ffw_norm_2", "layer_output_scale", "ffn_gate_inp")


class Gemma(Sees, Swarm):
    mutual = False  # si las casillas de la imagen que se lee se ven entre sí
    slow = 0.985  # lo que recuerda ``use`` de cada palabra a la siguiente: aquí lo aplica la tarjeta

    def __init__(self, root, *, gpu_mib=None, library=None, video_mib=512, awake=False, **options):
        # Los expertos son pequeños: enviarlos uno a uno a la tarjeta frena. En ella va la parte fija del modelo.
        # Con una cantidad en ``gpu_mib`` se usa para expertos, como en los demás modelos. Con 0, para nada.
        super().__init__(root, gpu_mib=gpu_mib or 0, video_mib=video_mib, **options)
        self.card = None
        if self.gpu is None:
            self.job_kind = 3
        self.steps = [self.prepare(l) for l in range(self.n)]
        if gpu_mib is None and not self.trace:
            try:
                self.card = Card(self, library=library, reserve_mib=video_mib, awake=awake)
                if self.weigh and self.card.crew:
                    # La parte fija ya vive en la tarjeta: sin viaje, compensa antes.
                    self.few, _ = self.weigh_card(self.card.crew, self.card.crew.parts)
                    self.few_dense = 32 if self.few < 10**9 else 10**9
                self.lighten()
            except (GpuError, OSError, AttributeError) as exc:
                self.gpu_error = str(exc)

    def lighten(self):
        """Suelta la copia en RAM de la parte fija, que ya calcula la tarjeta: ese sitio vale más para expertos.

        Queda enlazada al archivo del disco. No ocupa RAM mientras no se toque, y si la tarjeta falla a mitad
        de una palabra el núcleo sigue leyéndola de ahí. Al leer textos solo se usa si la tarjeta también lee.
        """
        if not self.card.crew or self.few >= 10**9:
            return
        before = self.fixed_bytes()
        self.lend(lambda key: self.linked(key))
        self.given, self.few_dense = True, 2  # desde dos tokens: en la CPU habría que traerla del disco
        self.cache.limit = max(self.cache.limit, min(self.most, self.cache.limit + before // self.expert_bytes))

    def regain(self):
        """Vuelve a cargar en RAM lo que solo estaba en la tarjeta."""
        if getattr(self, "given", False):
            self.given = False
            self.cache.shrink(max(self.cache.minimum, self.cache.made - self.fixed_bytes() // self.expert_bytes))
            self.lend(self.packed)

    def fixed_bytes(self):
        return self.table.nbytes + sum(w[n].nbytes for w in self.layers for n in SHARED if n in w)

    def lend(self, get):
        for l, w in enumerate(self.layers):
            for name in SHARED:
                if name in w:
                    w[name] = get(f"blk.{l}.{name}.weight")
                    setattr(self.steps[l], PLACES[name], w[name].address)
        self.table = get("token_embd.weight")

    def close(self):
        if getattr(self, "card", None):
            self.card.close()
            self.card = None
        super().close()

    def forget(self):
        super().forget()
        if getattr(self, "card", None):
            self.card.done = 0

    def away(self):
        return self.card.items if self.card else ()

    def present(self, l):
        here = self.cache.items.here[l]
        return here | self.card.here[l] if self.card else here

    def layer_times(self):
        """Segundos del núcleo en los pasos de un token."""
        out = np.zeros(6, np.int64)
        self.lib.kibo_layer_times(self.engine[1], out.ctypes.data)
        names = "atencion", "eleccion", "espera_disco", "calculo", "espera_tarjeta", "suma"
        return {n: round(v / 1e9, 2) for n, v in zip(names, out.tolist(), strict=True)}

    def lose_card(self, reason):
        self.cache  # noqa: B018 - el bucle nativo suelta las ranuras: sus sitios en la tarjeta ya no valen
        self.gpu_error = reason
        self.card.close()
        self.card = None
        self.regain()

    def lose_gpu(self, error):
        if getattr(self, "card", None):
            self.lose_card(str(error))
        else:
            super().lose_gpu(error)

    def reader(self):
        """La tarjeta para leer textos. Con la parte fija del modelo en ella, usa esas mismas matrices."""
        return self.card.crew if getattr(self, "card", None) else self.gpu

    def on_card(self, name, x, *args):
        """Una operación de lectura en la tarjeta. None si le toca a la CPU."""
        crew = self.card.crew if self.card and len(x) >= self.few_dense else None
        if crew is None:
            return None
        try:
            return crew.submit(self.timed_gpu, getattr(crew, name), *args).result()
        except GpuError as exc:
            self.lose_card(str(exc))

    def read_text(self, l, x, ids, wanted, rows, results):
        if not (self.card and self.card.crew):
            return super().read_text(l, x, ids, wanted, rows, results)
        busy, items = np.bincount(ids.reshape(-1), minlength=self.experts), self.card.items
        away = [e for e in wanted if (l, e) in items or busy[e] >= self.few]
        near = set(away)
        self.gather(l, x, ids, [e for e in wanted if e not in near], rows, results)
        away = self.soonest(l, away, items)
        left = self.bulk(l, x, ids, away, rows, results, items) if away else ()
        if left:
            self.gather(l, x, ids, left, rows, results)

    def setup_rope(self, c):
        """Ángulos de cada tipo de capa. En las globales solo gira una parte de cada cabeza."""
        self.turns, self.angle = {}, {}
        for wide, name in ((False, "sliding_attention"), (True, "full_attention")):
            rope = c["rope_parameters"][name]
            d = self.family.global_head if wide else self.family.head
            part = rope.get("partial_rotary_factor", 1.0) if rope["rope_type"] == "proportional" else 1.0
            if rope["rope_type"] not in ("default", "proportional"):
                raise ValueError(f"RoPE no admitido: {rope['rope_type']}")
            count = int(part * d // 2)
            inv = np.zeros(d // 2, np.float32)
            inv[:count] = 1 / rope["rope_theta"] ** (np.arange(0, 2 * count, 2) / d)
            self.angle[wide] = inv / np.float32(rope.get("factor", 1.0))

    def load_layer(self, l):
        p, info, f = f"blk.{l}.", self.files.info, self.family
        out = {n: self.packed(f"{p}{n}.weight") for n in SHARED if f"{p}{n}.weight" in info}
        out.update((n, self.floats(f"{p}{n}.weight")) for n in NORMS)
        groups, d = f.shape(l)
        shapes = dict(attn_q=(self.q * d, self.h), attn_k=(groups * d, self.h), attn_output=(self.h, self.q * d))
        shapes.update(ffn_gate=(f.dense, self.h), ffn_up=(f.dense, self.h), ffn_down=(self.h, f.dense))
        if "attn_v" in out:
            shapes["attn_v"] = shapes["attn_k"]
        elif not (f.same and f.wide[l]):
            raise ValueError(f"Falta {p}attn_v.weight")
        for name, shape in shapes.items():
            if out[name].shape != shape or out[name].kind != "Q4_0":
                raise ValueError(f"Forma o formato inesperado: {p}{name}")
        scale = self.floats(p + "ffn_gate_inp.scale") * np.float32(self.h**-0.5)
        # La normalización del selector no lleva pesos: su escala se aplica una vez a la matriz.
        out.update(router=out.pop("ffn_gate_inp") * scale, each=self.floats(p + "ffn_down_exps.scale"))
        out.update(experts=f.expert_table(info, l), extras=[], sinks=np.full(self.q, -1e30, np.float32))
        for path in {path for row in out["experts"] for path, _, _ in row}:
            self.number(path)
        return out

    def load_tail(self):
        self.norm = self.floats("output_norm.weight")
        self.table = self.packed("token_embd.weight")
        self.cap = self.cfg.get("final_logit_softcapping")
        self.output = self.head = None
        if self.table.kind != "Q6_K":
            raise ValueError("Tabla de palabras en un formato inesperado")

    def shared_shapes(self):
        return [self.layers[0]["attn_q"].shape]

    def embedding(self, tokens):
        return self.mixed(tokens, self.words)

    def words(self, ids):
        rows, cols = self.table.shape
        if ids.min() < 0 or ids.max() >= rows:
            raise ValueError("Token fuera del vocabulario")
        packed = self.table.data.reshape(rows, -1)[ids]
        x = np.empty((len(ids), cols), np.float32)
        self.lib.kibo_q6_rows(packed.ctypes.data, len(ids), cols, x.ctypes.data)
        return x * np.float32(math.sqrt(cols))

    def times_matrix(self, x, *weights):
        """x @ W.T con cada matriz empaquetada, en un solo reparto entre hilos."""
        x = np.ascontiguousarray(x, np.float32)
        out = [np.empty((len(x), w.shape[0]), np.float32) for w in weights]
        n = len(weights)
        rows = (ctypes.c_ssize_t * n)(*(w.shape[0] for w in weights))
        places, data = ((ctypes.c_void_p * n)(*a) for a in ([y.ctypes.data for y in out], [w.address for w in weights]))
        self.lib.kibo_products(self.engine[1], x.ctypes.data, len(x), x.shape[1], n, data, rows, places, weights[0].code)
        return out

    def rotary(self, wide, n, start):
        held = self.turns.get(wide)
        if held is None or held[0] != (start, n):
            angle = np.arange(start, start + n, dtype=np.float32)[:, None] * self.angle[wide]
            held = self.turns[wide] = (start, n), np.cos(angle)[:, None], np.sin(angle)[:, None]
        return held[1:]

    @staticmethod
    def spin(x, cos, sin):
        a, b = np.split(x, 2, -1)
        return np.concatenate((a * cos - b * sin, b * cos + a * sin), -1)

    # ----- Imágenes -----

    def attention(self, l, x):
        """En las capas de ventana corta, las casillas de una imagen se ven todas entre sí. En las demás, solo hacia atrás."""
        if not self.images or self.family.wide[l] or self.cfg.get("use_bidirectional_attention") != "vision":
            return super().attention(l, x)
        out, last = [], 0
        for a, b in (*self.images, (len(x), len(x))):
            step = 2048
            out += [self.attention_piece(l, x[i : min(a, i + step)], self.pos + i) for i in range(last, a, step)]
            if b > a:
                self.mutual = True
                try:
                    out.append(self.attention_piece(l, x[a:b], self.pos + a))
                finally:
                    self.mutual = False
            last = b
        return np.concatenate(out)

    def compare_tokens(self, l, q, memory, at, scale):
        if not self.mutual:
            return super().compare_tokens(l, q, memory, at, scale)
        # Cada casilla mira hasta la última de su imagen, y hacia atrás hasta donde le toca por su sitio.
        n, heads, d = q.shape
        out, end = self.pool.take((n, heads, d)), at + n - 1
        sinks, window, groups = self.layers[l]["sinks"], self.window[l] or 0, len(memory.keys)
        keys, values, room = memory.keys.ctypes.data, memory.values.ctypes.data, memory.keys.shape[1]
        size = 4 * heads * d
        for i in range(n):
            order = Attend(q.ctypes.data + i * size, keys, values, sinks.ctypes.data, out.ctypes.data + i * size, 1, heads, groups, d, room, end, window and window + n - 1 - i, scale)
            self.lib.kibo_attend(self.engine[1], ctypes.byref(order))
        return out

    def attention_piece(self, l, x, start):
        w, n, wide = self.layers[l], len(x), self.family.wide[l]
        k, d = self.family.shape(l)
        names = [name for name in ("attn_q", "attn_k", "attn_v") if name in w]
        t = time.perf_counter()
        rows = np.cumsum([w[name].shape[0] for name in names]).tolist()
        raw = self.on_card("product", x, self.steps[l].g_ask, x, rows[-1]) if self.card else None
        parts = self.times_matrix(x, *(w[name] for name in names)) if raw is None else np.split(raw, rows[:-1], 1)
        self.detail["proyectar"] += time.perf_counter() - t
        query, key, *value = (y.reshape(n, -1, d) for y in parts)
        value = value[0] if value else key
        turn = self.rotary(wide, n, start)
        spin = lambda y: self.turned(y, *turn)
        query = np.ascontiguousarray(spin(self.rms(query, w["attn_q_norm"])), np.float32)
        key = spin(self.rms(key, w["attn_k_norm"]))
        memory = self.memory[l]
        at = memory.room(start, n)
        memory.keys[:, at : at + n] = key.transpose(1, 0, 2)
        memory.values[:, at : at + n] = self.rms(value, np.float32(1)).transpose(1, 0, 2)
        t = time.perf_counter()
        out = self.compare_tokens(l, query, memory, at, 1.0).reshape(n, -1)
        self.detail["comparar"] += time.perf_counter() - t
        self.note(l, memory, start, n)
        memory.trim(start + n)
        y = self.on_card("product", out, self.steps[l].g_o, out, self.h) if self.card else None
        return self.times_matrix(out, w["attn_output"])[0] if y is None else y

    def dense(self, l, x):
        w = self.layers[l]
        if self.card:
            y = self.on_card("gated", x, True, self.steps[l].g_gate, self.steps[l].g_down, x, self.family.dense)
            if y is not None:
                return y
        gate, up = self.times_matrix(x, w["ffn_gate"], w["ffn_up"])
        mid = np.empty_like(gate)
        self.lib.kibo_gelu(gate.ctypes.data, up.ctypes.data, gate.size, mid.ctypes.data)
        return self.times_matrix(mid, w["ffn_down"])[0]

    def route(self, l, x):
        return self.steady(self.rms(x, np.float32(1)), self.layers[l]["router"])

    def leanings(self, l, x):
        return self.route(l, x)

    def hurry(self, l, ids):
        """Pide ya los expertos que faltan: el disco trabaja mientras se calcula la parte densa."""
        cache, keys = self.cache, {(l, int(e)) for e in ids}
        cache.busy |= keys  # al hacer sitio para uno no se puede quitar otro que también hace falta ahora
        try:
            for key in sorted(keys):
                if key not in cache.items and key not in self.gpu_items:
                    slot = cache.place(key)
                    if slot is None:
                        return
                    cache.misses += 1
                    cache.hits -= 1  # al calcularlo constará como presente
                    self.fetch(*key, slot, 0)
        finally:
            cache.busy -= keys

    def prepare(self, l):
        """Direcciones que el núcleo necesita para hacer la capa ``l`` con un solo token."""
        if not hasattr(self, "state"):
            self.state, self.feed = np.empty(self.h, np.float32), np.empty((1, self.h), np.float32)
            self.ahead_of, self.ahead_logits = None, np.empty(self.family.experts, np.float32)
            self.picked, self.shares = np.empty((1, self.top), np.int64), np.empty((1, self.top), np.float32)
        w, f = self.layers[l], self.family
        groups, d = f.shape(l)
        plain = dict(attn_norm="attn_norm", q_norm="attn_q_norm", k_norm="attn_k_norm", post_attention="post_attention_norm")
        plain.update(ffn_norm="ffn_norm", post1="post_ffw_norm_1", pre2="pre_ffw_norm_2", post2="post_ffw_norm_2", post="post_ffw_norm")
        plain.update(router="router", each="each", sinks="sinks")
        step = Layer(**{k: w[name].address for name, k in PLACES.items() if name in w})
        for k, name in plain.items():
            w[name] = np.ascontiguousarray(w[name], np.float32)
            setattr(step, k, w[name].ctypes.data)
        for k, a in dict(x=self.state, mix=self.feed, guess=self.ahead_logits, ids=self.picked, weight=self.shares).items():
            setattr(step, k, a.ctypes.data)
        step.h, step.heads, step.groups, step.d, step.window = self.h, self.q, groups, d, self.window[l] or 0
        step.dense, step.inner, step.experts, step.top = f.dense, self.i, f.experts, self.top
        step.eps, step.scale = self.eps, float(w["layer_output_scale"].ravel()[0])
        return step

    def preview(self, l):
        if self.ahead_of == l:
            return self.ahead_logits
        return self.route(l, self.hidden)[-1]

    def step(self, l):
        """Una capa para un token. El núcleo hace el cálculo y aquí se decide qué se lee del disco."""
        step, memory, wide = self.steps[l], self.memory[l], self.family.wide[l]
        lib, engine = self.engine
        a = time.perf_counter()
        step.at, step.pos = memory.room(self.pos, 1), self.pos
        step.board = ctypes.addressof(self.card.board) if self.card else None
        step.room, step.keys, step.values = memory.keys.shape[1], memory.keys.ctypes.data, memory.values.ctypes.data
        cos, sin = self.rotary(wide, 1, self.pos)
        step.cos, step.sin = cos.ctypes.data, sin.ctypes.data
        soon = self.look is not None and l + 1 < self.n
        step.next = self.layers[l + 1]["router"].ctypes.data if soon else None
        lib.kibo_layer_begin(engine, ctypes.byref(step))
        self.ahead_of = l + 1 if soon else None
        memory.trim(self.pos + 1)
        b = time.perf_counter()

        if loop := self.native_loop() if l == 0 or (self.loop and self.loop.held) else None:
            return self.quick_experts(l, step, loop, soon, a, b)
        cache, chosen, ids = self.cache, self.picked[0].tolist(), self.picked
        places = {}
        if self.card and not self.card.board.broken:
            places = {e: self.card.items[l, e] for e in chosen if (l, e) in self.card.items}
            if places:
                lib.kibo_board_experts(engine, ctypes.byref(step), len(places), (ctypes.c_uint64 * len(places))(*places.values()))
                self.card.hits += len(places)
        wanted = [e for e in chosen if e not in places]
        self.hurry(l, wanted)
        slots = [cache.items.get((l, e)) for e in wanted]
        if any(s is None or not (s.loading or s.state == Slot.DONE) for s in slots):
            # Falta sitio para algún experto: se calculan por tandas, todos en la CPU.
            self.hidden = self.state[None].copy()
            mixed = np.ascontiguousarray(self.mix(l, self.feed, ids.copy(), self.shares.copy()), np.float32)
            good = lib.kibo_layer_end(engine, ctypes.byref(step), 0, None, None, None, mixed.ctypes.data, None, 0)
        else:
            if self.look is not None:
                self.look.learn(l, ids[0])
            self.score[l] *= FADE if self.habit else 0.87
            self.score[l][ids[0]] += 1
            self.use[l][ids[0]] += 1
            self.discard(l, chosen)
            keys = [(l, e) for e in wanted]
            for slot in slots:
                if slot.ticket is not None:
                    lib.kibo_raise(engine, slot.ticket)
            cache.busy.update(keys)
            cache.hits += len(wanted)
            if self.look is not None:
                if self.look.reach > 1:
                    self.hidden = self.state[None].copy()
                self.look_ahead(l)
            Many = ctypes.c_void_p * len(slots)
            here, there = iter(range(len(wanted))), iter(range(len(places)))
            order = (ctypes.c_int * len(chosen))(*(~next(there) if e in places else next(here) for e in chosen))
            up, down = (Many(*(s.address[i] for s in slots)) for i in (0, 1))
            good = lib.kibo_layer_end(engine, ctypes.byref(step), len(slots), Many(*(s.ticket for s in slots)), up, down, None, order, len(places))
            for slot in slots:
                slot.finish()
            cache.busy.difference_update(keys)
            if good < 0:  # la tarjeta falló con expertos suyos: esta capa se termina en la CPU
                self.lose_card(f"error {self.card.board.broken} de la GPU")
                step.board = None
                self.hidden = self.state[None].copy()
                mixed = np.ascontiguousarray(self.mix(l, self.feed, ids.copy(), self.shares.copy()), np.float32)
                good = lib.kibo_layer_end(engine, ctypes.byref(step), 0, None, None, None, mixed.ctypes.data, None, 0)
        if not good:
            self.wipe()
            raise IOError("No se pudo leer un experto del disco")
        self.times["attention"] += b - a
        self.times["experts"] += time.perf_counter() - b

    def quick_experts(self, l, step, loop, soon, a, b):
        """El reparto y los expertos en el bucle nativo. Lo que él no puede hacer sigue en Python."""
        place, board = ctypes.byref(step), step.board if self.card and not self.card.board.broken else None
        good = loop.lib.bucle_acabar(loop.handle, place) if loop.lib.bucle_pedir(loop.handle, l, place, board, 2, soon) else -1
        if good < 0:  # falta sitio para algún experto, o falló la tarjeta: la capa se termina en la CPU
            good = self.in_turns(l, step)
        if not good:
            self.wipe()
            raise IOError("No se pudo leer un experto del disco")
        self.times["attention"] += b - a
        self.times["experts"] += time.perf_counter() - b

    def in_turns(self, l, step):
        """Los expertos de la capa por tandas y en la CPU."""
        if self.card and self.card.board.broken:
            self.lose_card(f"error {self.card.board.broken} de la GPU")
            step.board = None
        self.hidden = self.state[None].copy()
        mixed = np.ascontiguousarray(self.mix(l, self.feed, self.picked.copy(), self.shares.copy()), np.float32)
        return self.lib.kibo_layer_end(self.engine[1], ctypes.byref(step), 0, None, None, None, mixed.ctypes.data, None, 0)

    def all_layers(self):
        first = 0
        if self.native and self.whole and self.look is not None:
            starts = self.plain_starts(2)
            for l, (step, memory) in enumerate(zip(self.steps, self.memory, strict=True)):
                step.at, step.pos = memory.room(self.pos, 1), self.pos
                step.board = ctypes.addressof(self.card.board) if self.card else None
                step.room, step.keys, step.values = memory.keys.shape[1], memory.keys.ctypes.data, memory.values.ctypes.data
                cos, sin = self.rotary(self.family.wide[l], 1, self.pos)
                step.cos, step.sin = cos.ctypes.data, sin.ctypes.data
            first, stage = self.whole_word(*starts)
            if stage == 4 or (stage in (2, 3) and not self.in_turns(first, self.steps[first])):
                self.wipe()
                raise IOError("No se pudo leer un experto del disco")
            if stage:
                first += 1
            for memory in self.memory[:first]:
                memory.trim(self.pos + 1)
            self.check_card()
            self.relieve()
        for l in range(first, self.n):
            if self.card:
                self.card.touch()
            self.step(l)
            self.relieve()
            self.check_card()

    def check_card(self):
        if self.card and self.card.board.broken:
            self.lose_card(f"error {self.card.board.broken} de la GPU")

    def run(self, tokens):
        n = len(tokens)
        self.gpu_left = 8 if n == 1 else 10**9
        if not n or self.pos + n > self.context:
            raise ValueError("La entrada supera el contexto")
        x = self.embedding(tokens)
        if n == 1 and self.gpu is None and not self.trace:
            self.state[:] = x[0]
            if self.card:
                try:
                    if self.pos >= self.card.limit:
                        raise GpuError("La conversación ya no cabe en la tarjeta")
                    self.card.catch_up(self.pos)
                except GpuError as exc:
                    self.lose_card(str(exc))
            self.all_layers()
            self.pos += 1
            if self.card:
                self.card.done = self.pos
                try:
                    if self.loop and self.loop.held:
                        self.loop.refresh(self.card, 0.985)
                    else:
                        self.use *= 0.985
                        self.card.refresh(self.use, self.cache)
                except GpuError as exc:
                    self.lose_card(str(exc))
            return self.rms(self.state[None], self.norm)
        x = self.through(x)
        self.pos += n
        return self.rms(x[-1:], self.norm)

    OWNED = "pos", "memory", "images"

    def lane(self, before=None):
        own = super().lane(before)
        own.images = ()
        return own

    def together(self, parts):
        few = self.few_dense
        if getattr(self, "given", False):  # la parte fija no está en la RAM: también las palabras sueltas van a la tarjeta
            self.few_dense = 1
        try:
            return super().together(parts)
        finally:
            if self.few_dense == 1:
                self.few_dense = few

    def turn_to(self, own):
        if self.card:
            self.card.done = 0  # lo que hay en la tarjeta es de otra conversación: se copia entero

    def words_after(self, states):
        return [int(self.scores(x[None]).argmax()) for x in states]

    def through(self, x):
        n, self.ahead_of = len(x), None
        for l, w in enumerate(self.layers):
            if self.card:
                self.card.touch()
            a = time.perf_counter()
            self.foresee(l, x)
            x += self.rms(self.heed(l, self.rms(x, w["attn_norm"])), w["post_attention_norm"])
            self.hidden = x[-1:]
            ids, top = self.family.choose(self.route(l, x))
            if n == 1:
                self.hurry(l, ids[0])
            dense = self.rms(self.dense(l, self.rms(x, w["ffn_norm"])), w["post_ffw_norm_1"])
            b = time.perf_counter()
            mixed = self.mix(l, self.rms(x, w["pre_ffw_norm_2"]), ids, top * w["each"][ids])
            dense += self.rms(mixed, w["post_ffw_norm_2"])
            x += self.rms(dense, w["post_ffw_norm"])
            x *= w["layer_output_scale"]
            self.times["attention"] += b - a
            self.times["experts"] += time.perf_counter() - b
            self.relieve()
            if self.progress and n > 1:
                self.progress(l + 1, self.n)
        return x

    def scores(self, x):
        t = time.perf_counter()
        y = None
        if self.card:
            y, x = np.empty(self.table.shape[0], np.float32), np.ascontiguousarray(x, np.float32)
            if not self.lib.kibo_board_scores(ctypes.byref(self.card.board), x.ctypes.data, y.ctypes.data, self.h):
                self.lose_card(f"error {self.card.board.broken} de la GPU")
                y = None
        if y is None:
            y = self.times_matrix(x, self.table)[0][0]
        self.times["head"] += time.perf_counter() - t
        return y

    def forward(self, tokens):
        y = self.scores(self.run(tokens))
        return np.tanh(y / self.cap) * np.float32(self.cap) if self.cap else y

    def best(self, tokens):
        return int(self.scores(self.run(tokens)).argmax())
