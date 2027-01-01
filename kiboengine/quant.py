"""Modelos de expertos en GGUF con pesos de 4, 5 o 6 bits, los formatos «K» de llama.cpp.

Los pesos se multiplican tal como vienen en el archivo. Al escribir, la entrada pasa a enteros de 16 bits, con un
error menor que el de guardarla en BF16. Solo los expertos elegidos se leen del disco.
"""

import ctypes
import hashlib
import os
import time

import numpy as np

from .core.native import Job, Layer
from .core.store import Packed, Slot
from .swarm import FADE, Swarm
from .swarm_gpu import GpuError

NAMES = dict(q="attn_q", k="attn_k", v="attn_v", o="attn_output")


class Quant(Swarm):
    slow = 0.985  # lo que recuerda ``use`` de cada palabra a la siguiente

    def __init__(self, root, *, gpu_mib=0, hold=None, library=None, video_mib=512, awake=False, **options):
        self.gpu_mib, self.card, self.reading, self.fresh = gpu_mib, None, False, False
        self.integers = False  # leer con la entrada de los expertos en enteros de 16 bits, aquí y en la tarjeta
        super().__init__(root, gpu_mib=0, video_mib=video_mib, **options)
        self.state, self.feed = np.empty(self.h, np.float32), np.empty((1, self.h), np.float32)
        self.ahead_of, self.ahead_logits = None, np.empty(self.experts, np.float32)
        self.picked, self.shares = np.empty((1, self.top), np.int64), np.empty((1, self.top), np.float32)
        self.steps = [self.prepare(l) for l in range(self.n)]
        if gpu_mib != 0 and not self.trace:
            QuantCard = self.card_class()

            try:
                self.card = QuantCard(self, library=library, reserve_mib=video_mib, awake=awake)
                self.read_integers()
                if self.weigh and self.card.crew:
                    self.few, self.few_dense = self.weigh_card(self.card.crew, self.card.crew.parts)
            except (GpuError, OSError, AttributeError) as exc:
                self.gpu_error = str(exc)

    def read_integers(self):
        """Lee en enteros si la tarjeta lo hace con sus núcleos tensoriales. Ya no cambia: los bits de una conversación son siempre los mismos."""
        self.integers = self.card.crew is not None and self.card.crew.tensor_on
        if self.integers and self.memo:  # lo leído en FP32 no se mezcla con esto
            self.memo.root = hashlib.sha256(self.memo.root + b"enteros").digest()

    def in_integers(self, x, gate, up, down):
        """Un experto suelto repartido entre los hilos, con los mismos bits que la tarjeta. No debe haber otros en marcha."""
        x, out, done = np.ascontiguousarray(x, np.float32), np.empty((len(x), self.h), np.float32), np.empty(1, np.int64)
        kind = 7 | gate.code << 8 | up.code << 16 | down.code << 24
        job = Job(None, gate.address, up.address, down.address, None, None, None, x.ctypes.data, out.ctypes.data, len(x), gate.shape[0], self.h, 0, kind)
        self.lib.kibo_start(self.engine[1], ctypes.byref(job))
        while not self.lib.kibo_collect(self.engine[1], done.ctypes.data, 1):
            pass
        return out

    @staticmethod
    def card_class():
        from .quant_gpu import QuantCard

        return QuantCard

    def close(self):
        if getattr(self, "card", None):
            self.card.close()
            self.card = None
        super().close()

    def lose_card(self, reason):
        self.cache  # noqa: B018 - el bucle nativo suelta las ranuras: sus sitios en la tarjeta ya no valen
        self.gpu_error = reason
        self.card.close()
        self.card = None

    def lose_gpu(self, error):
        if self.card:
            self.lose_card(str(error))
        else:
            super().lose_gpu(error)

    def reader(self):
        """La tarjeta para leer textos."""
        return self.card.crew if self.card else None

    def counts(self):
        """Si lo que guarda la tarjeta cuenta: al escribir siempre, y al leer solo si también lee."""
        return self.card is not None and (not self.reading or self.card.crew is not None)

    def away(self):
        return self.card.items if self.counts() else ()

    def present(self, l):
        here = self.cache.items.here[l]
        return here | self.card.here[l] if self.counts() else here

    def read_text(self, l, x, ids, wanted, rows, results):
        if not (self.card and self.card.crew):
            return super().read_text(l, x, ids, wanted, rows, results)
        self.card.crew.form = self.layers[l]["format"]
        busy, items = np.bincount(ids.reshape(-1), minlength=self.experts), self.card.items
        away, guess = self.share_out(l, wanted, busy, items)
        near = set(away)
        here = [e for e in wanted if e not in near]
        away = self.soonest(l, away, items)
        # La CPU hace los suyos a la vez que la tarjeta, si queda sitio de sobra en la caché para los dos.
        left = []
        if away and here and self.cache.limit - len(self.cache.busy) - len(here) > 64:
            spent, took = self.stats()[2], []

            def card():
                t = time.perf_counter()
                left.extend(self.read_there(l, x, ids, away, rows, results, items))
                took.append(time.perf_counter() - t)

            self.gather(l, x, ids, here, rows, results, card)
            if guess is not None and not left:
                self.learn_pace(guess, took[0], (self.stats()[2] - spent) / 1e9 / self.threads, int(busy[here].sum()))
        else:
            self.gather(l, x, ids, here, rows, results)
            left = self.read_there(l, x, ids, away, rows, results, items)
        if left:  # la tarjeta falló
            self.gather(l, x, ids, left, rows, results)

    balance = os.environ.get("KIBO_REPARTO") != "0"  # repartir la lectura para que los dos acaben a la vez. 0: para comparar
    pace = None  # segundos por token aquí, y cuánto tarda la tarjeta frente a lo medido al abrir

    def share_out(self, l, wanted, busy, items):
        """Qué expertos lee la tarjeta, y los segundos que se le calculan (None si no se reparte).

        Los dos trabajan a la vez, así que la capa dura lo que el más lento. Llevar un experto a la tarjeta cuesta lo mismo
        con muchos tokens que con pocos: el procesador se queda con los de menos tokens, tantos como haga falta para que
        acaben juntos. Quién hace cada uno no cambia el resultado.
        """
        weighed = getattr(self, "weighed", None)
        if not self.balance or not weighed or self.few >= 10**9:
            return [e for e in wanted if (l, e) in items or busy[e] >= self.few], None
        each, trip = weighed["tarjeta_ms"] / 1e3, weighed["viaje_ms"] / 1e3
        if self.pace is None:
            self.pace = [weighed["cpu_ms"] / 1e3, 1.0]
        living = [e for e in wanted if (l, e) in items]
        rest = sorted((e for e in wanted if (l, e) not in items), key=lambda e: busy[e])
        n = busy[rest].astype(np.float64)
        here = self.pace[0] * np.concatenate(([0.0], np.cumsum(n)))  # segundos del procesador si se queda con los k primeros
        there = trip + each * n
        there = self.pace[1] * (each * busy[living].sum() + there.sum() - np.concatenate(([0.0], np.cumsum(there))))
        room = max(0, min(len(rest), self.cache.limit - len(self.cache.busy) - 65))
        k = int(np.argmin(np.maximum(here, there)[: room + 1]))
        return living + rest[k:], float(there[k])

    def learn_pace(self, guess, card, cpu, tokens):
        """Ajusta las cuentas de ``share_out`` a lo que de verdad tardó cada uno en esta capa.

        Quien no hizo nada vuelve poco a poco a lo medido al abrir: si no, una mala racha lo dejaría fuera para siempre.
        """
        first = self.weighed["cpu_ms"] / 1e3
        self.pace[0] += 0.3 * (cpu / tokens - self.pace[0]) if tokens else 0.05 * (first - self.pace[0])
        self.pace[1] = min(8.0, max(0.1, self.pace[1] * (card / guess) ** 0.3 if guess else self.pace[1] + 0.05 * (1 - self.pace[1])))

    def read_there(self, l, x, ids, away, rows, results, items):
        """Los expertos que hace la tarjeta. Devuelve los que no pudo."""
        if not away:
            return []
        try:  # el texto entero cruza una vez; después basta decir qué filas quiere cada experto
            self.there = self.card.crew.submit(self.card.crew.lay, x).result()
        except GpuError as exc:
            self.lose_card(str(exc))
            return away
        return self.bulk(l, x, ids, away, rows, results, items)

    def portion(self, x, rows):
        return rows if self.there else x[rows]

    def load_layer(self, l):
        p, info, g = f"blk.{l}.", self.files.info, self.family
        out = {}
        shapes = dict(q=(self.q * self.d, self.h), k=(self.k * self.d, self.h), v=(self.k * self.d, self.h), o=(self.h, self.q * self.d))
        for name, long in NAMES.items():
            key = f"{p}{long}.weight"
            if key not in info or info[key][2] != shapes[name]:
                raise ValueError(f"Falta {key} o tiene otra forma")
            out[name] = self.packed(key), self.floats(f"{p}{long}.bias") if f"{p}{long}.bias" in info else None
        out.update(
            sinks=np.full(self.q, -1e30, np.float32), norm1=self.floats(p + "attn_norm.weight"), norm2=self.floats(p + "ffn_norm.weight"),
            router=self.floats(p + "ffn_gate_inp.weight"), router_bias=np.zeros(self.experts, np.float32), experts=g.expert_table(info, l), extras=[],
        )  # fmt: skip
        for name in ("q_norm", "k_norm"):
            if (key := f"{p}attn_{name}.weight") in info:
                out[name] = self.floats(key)
        codes = [Packed.CODES[info[f"{p}{n}.weight"][3]] for n in g.packs]
        out["format"] = sum(c << 8 * (i + 1) for i, c in enumerate(codes))  # para el núcleo: compuerta, valor y salida
        for path in {path for row in out["experts"] for path, _, _ in row}:
            self.number(path)
        return out

    def load_tail(self):
        info = self.files.info
        self.norm, self.output = self.floats("output_norm.weight"), None
        self.head_key = "output.weight" if "output.weight" in info else "token_embd.weight"
        self.head = self.packed(self.head_key)
        table = info["token_embd.weight"]
        if table[3] not in ("Q4_K", "Q5_K", "Q6_K") or table[2] != (self.head.shape[0], self.h):
            raise ValueError("Tabla de palabras con una forma o un formato no admitidos")

    def embedding(self, tokens):
        """Solo las filas pedidas: la tabla completa no ocupa RAM."""
        path, at, (rows, cols), kind = self.files.info["token_embd.weight"]
        ids, place = np.unique(np.asarray(tokens), return_inverse=True)
        if ids[0] < 0 or ids[-1] >= rows:
            raise ValueError("Token fuera del vocabulario")
        size = self.files.size("token_embd.weight") // rows
        raw = np.concatenate([p.copy() for p in self.pull([(path, at + int(t) * size, size) for t in ids])])
        out = np.empty((len(ids), cols), np.float32)
        self.lib.kibo_lines(raw.ctypes.data, len(ids), cols, Packed.CODES[kind], out.ctypes.data)
        return out[place.reshape(-1)]

    def linear(self, x, weight, bias=None):
        return self.linears(x, (weight, bias))[0]

    def linears(self, x, *pairs):
        """Productos con la misma entrada. Las matrices del mismo formato van en un solo reparto entre hilos."""
        x = np.ascontiguousarray(x, np.float32)
        if len(x) >= max(self.few_dense, 2) and (crew := self.reader() if self.card else None):
            try:
                out = [crew.submit(self.timed_gpu, crew.product, w, x).result() for w, _ in pairs]
                return [y if b is None else np.add(y, b, y) for y, (_, b) in zip(out, pairs, strict=True)]
            except GpuError as exc:
                self.lose_card(str(exc))
        out = [np.empty((len(x), w.shape[0]), np.float32) for w, _ in pairs]
        for code in dict.fromkeys(w.code for w, _ in pairs):
            some = [(w, y) for (w, _), y in zip(pairs, out, strict=True) if w.code == code]
            n = len(some)
            rows = (ctypes.c_ssize_t * n)(*(w.shape[0] for w, _ in some))
            data, places = (ctypes.c_void_p * n)(*(w.address for w, _ in some)), (ctypes.c_void_p * n)(*(y.ctypes.data for _, y in some))
            self.lib.kibo_products(self.engine[1], x.ctypes.data, len(x), x.shape[1], n, data, rows, places, code)
        return [y if b is None else np.add(y, b, y) for y, (_, b) in zip(out, pairs, strict=True)]

    def job_format(self, l, single):
        return (6 if single else 7 if self.integers else 5) | self.layers[l]["format"]

    # ----- Un solo token: la capa entera va en el núcleo y aquí se decide qué se lee del disco -----

    def prepare(self, l):
        """Direcciones que el núcleo necesita para hacer la capa ``l`` con un solo token."""
        w, after = self.layers[l], self.layers[l + 1] if l + 1 < self.n else None
        step = Layer(**{k: w[k][0].address for k in "qkvo"})
        for name in ("norm1", "norm2", "router", "q_norm", "k_norm", "sinks"):
            if name in w:
                w[name] = np.ascontiguousarray(w[name], np.float32)
        plain = dict(attn_norm=w["norm1"], ffn_norm=w["norm2"], router=w["router"], sinks=w["sinks"], q_norm=w["q_norm"], k_norm=w["k_norm"])
        plain.update(x=self.state, mix=self.feed, guess=self.ahead_logits, ids=self.picked, weight=self.shares)
        for k, a in plain.items():
            setattr(step, k, a.ctypes.data)
        step.h, step.heads, step.groups, step.d, step.window = self.h, self.q, self.k, self.d, 0
        step.inner, step.experts, step.top, step.eps = self.i, self.experts, self.top, self.eps
        step.form, step.ask_form = w["format"] >> 8, sum(w[k][0].code << 8 * i for i, k in enumerate("qkvo"))
        if after:
            after["norm2"], after["router"] = (np.ascontiguousarray(after[k], np.float32) for k in ("norm2", "router"))
            step.next_norm = after["norm2"].ctypes.data
        return step

    def preview(self, l):
        return self.ahead_logits if self.ahead_of == l else super().preview(l)

    def hurry(self, l, wanted):
        """Pide ya los expertos que faltan, sin quitar otro que también hace falta ahora."""
        cache, keys = self.cache, {(l, e) for e in wanted}
        cache.busy |= keys
        try:
            for key in sorted(keys):
                if key not in cache.items:
                    slot = cache.place(key)
                    if slot is None:
                        return
                    cache.misses += 1
                    cache.hits -= 1  # al calcularlo constará como presente
                    self.fetch(*key, slot, 0)
        finally:
            cache.busy -= keys

    def in_turns(self, l, step):
        """Los expertos de la capa por tandas y en la CPU. Lo encargado a la tarjeta se recoge y se tira."""
        if step.board:
            board, step.board = self.card.board, None
            junk = np.empty(1, np.float32)
            if self.lib.kibo_board_drop(ctypes.byref(board), junk.ctypes.data):
                self.lose_card(f"error {board.broken} de la GPU")
        self.hidden = self.state[None].copy()
        mixed = np.ascontiguousarray(self.mix(l, self.feed, self.picked.copy(), self.shares.copy()), np.float32)
        return self.lib.kibo_layer_end(self.engine[1], ctypes.byref(step), 0, None, None, None, mixed.ctypes.data, None, 0)

    def begin(self, l, step, soon):
        """La atención y la elección de expertos. ``soon``: también lo que elegiría la capa siguiente."""
        memory = self.memory[l]
        step.at, step.pos = memory.room(self.pos, 1), self.pos
        step.room, step.keys, step.values = memory.keys.shape[1], memory.keys.ctypes.data, memory.values.ctypes.data
        step.cos, step.sin = self.angles
        step.next = self.layers[l + 1]["router"].ctypes.data if soon else None
        self.lib.kibo_layer_begin(self.engine[1], ctypes.byref(step))

    def meanwhile(self, l):
        """Lo que la capa suma además de sus expertos, calculado mientras llegan del disco. None: nada."""
        return None

    def quick_step(self, l, loop):
        """``step`` con el reparto en el bucle nativo. Lo que él no puede hacer sigue en Python."""
        step, soon, a = self.steps[l], l + 1 < self.n, time.perf_counter()
        self.begin(l, step, soon)
        b = time.perf_counter()
        ready = self.card and not self.card.board.broken
        place = ctypes.byref(step)
        if loop.lib.bucle_pedir(loop.handle, l, place, ctypes.addressof(self.card.board) if ready else None, bool(step.g_fixed), soon):
            more = self.meanwhile(l)
            good = loop.lib.bucle_acabar(loop.handle, place)
            if good < 0:
                self.lose_card(f"error {self.card.board.broken} de la GPU")
                step.board = None
                good = self.in_turns(l, step)
        else:
            more = self.meanwhile(l)
            good = self.in_turns(l, step)
        self.ending(l, good, more, a, b)

    def ending(self, l, good, more, a, b):
        if good != 1:
            self.wipe()
            raise IOError("No se pudo leer un experto del disco")
        if more is not None:
            self.finish(l, more)
        self.times["attention"] += b - a
        self.times["experts"] += time.perf_counter() - b

    def step(self, l):
        if loop := self.native_loop() if l == 0 or (self.loop and self.loop.held) else None:
            return self.quick_step(l, loop)
        step, (lib, engine), cache = self.steps[l], self.engine, self.cache
        a = time.perf_counter()
        soon = self.look is not None and l + 1 < self.n
        self.begin(l, step, soon)
        self.ahead_of = l + 1 if soon else None
        b = time.perf_counter()
        ids, places = self.picked, {}
        chosen = ids[0].tolist()
        if self.card and not self.card.board.broken:
            places = {e: self.card.items[l, e] for e in chosen if (l, e) in self.card.items}
        busy = places or (step.g_fixed and self.card and not self.card.board.broken)
        step.board = ctypes.addressof(self.card.board) if busy else None
        if busy:
            lib.kibo_board_experts(engine, ctypes.byref(step), len(places), (ctypes.c_uint64 * len(places))(*places.values()))
            self.card.hits += len(places)
        wanted = [e for e in chosen if e not in places]
        self.hurry(l, wanted)
        more = self.meanwhile(l)
        slots = [cache.items.get((l, e)) for e in wanted]
        if any(s is None or not (s.loading or s.state == Slot.DONE) for s in slots):
            good = self.in_turns(l, step)  # falta sitio para algún experto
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
            gate, up, down = (Many(*(s.address[i] for s in slots)) for i in range(3))
            step.third = ctypes.addressof(up)
            here, there = iter(range(len(wanted))), iter(range(len(places)))
            order = (ctypes.c_int * len(chosen))(*(~next(there) if e in places else next(here) for e in chosen))
            good = lib.kibo_layer_end(engine, ctypes.byref(step), len(slots), Many(*(s.ticket for s in slots)), gate, down, None, order, len(places))
            for slot in slots:
                slot.finish()
            cache.busy.difference_update(keys)
            if good < 0:  # la tarjeta falló con expertos suyos: esta capa se termina en la CPU
                self.lose_card(f"error {self.card.board.broken} de la GPU")
                step.board = None
                good = self.in_turns(l, step)
        self.ending(l, good, more, a, b)

    def all_layers(self):
        if not self.native or not self.whole:
            return self.each_layer()
        ready = self.plain_starts(0)
        for step, memory in zip(self.steps, self.memory, strict=True):
            step.at, step.pos = memory.room(self.pos, 1), self.pos
            step.room, step.keys, step.values = memory.keys.shape[1], memory.keys.ctypes.data, memory.values.ctypes.data
            step.cos, step.sin = self.angles
        self.after_word(*self.whole_word(*ready))

    def each_layer(self, first=0):
        for l in range(first, self.n):
            if self.card:
                self.card.touch()
            self.step(l)
            self.relieve()

    def after_word(self, l, stage):
        """Termina aquí la capa en la que se paró el bucle nativo, y las que falten."""
        if stage == 0 and l == self.n:
            return self.relieve()
        if stage:
            t = time.perf_counter()
            if stage == 3:
                self.lose_card(f"error {self.card.board.broken} de la GPU")
                self.steps[l].board = None
            self.ending(l, 0 if stage == 4 else self.in_turns(l, self.steps[l]), None, t, t)
            l += 1
        self.each_layer(l)

    def before_together(self, n):
        super().before_together(n)
        if n > len(self.lanes):
            self.fresh = True
        else:
            self.fill_card()

    def together(self, parts):
        self.ahead_of, self.reading = None, True
        try:
            out = super().together(parts)
        finally:
            self.reading = False
        if all(len(tokens) == 1 for _, tokens in parts):
            self.refresh_card()
        return out

    def fill_card(self):
        """Tras leer, los expertos más usados pasan de la RAM a la tarjeta."""
        if self.fresh and self.card and self.card.free:
            try:
                self.card.ready()
                self.card.fill(self.use, self.cache)
            except GpuError as exc:
                self.lose_card(str(exc))
        self.fresh = False

    def refresh_card(self):
        if self.card:
            try:
                self.card.ready()
                if self.loop and self.loop.held:
                    self.loop.refresh(self.card, self.slow)
                else:
                    self.use *= self.slow
                    self.card.refresh(self.use, self.cache)
            except GpuError as exc:
                self.lose_card(str(exc))

    def run(self, tokens):
        self.ahead_of = None
        if len(tokens) != 1 or self.trace:
            self.reading = self.fresh = True
            try:
                return super().run(tokens)
            finally:
                self.reading = False
        if self.pos >= self.context:
            raise ValueError("La entrada supera el contexto")
        self.fill_card()
        self.state[:] = self.embedding(tokens)[0]
        angle = np.float32(self.pos) * self.inv
        turn = (np.cos(angle) * self.rope_scale).astype(np.float32), (np.sin(angle) * self.rope_scale).astype(np.float32)
        self.angles = turn[0].ctypes.data, turn[1].ctypes.data
        self.all_layers()
        self.pos += 1
        self.refresh_card()
        return self.rms(self.state[None], self.norm)
