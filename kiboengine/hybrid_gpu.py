"""La atención de Qwen3.5 y 3.6 en una GPU NVIDIA, con los mismos bits que la CPU.

En la tarjeta viven las matrices de todas las atenciones y el resumen que llevan las capas lineales. Una capa lineal es un
solo viaje: sale el estado de la palabra y vuelve la atención hecha. En las demás, comparar con lo leído sigue en la CPU.
"""

import ctypes

import numpy as np

from .quant_gpu import QuantCard, QuantCrew
from .swarm_gpu import MIB, GpuError

BATCH = QuantCrew.BATCH


class Errand(ctypes.Structure):
    _fields_ = [("kernel", ctypes.c_void_p), ("threads", ctypes.c_int64), ("group", ctypes.c_int64), ("values", ctypes.c_void_p)]


class HybridCrew(QuantCrew):
    NAMES = (*QuantCrew.NAMES, "stir", "recall", "level", "drift", "seal", "tile5", "poise", "allot", "bulge", "hoard", "join")

    def fixed(self, places, x):
        """Productos de ``x`` con matrices que viven en la tarjeta: ``places`` son (dirección, filas, formato)."""
        n = len(x)
        out = [self.model.pool.take((n, rows)) for _, rows, _ in places]
        for a in range(0, n, BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            self.upload(self.xs, part)
            for y, (place, rows, code) in zip(out, places, strict=True):
                self.tile(True, self.xs, place, self.wides, rows, x.shape[1], len(part), code)
                self.download(y[a : a + len(part)], self.wides)
        return out

    def blend(self, l, x, small):
        """La atención lineal de la capa ``l`` para todos los tokens de ``x``."""
        c, out, trips = self.card, self.model.pool.take(x.shape), []
        (ask, gate), last = c.spots[l]
        for a in range(0, len(x), BATCH):
            part = np.ascontiguousarray(x[a : a + BATCH], np.float32)
            n = len(part)
            self.upload(self.xs, part)
            self.upload(c.small, np.ascontiguousarray(small[a : a + n]))
            for (place, rows, code), to in ((ask, c.raw), (gate, c.gates)):
                self.tile(True, self.xs, place, to, rows, x.shape[1], n, code)
            for name, threads, group, addresses, numbers in c.blending(l, n, c.small):
                self.block(name, threads, addresses, [ctypes.c_float(v) if isinstance(v, float) else v for v in numbers], group)
            self.tile(True, c.answer, last[0], self.outs, last[1], c.wide, n, last[2])
            trips.append(self.bring(out[a : a + n], self.outs))
            c.lib.cuStreamQuery(None)
        for trip in trips:
            if trip:
                trip.finish()
        return out


class HybridCard(QuantCard):
    MORE = "slender", "stir", "recall", "level", "drift", "seal"
    CREW = HybridCrew
    fixed = None  # por capa: dónde está su experto fijo y su formato
    note = ""  # por qué la atención no está en la tarjeta
    spots = None  # por capa: las matrices de entrada y la de salida. None: la atención sigue en la CPU

    def fix(self):
        m, f = self.model, self.model.family
        d, hk, hv = f.state, f.state_groups, f.state_heads
        self.wide, self.both = hv * d, (2 * hk + hv) * d
        size = sum(a.nbytes for w in m.layers for a, _ in (*w["asks"], w["o"]))
        size += sum(w[k][0].nbytes for w in m.layers for k in ("fixed_gate", "fixed_up", "fixed_down"))
        size += sum(f.linear) * 4 * (7 * self.both + hv * d * d) + 4 * BATCH * (2 * self.both + 4 * self.wide)
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        if not self.crew or d not in (64, 128) or free.value < size + self.reserve + 64 * self.expert_bytes:
            self.note = f"{free.value // MIB} MiB libres y hacen falta {(size + self.reserve) // MIB + 64 * self.expert_bytes // MIB}"
            return
        raw = max(self.both, *(sum(a.shape[0] for a, _ in w["asks"]) for w in m.layers))
        self.raw, self.mixed = self.alloc(4 * BATCH * raw), self.alloc(4 * BATCH * self.both)
        self.gates, self.heads, self.answer = (self.alloc(4 * BATCH * self.wide) for _ in range(3))
        cols = max(m.h, *(w["o"][0].shape[1] for w in m.layers))
        self.sent, self.small = self.alloc(3 * cols + 8 * hv), self.alloc(8 * BATCH * hv)
        self.brief, self.reply = self.alloc(3 * cols), self.alloc(4 * m.h)
        self.keep_alive, spots, self.plans, self.homes = [], [], [], {}
        zero = np.zeros(hv * d * d, np.float32)
        for l, w in enumerate(m.layers):
            spots.append(([self.matrix(a) for a, _ in w["asks"]], self.matrix(w["o"][0])))
            if f.linear[l]:
                small = [self.alloc(a.nbytes) for a in (w["conv"], w["head_norm"])]
                self.upload(small[0], w["conv"]), self.upload(small[1], w["head_norm"])
                self.homes[l] = (*small, self.alloc(zero.nbytes), self.alloc(12 * self.both))
        self.spots = spots
        shapes = {w[k][0].shape for w in m.layers for k in ("fixed_gate", "fixed_up", "fixed_down")}
        if shapes == {(m.i, m.h), (m.h, m.i)}:
            self.fixed = [self.expert(w) for w in m.layers]
            self.board.wide, self.board.mid = self.alloc(8 * m.i), self.alloc(3 * m.i)
        self.packet, self.back = np.empty((3 * cols + 8 * hv) // 4, np.float32), np.empty(raw, np.float32)
        self.plans = [self.plan(l) for l in range(m.n)]
        self.clear()
        self.words()

    says = None  # el encargo que da las puntuaciones de todas las palabras. None: se calculan en la CPU

    def words(self):
        """La tabla que elige la palabra final, si no le quita más de un tercio del sitio a los expertos y da los mismos bits."""
        m, head = self.model, self.model.head
        if not m.head_there or 3 * head.nbytes > self.spare() - self.reserve:
            return
        rows, cols = head.shape
        each, place, logits = head.nbytes // rows, self.alloc(head.nbytes), self.alloc(4 * rows)
        data, step = head.data.reshape(rows, each), 2 * self.expert_bytes // each
        for a in range(0, rows, step):
            part = data[a : a + step]
            self.upload(self.staging, part)
            self.run("flip", len(part) * each // 2, (self.staging, place), (a, len(part), rows, each // 2))
        kept, self.keep_alive = self.keep_alive, []
        self.says = self.pack([self.product((place, rows, head.code), self.sent, cols, logits)]), rows, logits, self.keep_alive
        self.keep_alive, self.back = kept, np.empty(max(rows, len(self.back)), np.float32)
        x = np.random.default_rng(5).standard_normal((1, cols)).astype(np.float32)
        if not np.array_equal(self.scores(x[0]), m.linear(x, head)[0]):
            self.says = None
            for a in (place, logits):
                self.call("cuMemFree_v2", ctypes.c_uint64(a))

    def scores(self, x):
        steps, rows, logits, _ = self.says
        return self.errand(steps, x, rows, logits).copy()

    def clear(self):
        """Olvida lo leído."""
        if self.homes:
            self.ready()
            zero = np.zeros(max(self.wide * self.model.family.state, 3 * self.both), np.float32)
            for _, _, state, past in self.homes.values():
                self.upload(state, zero[: self.wide * self.model.family.state])
                self.upload(past, zero[: 3 * self.both])

    # ----- El resumen de otras conversaciones -----

    def sizes(self):
        """Por capa lineal: bytes del resumen y de los últimos tokens de la convolución."""
        return 4 * self.wide * self.model.family.state, 12 * self.both

    def home(self, before=None):
        """Sitio para el resumen de otra conversación. ``before``: el de la que copia. Devuelve lo que ``move`` intercambia."""
        sizes = self.sizes()
        room = sum(-(-s // 256) * 256 for s in sizes)
        self.lend(self.loans.get("charlas", 0) + room * len(self.homes), "charlas")
        base = self.alloc(room * len(self.homes))
        homes, plans, kept, mine = {}, list(self.plans), self.keep_alive, self.homes
        for i, (l, (conv, norm, *_)) in enumerate(mine.items()):
            state = base + i * room
            homes[l] = conv, norm, state, state + room - -(-sizes[1] // 256) * 256
            for source, target, size in zip(before[0][l][2:] if before else (0, 0), homes[l][2:], sizes, strict=True):
                part = np.zeros(size // 4, np.float32)
                if before:
                    self.call("cuMemcpyDtoH_v2", ctypes.c_void_p(part.ctypes.data), ctypes.c_uint64(source), ctypes.c_size_t(size))
                self.upload(target, part)
        self.homes, self.keep_alive = homes, []
        try:
            for l in homes:
                plans[l] = self.plan(l)
            return homes, plans, self.keep_alive, base
        finally:
            self.homes, self.keep_alive = mine, kept

    def move(self, home):
        """Pone en uso ese resumen y devuelve el que había."""
        before = self.homes, self.plans, self.keep_alive, home[3]
        self.homes, self.plans, self.keep_alive = home[:3]
        return before

    def vacate(self, homes):
        self.ready()
        for *_, base in homes:
            self.call("cuMemFree_v2", ctypes.c_uint64(base))
        self.lend(0, "charlas")

    def expert(self, w):
        """El experto fijo de una capa, en la misma forma que los demás."""
        parts = [w[k][0] for k in ("fixed_gate", "fixed_up", "fixed_down")]
        place = self.alloc(sum(p.nbytes for p in parts))
        self.put(place, [p.data for p in parts])
        return place, sum(p.code << 8 * (i + 1) for i, p in enumerate(parts))

    def matrix(self, w):
        """Una matriz girada. (dirección, filas, formato)."""
        rows, units = w.shape[0], w.nbytes // w.shape[0] // 2
        place = self.alloc(w.nbytes)
        self.upload(self.staging, w.data)
        self.run("flip", rows * units, (self.staging, place), (0, rows, rows, units))
        return place, rows, w.code

    def blending(self, l, n, small):
        """Los pasos entre las proyecciones y la matriz de salida, para ``n`` tokens."""
        f, eps = self.model.family, float(self.model.eps)
        d, hk, hv, both, wide = f.state, f.state_groups, f.state_heads, self.both, self.wide
        conv, norm, state, past = self.homes[l]
        return (
            ("stir", both * n, 128, (self.raw, conv, past, self.mixed), (both, n)),
            ("recall", both, 128, (self.raw, past), (both, n)),
            ("level", 2 * hk * n, 128, (self.mixed,), (2 * hk, d, both, n, eps)),
            ("drift", wide, 128, (self.mixed, small, state, self.heads), (hk, hv, d, n)),
            ("seal", wide * n, 128, (self.heads, norm, self.gates, self.answer), (hk, hv, d, 0, n, eps)),
        )

    def product(self, place, source, cols, to):
        address, rows, code = place
        return "crowdk", rows, 128, (source, source + 2 * cols, source + 2 * cols + cols // 8, to), (rows, cols // 256, 1, 0, 0, code), (address, *[0] * 7)

    def plan(self, l):
        """Los encargos de una palabra: [(pasos, cuántos), …]. Uno en las capas lineales y dos en las demás."""
        h, (asks, last) = self.model.h, self.spots[l]
        steps, at = [], 0
        if l in self.homes:
            for place, to in zip(asks, (self.raw, self.gates), strict=True):
                steps.append(self.product(place, self.sent, h, to))
            steps += self.blending(l, 1, self.sent + 3 * h)
            steps.append(("slender", self.wide // 32, 128, (self.answer, self.brief, self.brief + 2 * self.wide, self.brief + 2 * self.wide + self.wide // 8), (self.wide // 32,)))
            steps.append(self.product(last, self.brief, self.wide, self.reply))
            return [self.pack(steps)]
        for place in asks:
            steps.append(self.product(place, self.sent, h, self.raw + 4 * at))
            at += place[1]
        return [self.pack(steps), self.pack([self.product(last, self.sent, self.model.layers[l]["mixer"].wide, self.reply)])]

    def pack(self, steps):
        out = (Errand * len(steps))()
        for e, (name, threads, group, addresses, numbers, *more) in zip(out, steps, strict=True):
            boxes = [ctypes.c_uint64(v) for v in addresses] + [ctypes.c_float(v) if isinstance(v, float) else ctypes.c_int(v) for v in numbers]
            boxes += [ctypes.c_uint64(v) for v in (more[0] if more else ())]
            pointers = (ctypes.c_void_p * len(boxes))(*(ctypes.addressof(b) for b in boxes))
            self.keep_alive.append((boxes, pointers))
            e.kernel, e.threads, e.group, e.values = self.kernels[name].value, threads, group, ctypes.addressof(pointers)
        return out

    def errand(self, steps, x, floats, source, small=None):
        """Envía una palabra en enteros, hace ``steps`` y devuelve ``floats`` números de ``source``."""
        cols, p, lib = len(x), self.packet, self.model.lib
        at = p.ctypes.data
        lib.kibo_brief_input(x.ctypes.data, cols, at, at + 2 * cols, at + 2 * cols + cols // 8)
        size = 3 * cols
        if small is not None:
            ctypes.memmove(at + size, small.ctypes.data, small.nbytes)
            size += small.nbytes
        if code := lib.kibo_errand(ctypes.byref(self.board), self.sent, at, size, steps, len(steps), self.back.ctypes.data, source, floats):
            raise GpuError(f"error {code} de la GPU en la atención")
        return self.back[:floats]

    def settled(self):
        """Una capa de cada clase, con una palabra y con varias, debe dar los mismos bits que en la CPU."""
        if not self.spots:
            return
        m, r = self.model, np.random.default_rng(4)
        x = r.standard_normal((9, m.h)).astype(np.float32)
        kinds = {(m.family.linear[l], *(a.code for a, _ in (*m.layers[l]["asks"], m.layers[l]["o"]))): l for l in reversed(range(m.n))}
        try:
            for l in kinds.values():
                both = []
                for card in (None, self):
                    m.card = card
                    m.forget()
                    both.append([m.blend(l, x[a:b], a).tobytes() for a, b in ((0, 5), (5, 6), (6, 7), (7, 9))])
                if both[0] != both[1]:  # se queda en la CPU
                    self.spots, self.note = None, "Esta tarjeta no da la misma atención que la CPU"
                    break
        finally:
            m.card = None
            m.forget()
            self.clear()
        for step, (place, form) in zip(m.steps, self.fixed or (), strict=False):
            if self.spots and form >> 8 & 255 == form >> 16 & 255:
                step.g_fixed, step.fixed_form = place, form
