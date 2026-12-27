"""Modelos densos con pesos de tres valores (-1, 0 y 1), como Loyal 6GB, que parte de Qwen3.8-27B.

No tienen expertos: cada palabra usa todos los pesos. Por eso no se leen del disco mientras se genera. Las
últimas capas van a la tarjeta, si la hay, y las demás a la RAM: nada se guarda dos veces.
"""

import ctypes
import time

import numpy as np

from .core.cache import Memory
from .core.native import Dense3
from .core.store import Reader
from .families import family, read_config
from .swarm_gpu import GpuError

CHUNK = 32  # palabras que se leen de una vez


class NoCache:
    """Lo que los informes preguntan a la caché de expertos, que aquí no existe."""

    hits = misses = made = limit = 0


class Ternary(Reader):
    def __init__(self, root, *, context=1024, threads=4, gpu_mib=None, video_mib=512, library=None, readers=4, awake=False, layers=None, **_):
        f = self.family = family(read_config(root))
        self.cfg = f.cfg
        if not 1 <= context <= f.limit or threads < 1:
            raise ValueError("Contexto o hilos inválidos")
        # Quien llama también calcula, así que cada hilo de más solo espera a los demás.
        super().__init__(root, readers, threads)
        self.h, self.n, self.eps, self.context, self.threads = f.hidden, f.layers, f.eps, context, threads
        self.read_facts()
        self.desk = self.lib.kibo_desk()
        self.gpu, self.card, self.gpu_error, self.look, self.forecast = None, None, None, None, None
        self.gpu_hits = self.gpu_copies = self.ahead = self.guessed = self.guessed_right = self.expert_bytes = 0
        self.gpu_seconds, self.cache, self.progress = 0.0, NoCache(), None
        self.times = dict(cpu=0.0, tarjeta=0.0, head=0.0)
        self.inv = np.float32(1) / np.float32(f.theta) ** (np.arange(0, f.turn, 2, dtype=np.float32) / f.turn)
        self.norm, self.table = self.floats("output_norm.weight"), self.packed("token_embd.weight")
        self.output = self.packed("output.weight")
        if self.table.kind != "Q2_K" or self.output.kind != "Q3_K" or self.output.shape != self.table.shape:
            raise ValueError("Tabla de palabras en un formato no admitido")
        self.words, self.sinks = self.table.shape[0], np.full(f.heads, -1e30, np.float32)
        self.layers, self.first = [None] * self.n, self.n  # desde ``first``, en la tarjeta
        if gpu_mib is None or gpu_mib > 0:
            self.open_card(layers, library=library, reserve_mib=video_mib, limit_mib=gpu_mib, awake=awake)
        for l in range(self.first):
            self.layers[l] = self.load_layer(l)
        self.forget()

    def open_card(self, layers, **options):
        """Con las capas que quepan. Si otra aplicación toma memoria entretanto, se intenta con menos."""
        from .ternary_gpu import Card

        for _ in range(5):
            self.fits = 0
            try:
                self.card = Card(self, layers=layers, **options)
                self.first, self.gpu_error = self.card.first, None
                return
            except (GpuError, OSError, AttributeError) as exc:
                self.gpu_error = str(exc)
                if self.fits < 4 or "cuMemAlloc" not in self.gpu_error:
                    return
                layers = self.fits - 3

    def read_facts(self):
        """Cómo están girados los pesos. Quien no lo sepa daría respuestas sin sentido, así que se comprueba todo."""
        f, facts = self.family, self.files.facts
        get = lambda k, d=None: facts.get(f"prism.hadamard.{k}", d)  # noqa: E731
        mode = get("sign_mode")
        good = facts.get("general.architecture") == "qwen35" and get("version") == 1 and get("block_size") == 1024
        good = good and get("transform") == "normalized-sylvester-walsh-hadamard" and get("axis") == "input-last-dimension"
        if not good or mode not in ("explicit", "explicit-post") or get("inverse_weight_names"):
            raise ValueError("El modelo guarda sus pesos de una forma que este motor no conoce")
        self.after, self.grouped, self.signs, at = mode == "explicit-post", bool(get("gdn_v_grouped", False)), {}, 0
        values = np.array(get("sign_values"), np.float32)
        for width in get("sign_widths"):
            self.signs[width], at = values[at : at + width].copy(), at + width
        if at != len(values) or not np.all(np.abs(values) == 1):
            raise ValueError("Signos de rotación dañados")
        turned = {k for k, (*_, kind) in self.files.info.items() if kind == "TQ1_0"}
        if turned != set(get("weight_names")):
            raise ValueError("Hay matrices sin girar, y este motor las espera todas giradas")
        need = {self.h, f.inner, *(self.wide(l) for l in range(self.n))}
        if any(w % 1024 or w not in self.signs for w in need) or f.groups * f.head % 128:
            raise ValueError("Anchos no admitidos por el motor nativo")

    def wide(self, l):
        """Ancho de lo que entra en la matriz de salida de la atención."""
        f = self.family
        return f.state_heads * f.state if f.linear[l] else f.heads * f.head

    def parts(self, l):
        """Nombre y forma de las matrices de tres valores de una capa."""
        f, d = self.family, self.family.state
        if f.linear[l]:
            both = (2 * f.state_groups + f.state_heads) * d
            ask = [("attn_qkv", both), ("attn_gate", self.wide(l))]
            out = "ssm_out"
        else:
            ask, out = [("attn_q", 2 * self.wide(l)), ("attn_k", f.groups * f.head), ("attn_v", f.groups * f.head)], "attn_output"
        shapes = {n: (rows, self.h) for n, rows in ask} | {out: (self.h, self.wide(l))}
        shapes |= {"ffn_gate": (f.inner, self.h), "ffn_up": (f.inner, self.h), "ffn_down": (self.h, f.inner)}
        for name, shape in shapes.items():
            if self.files.info[f"blk.{l}.{name}.weight"][2:] != (shape, "TQ1_0"):
                raise ValueError(f"Forma o formato inesperado: blk.{l}.{name}")
        return [n for n, _ in ask], out, shapes

    def small(self, l):
        """Lo que no son matrices de tres valores, en FP32."""
        f, p = self.family, f"blk.{l}."
        names = dict(attn_norm="attn_norm.weight", ffn_norm="post_attention_norm.weight")
        if f.linear[l]:
            names |= dict(alpha="ssm_alpha.weight", beta="ssm_beta.weight", bias="ssm_dt.bias", decay="ssm_a", conv="ssm_conv1d.weight", head_norm="ssm_norm.weight")
        else:
            names |= dict(q_norm="attn_q_norm.weight", k_norm="attn_k_norm.weight")
        out = {k: np.ascontiguousarray(self.floats(p + n), np.float32) for k, n in names.items()}
        if f.linear[l]:
            out["conv"] = np.ascontiguousarray(out["conv"].T)  # por antigüedad y después por canal
        return out

    def woven(self, name):
        """Una matriz de tres valores, tejida para que el procesador consulte tablas en vez de multiplicar."""
        w, (lib, engine) = self.packed(name), self.engine
        out = np.empty(lib.kibo_woven_bytes(*w.shape), np.uint8)
        lib.kibo_weave(engine, w.address, *w.shape, out.ctypes.data)
        return out

    def load_layer(self, l):
        f, (ask, out, shapes), w = self.family, self.parts(l), self.small(l)
        big = {n: self.woven(f"blk.{l}.{n}.weight") for n in shapes}
        step = Dense3(out=big[out].ctypes.data, gate=big["ffn_gate"].ctypes.data, up=big["ffn_up"].ctypes.data, down=big["ffn_down"].ctypes.data)
        for i, n in enumerate(ask):
            step.ask[i], step.ask_rows[i] = big[n].ctypes.data, shapes[n][0]
        for k, a in w.items():
            setattr(step, k, a.ctypes.data)
        for k, width in (("signs_h", self.h), ("signs_v", self.wide(l)), ("signs_f", f.inner)):
            setattr(step, k, self.signs[width].ctypes.data)
        step.sinks, step.h, step.wide, step.mid, step.eps = self.sinks.ctypes.data, self.h, self.wide(l), f.inner, self.eps
        step.linear, step.after, step.grouped, step.turn = f.linear[l], self.after, self.grouped, f.turn
        step.heads, step.groups, step.d = (f.state_heads, f.state_groups, f.state) if f.linear[l] else (f.heads, f.groups, f.head)
        return dict(step=step, big=big, small=w)

    def forget(self):
        f, self.pos, self.said = self.family, 0, []
        self.memory = [None] * self.n
        for l in range(self.first):
            if f.linear[l]:
                both = (2 * f.state_groups + f.state_heads) * f.state
                self.memory[l] = np.zeros((3, both), np.float32), np.zeros((f.state_heads, f.state, f.state), np.float32)
            else:
                self.memory[l] = Memory(f.groups, f.head, None)
        if self.card:
            self.card.forget()

    reset = forget

    def relieve(self):
        """No hay caché que reducir."""

    def memory_bytes(self, tokens):
        f = self.family
        each = 4 * f.state_heads * f.state**2
        return sum(each if x else tokens * 8 * f.groups * f.head for x in f.linear)

    def embedding(self, tokens):
        ids = np.asarray(tokens)
        if ids.min() < 0 or ids.max() >= self.words:
            raise ValueError("Token fuera del vocabulario")
        rows = self.table.data.reshape(self.words, -1)
        x = np.empty((len(ids), self.h), np.float32)
        for i, t in enumerate(ids.tolist()):
            self.lib.kibo_q2_row(rows[t].ctypes.data, self.h, x[i].ctypes.data)
        return x

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + np.float32(self.eps)) * w

    def cpu(self, x):
        """Las capas de la RAM para unas palabras seguidas."""
        n, (lib, engine) = len(x), self.engine
        angle = np.arange(self.pos, self.pos + n, dtype=np.float32)[:, None] * self.inv
        cos, sin = np.cos(angle), np.sin(angle)
        for l in range(self.first):
            step, m = self.layers[l]["step"], self.memory[l]
            if self.family.linear[l]:
                step.past, step.state = m[0].ctypes.data, m[1].ctypes.data
            else:
                step.at = m.room(self.pos, n)
                step.keys, step.values, step.room = m.keys.ctypes.data, m.values.ctypes.data, m.keys.shape[1]
                step.cos, step.sin = cos.ctypes.data, sin.ctypes.data
            lib.kibo_dense3(engine, ctypes.byref(step), self.desk, x.ctypes.data, n)

    def lose_card(self, reason):
        """La tarjeta falló: sus capas vuelven a la RAM y la conversación se lee otra vez."""
        self.gpu_error, said = reason, self.said
        self.card.close()
        self.card = None
        for l in range(self.first, self.n):
            self.layers[l] = self.load_layer(l)
        self.first = self.n
        self.forget()
        return said

    def run(self, tokens, scores=False):
        """Pasa ``tokens`` por el modelo. Devuelve el último estado o, con ``scores``, las puntuaciones."""
        tokens = [int(t) for t in tokens]
        if not tokens or self.pos + len(tokens) > self.context:
            raise ValueError("La entrada supera el contexto")
        whole, done, y = len(tokens), 0, None
        while done < whole:
            part = tokens[done : done + CHUNK]
            x = self.embedding(part)
            a = time.perf_counter()
            if self.card:
                self.card.touch()
            self.cpu(x)
            b = time.perf_counter()
            last = done + len(part) == whole
            if self.card:
                try:
                    y = self.card.run(x, self.pos, last and scores)
                except GpuError as exc:
                    before = self.lose_card(str(exc))
                    return self.run([*before, *tokens], scores)
            else:
                y = x[-1:]
            self.times["cpu"] += b - a
            self.times["tarjeta"] += time.perf_counter() - b
            self.pos += len(part)
            self.said += part
            done += len(part)
            if self.progress and whole > 1:
                self.progress(done, whole)
        if self.card and scores:
            return y
        return self.scores(y) if scores else y

    def scores(self, x):
        t = time.perf_counter()
        x = np.ascontiguousarray(self.rms(x[-1:], self.norm), np.float32)
        y = np.empty(self.words, np.float32)
        lib, engine = self.engine
        lib.kibo_scores3(engine, self.desk, x.ctypes.data, self.output.address, self.words, self.h, y.ctypes.data)
        self.times["head"] += time.perf_counter() - t
        return y

    def forward(self, tokens):
        return self.run(tokens, True)

    def best(self, tokens):
        return int(self.run(tokens, True).argmax())

    def generate(self, tokens, count, eos=(), *, temperature=0.0, seed=0, **_):
        if count < 1 or len(tokens) + count - 1 > self.context - self.pos:
            raise ValueError("Entrada y salida superan el contexto")
        rng = np.random.default_rng(seed)
        logits = self.forward(tokens)
        for i in range(count):
            if temperature > 0:
                p = np.exp((logits - logits.max()).astype(np.float64) / temperature)
                token = int(rng.choice(len(p), p=p / p.sum()))
            else:
                token = int(logits.argmax())
            yield token
            if token in eos or i == count - 1:
                return
            logits = self.forward([token])

    def close(self):
        if getattr(self, "card", None):
            self.card.close()
            self.card = None
        if getattr(self, "desk", None):
            self.lib.kibo_desk_free(self.desk)
            self.desk = None
        super().close()
