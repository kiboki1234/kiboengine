"""Un modelo denso sin comprimir que no cabe en la memoria, ayudado por su versión comprimida.

El original necesita todos sus pesos en cada pasada: 48 GB del disco por palabra. Pero en una pasada puede comprobar muchas
palabras a la vez. Así que la versión comprimida (GGUF, con llama.cpp) escribe un borrador y el original lo comprueba entero
de una vez. Se queda lo que él mismo habría escrito y, en la primera diferencia, manda la suya: la respuesta es la del
original. Mientras el disco trabaja para comprobar, el borrador sigue creciendo.

Es decodificación especulativa (Leviathan y otros, 2023) con el propio modelo cuantizado como borrador.

    python -m kiboengine.pareja models/ORIGINAL models/COMPRIMIDO --prompt "Hola"
"""

import argparse
import json
import threading
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .core.store import Reader, Slot
from .tokens import stop_ids

PLAIN = ("mistral", "llama")  # atención con RoPE y SwiGLU, sin variantes
FORMATS = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def read_card(root):
    """Lo que hace falta del config.json. En los modelos con visión, solo la parte de texto."""
    cfg = json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
    cfg = cfg.get("text_config") or cfg
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if cfg.get("model_type") not in PLAIN or rope.get("rope_type", rope.get("type", "default")) != "default" or cfg.get("sliding_window") or cfg.get("hidden_act", "silu") != "silu":
        raise ValueError("Por ahora la pareja solo admite modelos Mistral y Llama sin variantes")
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    return dict(
        width=width, heads=heads, kv=cfg.get("num_key_value_heads") or heads, head=cfg.get("head_dim") or width // heads, layers=cfg["num_hidden_layers"],
        eps=cfg.get("rms_norm_eps", 1e-6), theta=cfg.get("rope_theta") or rope.get("rope_theta") or 10000.0, vocab=cfg["vocab_size"],
    )  # fmt: skip


class Dense(Reader):
    """El original. Lee las matrices en orden, siempre el mismo, y adelanta las siguientes mientras calcula."""

    def __init__(self, root, context=2048, device=None, ahead=4, readers=4):
        self.card = c = read_card(root)
        super().__init__(root, readers, 1)
        try:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.kind = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            info, mark = self.files.info, "layers.0.self_attn.q_proj.weight"
            first = next((k for k in info if k.endswith(mark) and "vision" not in k), None)
            if first is None:
                raise ValueError("Los pesos no siguen los nombres esperados")
            self.base = base = first[: -len(mark)]
            if any(k.startswith(base) and k.endswith(".bias") for k in info):
                raise ValueError("Por ahora la pareja no admite modelos con sesgos")
            self.head = next((k for k in info if k.endswith("lm_head.weight")), f"{base}embed_tokens.weight")
            self.embed = info[f"{base}embed_tokens.weight"]
            self.small = {k: self.whole(k) for k in info if k.startswith(base) and k.endswith("norm.weight")}
            self.pieces = []  # cada una, una lista de (nombre, archivo, posición, forma, formato)
            for i in range(c["layers"]):
                at = f"{base}layers.{i}."
                self.pieces.append([self.part(f"{at}self_attn.{n}_proj.weight") for n in "qkvo"])
                self.pieces += [[self.part(f"{at}mlp.{n}_proj.weight")] for n in ("gate", "up", "down")]
            # La última matriz da una puntuación por palabra del vocabulario. En cuatro partes ocupa como las demás.
            step = -(-c["vocab"] // 4)
            self.pieces += [[self.part(self.head, a, min(step, c["vocab"] - a))] for a in range(0, c["vocab"], step)]
            self.bytes = sum(self.weigh(p) for piece in self.pieces for p in piece)
            most = max(len(p) for p in self.pieces)
            room = [max(self.weigh(p[j]) for p in self.pieces if len(p) > j) for j in range(most)]
            self.holes, self.waiting, self.turn = [Slot(room, self.engine) for _ in range(max(2, ahead))], {}, 0
            self.keys = torch.zeros(c["layers"], c["kv"], context, c["head"], dtype=self.kind, device=self.device)
            self.values = torch.zeros_like(self.keys)
            self.context, self.length = context, 0
            half = torch.arange(0, c["head"], 2, dtype=torch.float32) / c["head"]
            angles = torch.outer(torch.arange(context, dtype=torch.float32), 1 / c["theta"] ** half).repeat(1, 2)
            self.cos, self.sin = angles.cos().to(self.device, self.kind), angles.sin().to(self.device, self.kind)
            self.advance()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def weigh(part):
        return part[3].numel() * torch.empty(0, dtype=part[4]).element_size()

    def part(self, name, row=0, rows=None):
        path, at, shape, kind = self.files.info[name]
        self.number(path)
        rows = shape[0] - row if rows is None else rows
        size = torch.Size((rows, *shape[1:]))
        return name, path, at + row * (self.files.size(name) // shape[0]), size, FORMATS[kind]

    def whole(self, name):
        return torch.from_numpy(self.floats(name).copy()).to(self.device, self.kind)

    def words(self, ids):
        """Solo las filas de estas palabras: la tabla entera ocupa más de 1 GB."""
        path, at, shape, kind = self.embed
        self.number(path)
        each = self.files.size(f"{self.base}embed_tokens.weight") // shape[0]
        rows = self.pull([(path, at + i * each, each) for i in ids])
        return torch.stack([torch.frombuffer(bytearray(r), dtype=FORMATS[kind]) for r in rows]).to(self.device, self.kind)

    # --- Lectura en cadena

    def advance(self):
        """Pide las siguientes piezas mientras quede un hueco."""
        while self.holes:
            i = (self.turn + len(self.waiting)) % len(self.pieces)
            slot = self.holes.pop()
            slot.load(self.numbers, [(p[1], p[2], self.weigh(p)) for p in self.pieces[i]], 0)
            self.waiting[i] = slot

    def take(self):
        """Los pesos de la pieza que toca, ya en la tarjeta."""
        i = self.turn
        slot = self.waiting[i]
        if slot.finish() != Slot.DONE:
            raise OSError("No se pudo leer una parte del modelo")
        out = [torch.frombuffer(d, dtype=torch.uint8).view(p[4]).view(p[3]).to(self.device, self.kind, copy=True) for d, p in zip(slot.parts, self.pieces[i])]
        del self.waiting[i]
        self.holes.append(slot)
        self.turn = (i + 1) % len(self.pieces)
        self.advance()
        return out

    # --- Cálculo

    def norm(self, x, name):
        y = x.float()
        return self.small[f"{self.base}{name}"] * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.card["eps"])).to(self.kind)

    @torch.inference_mode()
    def read(self, ids):
        """Añade estos tokens. Devuelve, tras cada uno, el siguiente más probable. Una sola pasada por el disco."""
        c, n, past = self.card, len(ids), self.length
        if past + n > self.context:
            raise ValueError("La conversación no cabe. Sube el contexto")
        x = self.words(ids)
        cos, sin = self.cos[past : past + n], self.sin[past : past + n]
        mask = torch.ones(n, past + n, dtype=torch.bool, device=self.device).tril(past)

        def turn(y):
            a, b = y.chunk(2, -1)
            return y * cos + torch.cat((-b, a), -1) * sin

        for i in range(c["layers"]):
            y = self.norm(x, f"layers.{i}.input_layernorm.weight")
            q, k, v, o = self.take()
            split = lambda w, y=y: F.linear(y, w).view(n, -1, c["head"]).transpose(0, 1)  # noqa: E731
            self.keys[i, :, past : past + n], self.values[i, :, past : past + n] = turn(split(k)), split(v)
            many = c["heads"] // c["kv"]
            keys, values = (t[i, :, : past + n].repeat_interleave(many, 0) for t in (self.keys, self.values))
            y = F.scaled_dot_product_attention(turn(split(q)), keys, values, attn_mask=mask)
            x = x + F.linear(y.transpose(0, 1).reshape(n, -1), o)
            y = self.norm(x, f"layers.{i}.post_attention_layernorm.weight")
            (gate,) = self.take()
            z = F.silu(F.linear(y, gate))
            del gate, q, k, v, o
            (up,) = self.take()
            z = z * F.linear(y, up)
            del up
            (down,) = self.take()
            x = x + F.linear(z, down)
            del down
        x = self.norm(x, "norm.weight")
        best = place = None
        row = 0
        while self.turn:  # las partes de la última matriz
            (w,) = self.take()
            top, at = F.linear(x, w).float().max(-1)
            at = at + row
            row += w.shape[0]
            if best is None:
                best, place = top, at
            else:
                place = torch.where(top > best, at, place)
                best = torch.maximum(best, top)
        self.length = past + n
        return place.tolist()

    def close(self):
        for slot in getattr(self, "waiting", {}).values():
            slot.finish()
        super().close()


class Llama:
    """El comprimido, en llama.cpp con el reparto del modo general."""

    def __init__(self, root, context=2048, pace="ultra", margin=None):
        from . import general, tuning

        mine = tuning.manual()
        if margin is not None:  # GB de vídeo que se dejan para el original
            mine = {**mine, "video_libre": margin}
        usual = general.arrange
        general.arrange = lambda *a, **k: usual(*a, **{**k, "chosen": mine})
        try:
            self.chat = general.GeneralChat(root, context, lambda **k: None, pace)
        finally:
            general.arrange = usual
        self.link = None

    def ask(self, path, body):
        link = self.chat.connect()
        link.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "Authorization": f"Bearer {self.chat.key}"})
        reply = link.getresponse()
        if reply.status != 200:
            raise RuntimeError(reply.read()[:300].decode("utf-8", "replace"))
        return link, reply

    def tokens(self, text):
        link, reply = self.ask("/tokenize", dict(content=text, add_special=False, parse_special=True))
        try:
            return json.loads(reply.read())["tokens"]
        finally:
            link.close()

    def write(self, ids, count):
        """Continúa ``ids``. Da los tokens según salen. Cerrar el generador lo detiene."""
        ids, goal = list(ids), len(ids) + count
        while len(ids) < goal:
            begin, hidden = len(ids), 0
            link, reply = self.ask("/completion", dict(prompt=ids, n_predict=goal - begin, temperature=0, cache_prompt=True, return_tokens=True, stream=True))
            try:
                for line in reply:
                    if not line.startswith(b"data:"):
                        continue
                    data = json.loads(line[5:])
                    new = data.get("tokens") or []
                    # Un token que es medio carácter no se envía. Se nota porque la cuenta salta.
                    if hidden := max(0, data.get("tokens_predicted", 0) - (len(ids) - begin) - len(new)):
                        break
                    for token in new:
                        ids.append(token)
                        yield token
                    if data.get("stop"):
                        return
            finally:
                link.close()
            if not hidden:
                return
            link, reply = self.ask("/completion", dict(prompt=ids, n_predict=hidden, temperature=0, cache_prompt=True, return_tokens=True, stream=False))
            try:
                new = json.loads(reply.read()).get("tokens") or []
            finally:
                link.close()
            for token in new:
                ids.append(token)
                yield token
            if len(new) < hidden:
                return

    def close(self):
        self.chat.close()


class Draft:
    """El borrador, escrito en otro hilo para que crezca mientras el original comprueba."""

    def __init__(self, writer, most=160):
        self.writer, self.most, self.lock = writer, most, threading.Condition()
        self.ready, self.round, self.ended, self.error, self.over = [], 0, True, None, False
        self.job, self.count, self.seconds = None, 0, 0.0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def restart(self, text):
        with self.lock:
            self.round += 1
            self.ready, self.ended, self.job = [], False, list(text)
            self.lock.notify_all()

    def run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.job is not None or self.over)
                if self.over:
                    return
                text, turn, self.job = self.job, self.round, None
            try:
                stream, last = self.writer.write(text, self.most), time.perf_counter()
                for i, token in enumerate(stream):
                    now = time.perf_counter()
                    with self.lock:
                        if i:  # el primero incluye leer el texto
                            self.count, self.seconds = self.count + 1, self.seconds + now - last
                        if turn != self.round or self.over:
                            break
                        self.ready.append(token)
                        self.lock.notify_all()
                    last = now
                stream.close()
            except Exception as exc:  # noqa: BLE001 - se cuenta en el hilo principal
                self.error = exc
            with self.lock:
                if turn == self.round:
                    self.ended = True
                self.lock.notify_all()

    @property
    def speed(self):
        return self.count / self.seconds if self.seconds else 0

    def wait(self, count):
        """Espera a tener ``count`` tokens, o los que haya si el borrador terminó. No los quita."""
        with self.lock:
            self.lock.wait_for(lambda: len(self.ready) >= count or self.ended or self.error)
            if self.error:
                raise RuntimeError(f"El modelo comprimido falló: {self.error}")
            return list(self.ready)

    def drop(self, count):
        with self.lock:
            del self.ready[:count]

    def close(self):
        with self.lock:
            self.over = True
            self.lock.notify_all()


def best_length(sure, passing, writing, have, most):
    """Cuántos tokens conviene comprobar en una pasada de ``passing`` segundos si cada uno acierta con probabilidad ``sure``."""

    def rate(m):
        kept = (1 - sure ** (m + 1)) / (1 - sure)
        return kept / (passing + max(0, m - have) / max(writing, 1e-6))

    return max(range(1, most + 1), key=rate)


class Pair:
    def __init__(self, big, draft, most=128):
        self.big, self.draft, self.most = big, draft, most
        self.passes, self.sure = [], 0.95

    def generate(self, ids, count, stops=()):
        """Los tokens del original, en tandas según los va confirmando."""
        big, draft, text = self.big, self.draft, list(ids)
        if len(ids) + count + self.most + 1 > big.context:
            raise ValueError("La conversación no cabe. Sube el contexto")
        big.length, self.passes = 0, []
        draft.restart(text)
        given = 0
        # La primera pasada lee la pregunta. Ya puede llevar borrador: cuesta lo mismo.
        guess = draft.wait(min(best_length(self.sure, big.bytes / 2e9, 3, 0, self.most), count))[: max(0, count - 1)]
        while given < count:
            begin = time.perf_counter()
            fresh = text[big.length :]
            told = big.read([*fresh, *guess])[len(fresh) - 1 :]
            took = time.perf_counter() - begin
            good = 0
            while good < len(guess) and guess[good] == told[good]:
                good += 1
            new = told[: good + 1]
            text += new
            big.length = len(text) - 1  # lo rechazado se olvida
            self.passes.append(dict(seconds=round(took, 2), asked=len(guess), good=good))
            if guess:
                tried = min(len(guess), good + 1)
                self.sure = min(0.995, 0.7 * self.sure + 0.3 * (good / tried)) if tried else self.sure
            for token in new:
                given += 1
                yield token
                if token in stops or given >= count:
                    draft.restart(text)
                    return
            draft.drop(len(guess))
            # El token que puso el original puede ser justo el que seguía en el borrador.
            if good == len(guess) and (after := draft.wait(1)) and after[0] == new[-1]:
                draft.drop(1)
                if draft.ended and not draft.ready:
                    draft.restart(text)
            else:
                draft.restart(text)
            have = len(draft.ready)
            want = best_length(self.sure, took, draft.speed or 3, have, self.most)
            guess = draft.wait(min(want, count - given))[: self.most]
            guess = guess[: max(0, count - given - 1)]


def main(argv=None):
    import psutil
    from tokenizers import Tokenizer

    from .swarm import chat

    p = argparse.ArgumentParser(prog="kiboengine pareja", description=__doc__.split("\n")[0])
    p.add_argument("original", type=Path)
    p.add_argument("comprimido", type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--device")
    p.add_argument("--video-libre", type=float, default=2.0, help="GB de la tarjeta que se dejan para el original")
    p.add_argument("--metrics", type=Path)
    a = p.parse_args(argv)
    tok = Tokenizer.from_file(str(a.original / "tokenizer.json"))
    said = chat(a.original, a.prompt, "low")
    ids = tok.encode(said, add_special_tokens=False).ids
    small = Llama(a.comprimido, a.context, margin=a.video_libre)
    draft = None
    try:
        if small.tokens(said) != ids:
            raise SystemExit("Los dos modelos no parten el texto igual: no son del mismo original")
        with Dense(a.original, a.context, a.device) as big:
            print(f"Original: {big.bytes / 1e9:.1f} GB por pasada, en {big.device.type}. Comprimido: {small.chat.where()}\n", flush=True)
            draft, out, shown, marks, begin = Draft(small), [], "", [], time.perf_counter()
            pair, low = Pair(big, draft), psutil.virtual_memory().available
            for token in pair.generate(ids, a.new_tokens, stop_ids(a.original)):
                out.append(token)
                marks.append(time.perf_counter() - begin)
                low = min(low, psutil.virtual_memory().available)
                text = tok.decode(out)
                if not text.endswith("\ufffd"):
                    print(text[len(shown) :], end="", flush=True)
                    shown = text
            passes = pair.passes
            later = passes[1:]
            each = sum(x["seconds"] for x in later) / len(later) if later else None
            asked, good = sum(x["asked"] for x in later), sum(x["good"] for x in later)
            report = dict(
                prompt_tokens=len(ids), tokens=len(out), text=shown, ids=out, total_s=round(marks[-1], 1), first_s=round(marks[0], 1),
                tokens_per_s=round((len(out) - 1) / (marks[-1] - marks[0]), 3) if len(out) > 1 and marks[-1] > marks[0] else None,
                original_alone_tokens_per_s=round(1 / each, 4) if each else None, passes=passes, drafted=asked, accepted=good,
                draft_tokens_per_s=round(draft.speed, 2), read_gb=round(big.read_bytes / 1e9, 1), free_ram_gib=round(low / 2**30, 2),
            )  # fmt: skip
    finally:
        if draft:
            draft.close()
        small.close()
    print("\n\n" + json.dumps({k: v for k, v in report.items() if k not in ("text", "ids", "passes")}, indent=1, ensure_ascii=False))
    if a.metrics:
        a.metrics.parent.mkdir(parents=True, exist_ok=True)
        a.metrics.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
