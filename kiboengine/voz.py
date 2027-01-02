"""Voz a texto con los modelos Whisper de OpenAI, en el núcleo de KiboEngine y sin PyTorch.

Whisper mira siempre 30 segundos, aunque el audio dure 4. Aquí mira solo el audio que hay y pone detrás el
resultado de escuchar silencio, que se calcula una vez por modelo y se guarda. Un audio largo se corta en los
silencios y sus trozos se escriben a la vez: cada peso se lee de la memoria una vez para todos.
Los pesos van en un byte, con la entrada en 16 bits. Si un trozo recortado entra en bucle, se repite entero.

    python -m kiboengine voz MODELO audio.wav
"""

import argparse
import ctypes
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from .core.store import Reader

F = np.float32
RATE, HOP, WINDOW = 16000, 160, 400
WHOLE = 3000  # columnas de 10 ms que Whisper mira de una vez: 30 s
LASTS = 30  # columnas: un golpe más corto no dice a qué volumen habla alguien
SPARE = 200  # columnas de silencio tras el audio
PIECE = 20  # segundos de un trozo, como mucho
TOGETHER = 8  # trozos que se escriben a la vez
QUIET = 0.003  # por debajo de este volumen medio, el modelo decide si alguien habla
NOTHING = 0.0001  # por debajo de este ni se escucha
CLEAR = 0.01  # lo que suena más bajo que esto se amplifica
NOBODY = 0.6  # probabilidad de que no haya voz a partir de la cual se duda de un trozo bajo
ROOM = 448


def bank(count):
    """Filtros mel de Slaney, [frecuencias, count]."""

    def hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * math.log(6.4) / 27))

    at = hz(np.linspace(0, 15 + math.log(8) / math.log(6.4) * 27, count + 2))
    ramps = at[:, None] - np.linspace(0, RATE / 2, WINDOW // 2 + 1)[None]
    gap = np.diff(at)[:, None]
    out = np.maximum(0, np.minimum(-ramps[:-2] / gap[:-1], ramps[2:] / gap[1:]))
    return (out * (2 / (at[2:] - at[:-2]))[:, None]).astype(F).T


def spectrum(audio, filters, columns):
    """El audio como lo ve Whisper: [columnas, filtros]."""
    size = columns * HOP
    audio = np.pad(audio[:size], (0, max(0, size - len(audio))))
    x = np.pad(audio, WINDOW // 2, mode="reflect")
    x = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP][:columns] * np.hanning(WINDOW + 1)[:-1].astype(F)
    x = np.fft.rfft(x, axis=1)
    x = np.log10(np.maximum((x.real**2 + x.imag**2).astype(F) @ filters, 1e-10))
    return ((np.maximum(x, x.max() - 8) + 4) / 4).astype(F)


def volume(audio):
    """Volumen medio alrededor de cada 10 ms."""
    level = np.abs(audio[: len(audio) // HOP * HOP]).reshape(-1, HOP).mean(1) if len(audio) >= HOP else np.zeros(1, F)
    return np.convolve(level, np.ones(20, F) / 20, "same")[: len(level)]


def amplified(sound, loud):
    """Un trozo que suena bajo, con el volumen de una voz normal."""
    return sound if loud >= CLEAR else np.clip(sound * F(5 * CLEAR / loud), -1, 1)


def cut(audio, longest=PIECE):
    """[(inicio, fin, volumen)], en muestras: corta en el momento más callado y salta el silencio completo."""
    smooth = volume(audio)
    out, at, most = [], 0, longest * RATE // HOP
    while at < len(smooth):
        end = len(smooth)
        if end - at > most:
            low = at + most * 2 // 5
            end = low + int(smooth[low : at + most].argmin())
        part = smooth[at:end]
        loud = float(np.partition(part, -LASTS)[-LASTS] if len(part) >= LASTS else part.max())
        if loud > NOTHING:
            out.append((at * HOP, len(audio) if end == len(smooth) else end * HOP, loud))
        at = end
    return out


def loops(ids):
    """¿Termina repitiendo lo mismo?"""
    n = len(ids)
    sizes = [(k, 5) for k in range(1, 5)] + [(k, 3) for k in range(5, 8)] + [(k, 2) for k in range(8, 40)]
    return any(n >= k * times and all(ids[n - k * (i + 1) : n - k * i] == ids[n - k :] for i in range(1, times)) for k, times in sizes)


def pointers(items):
    return (ctypes.c_void_p * len(items))(*items)


class Whisper:
    """``threads``: hilos de cálculo; sin él, los núcleos físicos menos uno."""

    def __init__(self, root, threads=None):
        root = Path(root)
        self.cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if self.cfg.get("model_type") != "whisper":
            raise ValueError("Esto no es un modelo Whisper")
        path = root / "generation_config.json"
        self.rules = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.wide, self.heads = self.cfg["d_model"], self.cfg["encoder_attention_heads"]
        self.each = self.wide // self.heads
        if self.wide % 32 or self.each % 8 or self.cfg["decoder_attention_heads"] != self.heads:
            raise ValueError("Tamaño de Whisper no admitido")
        self.filters, self.stop, self.tokenizer = bank(self.cfg["num_mel_bins"]), self.cfg["eos_token_id"], None
        if threads is None:
            import psutil

            threads = max(1, (psutil.cpu_count(logical=False) or 2) - 1)
        self.files = Reader(root, 1, threads)
        self.lib, self.engine = self.files.engine
        try:
            self.load()
        except BaseException:
            self.close()
            raise
        self.root, self.hush = root, None
        # Un escritor recortado, como el del turbo, se repite o se inventa «Gracias» si no ve los 30 s: necesita más contexto.
        cropped = self.cfg["decoder_layers"] < self.cfg["encoder_layers"]
        self.least, self.tail = (1000, WHOLE // 2) if cropped else (600, 300)

    def close(self):
        self.files.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ----- Pesos -----

    def load(self):
        self.w, self.small = {}, {}
        for key, (_, _, shape, kind) in self.files.files.info.items():
            name = key.removeprefix("model.")
            if kind not in ("BF16", "F16", "F32") or name == "proj_out.weight":  # la salida es la misma matriz que la entrada
                continue
            data = self.files.floats(key)
            if name.endswith(".weight") and (len(shape) == 3 or (len(shape) == 2 and "embed" not in name)):
                if len(shape) == 3:  # una convolución es un producto con tres columnas seguidas
                    data = data.transpose(0, 2, 1).reshape(shape[0], -1)
                self.small[name[:-7]] = self.brief(data)[:2]
            else:
                self.w[name] = data
        words = self.w["decoder.embed_tokens.weight"]
        self.brief_words = self.brief(words[: self.stop + 1])

    def brief(self, data):
        """Un byte por peso: (enteros, escala de cada fila, error, norma)."""
        data = np.pad(data, ((0, 0), (0, -data.shape[1] % 32))) if data.shape[1] % 32 else data
        bits = np.ascontiguousarray(data, F).view(np.uint32)
        half = np.ascontiguousarray((bits + 0x7FFF + (bits >> 16 & 1)) >> 16, np.uint16)
        q, rest = np.empty(half.shape, np.int8), [np.empty(len(half), F) for _ in range(3)]
        if not self.lib.kibo_brief(half.ctypes.data, *half.shape, q.ctypes.data, *(a.ctypes.data for a in rest)):
            raise ValueError("El modelo tiene pesos dañados")
        return (q, *rest)

    # ----- Operaciones -----

    def products(self, x, *names):
        x = np.ascontiguousarray(x, F)
        parts, k = [self.small[n] for n in names], len(names)
        bias = [self.w.get(n + ".bias") for n in names]
        out = [np.empty((len(x), len(q)), F) for q, _ in parts]
        self.lib.kibo_slim(
            self.engine, x.ctypes.data, *x.shape, k, pointers([q.ctypes.data for q, _ in parts]), pointers([s.ctypes.data for _, s in parts]),
            pointers([b if b is None else b.ctypes.data for b in bias]), (ctypes.c_ssize_t * k)(*(len(q) for q, _ in parts)), pointers([y.ctypes.data for y in out]),
        )  # fmt: skip
        return out

    def product(self, x, name):
        return self.products(x, name)[0]

    def curve(self, x):
        self.lib.kibo_curve(self.engine, x.ctypes.data, x.size, 0)
        return x

    def norm(self, x, name):
        x, w, b = np.ascontiguousarray(x, F), self.w[name + ".weight"], self.w[name + ".bias"]
        out = np.empty_like(x)
        self.lib.kibo_even(self.engine, x.ctypes.data, *x.shape, w.ctypes.data, b.ctypes.data, 1e-5, out.ctypes.data)
        return out

    def feed(self, x, name):
        return x + self.product(self.curve(self.product(self.norm(x, name + "final_layer_norm"), name + "fc1")), name + "fc2")

    # ----- Escuchar -----

    def conv(self, x, name, stride):
        x = np.pad(x, ((1, 1), (0, 0)))
        n = len(x) - 2
        x = np.concatenate([x[i : n + i : stride] for i in range(3)], 1)
        return self.curve(self.product(np.pad(x, ((0, 0), (0, -x.shape[1] % 32))), name))

    def listen(self, sound):
        """[columnas, filtros] -> [columnas/2, ancho]"""
        x = self.conv(self.conv(sound, "encoder.conv1", 1), "encoder.conv2", 2)
        x = np.ascontiguousarray(x + self.w["encoder.embed_positions.weight"][: len(x)])
        for l in range(self.cfg["encoder_layers"]):
            p = f"encoder.layers.{l}."
            asks = np.ascontiguousarray(np.concatenate(self.products(self.norm(x, p + "self_attn_layer_norm"), *(f"{p}self_attn.{n}_proj" for n in "qkv")), 1))
            out = np.empty_like(x)
            self.lib.kibo_look(self.engine, asks.ctypes.data, 1, len(x), self.heads, self.each, 0, None, None, out.ctypes.data)
            x = self.feed(x + self.product(out, p + "self_attn.out_proj"), p)
        return self.norm(x, "encoder.layer_norm")

    def silence(self):
        """Lo que se oye cuando nadie habla, [1500, ancho]. Se calcula una vez por modelo y se guarda."""
        if self.hush is None:
            from . import tuning

            sign = zlib.crc32(self.w["encoder.layer_norm.weight"].tobytes() + self.w["encoder.conv1.bias"].tobytes())
            path, shape = tuning.place().parent / "voz" / f"silencio-{sign:08x}.npy", (WHOLE // 2, self.wide)
            try:
                self.hush = np.load(path).astype(F)
                if self.hush.shape != shape:
                    raise ValueError("de otro modelo")
            except (OSError, ValueError, EOFError):
                self.hush = self.listen(np.full((WHOLE, len(self.filters[0])), -0.75, F))
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, self.hush.astype(np.float16))
                except OSError:  # sin permiso o sin sitio: se vuelve a calcular la próxima vez
                    pass
        return self.hush

    def attend(self, audio):
        """Escucha un trozo y le pone silencio detrás."""
        columns = min(WHOLE, (max(self.least, math.ceil(len(audio) / HOP) + SPARE) + 1) // 2 * 2)
        heard = self.listen(spectrum(audio, self.filters, columns))
        return np.concatenate([heard, self.silence()[len(heard) : len(heard) + self.tail]])

    # ----- Escribir -----

    def glance(self, asks, keys, values, seen, room):
        """Atención de cada fila con su propia memoria."""
        n, step, seen = len(asks), asks.shape[1] * 4, np.asarray(seen, np.int64)
        out = np.empty_like(asks)
        rows = [pointers([a.ctypes.data + i * step for i in range(n)]) for a in (asks, out)]
        self.lib.kibo_glance(self.engine, n, rows[0], pointers(keys), pointers(values), seen.ctypes.data, self.heads, self.each, room, rows[1])
        return out

    def panels(self, count, room):
        """Memoria de claves, en tiras de 16 posiciones, y de valores: [trozo, cabeza, ...]"""
        return np.zeros((count, self.heads, room // 16, self.each, 16), F), np.zeros((count, self.heads, room, self.each), F)

    def write(self, heard, start, limits=None):
        """Los tokens de cada trozo y los trozos que entraron en bucle. Todos avanzan a la vez."""
        count, layers, h, d = len(heard), self.cfg["decoder_layers"], self.heads, self.each
        seen, everything = [len(x) for x in heard], np.concatenate(heard)
        room, own = -(-max(seen) // 16) * 16, 64
        across, past = [], [self.panels(count, own) for _ in range(layers)]
        for l in range(layers):
            keys, values = self.panels(count, room)
            k, v = self.products(everything, *(f"decoder.layers.{l}.encoder_attn.{n}_proj" for n in "kv"))
            at = 0
            for i, n in enumerate(seen):
                block = np.zeros((room, h, d), F)
                block[:n] = k[at : at + n].reshape(n, h, d)
                keys[i], values[i, :, :n] = block.reshape(-1, 16, h, d).transpose(2, 0, 3, 1), v[at : at + n].reshape(n, h, d).transpose(1, 0, 2)
                at += n
            across.append((keys, values))
        out, bad, live, pos = [[] for _ in heard], set(), list(range(count)), 0
        words, places, feed = self.w["decoder.embed_tokens.weight"], self.w["decoder.embed_positions.weight"], [start] * count
        while live and pos + len(feed[0]) <= min(ROOM, len(places)):
            n, b = len(feed[0]), len(live)
            if pos + n > own:
                past = [(np.concatenate([k, np.zeros_like(k)], 2), np.concatenate([v, np.zeros_like(v)], 2)) for k, v in past]
                own *= 2
            who = np.repeat(live, n)
            x = (words[np.array(feed)] + places[pos : pos + n]).reshape(b * n, -1)
            for l in range(layers):
                p = f"decoder.layers.{l}."
                asks, k, v = self.products(self.norm(x, p + "self_attn_layer_norm"), *(f"{p}self_attn.{a}_proj" for a in "qkv"))
                k, v, (keys, values) = k.reshape(b, n, h, d), v.reshape(b, n, h, d), past[l]
                for i in range(n):
                    keys[live, :, (pos + i) // 16, :, (pos + i) % 16], values[live, :, pos + i] = k[:, i], v[:, i]
                mine = [[a.ctypes.data + int(w) * a.strides[0] for w in who] for a in (keys, values)]
                x = x + self.product(self.glance(asks, *mine, [pos + 1 + i for _ in live for i in range(n)], own), p + "self_attn.out_proj")
                asks = self.product(self.norm(x, p + "encoder_attn_layer_norm"), p + "encoder_attn.q_proj")
                mine = [[a.ctypes.data + int(w) * a.strides[0] for w in who] for a in across[l]]
                x = self.feed(x + self.product(self.glance(asks, *mine, [seen[w] for w in who], room), p + "encoder_attn.out_proj"), p)
            tokens = self.choose(self.norm(x.reshape(b, n, -1)[:, -1], "decoder.layer_norm"), pos == 0)
            pos += n
            keep = [(i, t) for i, t in zip(live, tokens, strict=True) if t != self.stop]
            for i, t in keep:
                out[i].append(t)
                if loops(out[i]) or (limits and len(out[i]) > limits[i]):
                    bad.add(i)
            live, feed = [i for i, _ in keep if i not in bad], [[t] for i, t in keep if i not in bad]
        return out, bad

    def choose(self, x, first):
        """La palabra más probable de cada fila. El resumen descarta casi todas; las que pueden ganar se calculan enteras."""
        q, scale, error, norm = self.brief_words
        peak = np.maximum(np.abs(x).max(1), 1e-30) / 8191
        small, sums = np.ascontiguousarray(np.rint(x / peak[:, None]), np.int16), np.empty((len(x), len(q)), np.int32)
        self.lib.kibo_rank(self.engine, small.ctypes.data, len(x), q.ctypes.data, *q.shape, sums.ctypes.data)
        barred = [t for t in [*self.rules.get("suppress_tokens", []), *(self.rules.get("begin_suppress_tokens", [self.stop]) if first else [])] if 0 <= t < len(q)]
        words, out = self.w["decoder.embed_tokens.weight"], []
        for row, tiny, unit, total in zip(x, small, peak, sums, strict=True):
            size = float(np.linalg.norm(row))
            off = float(np.linalg.norm(row - tiny * unit)) + 1e-5 * size
            score, margin = total * (scale * unit), error * F(size + off) + norm * F(off)
            high, low = score + margin, score - margin
            high[barred] = low[barred] = -np.inf
            rivals = np.flatnonzero(high >= low.max())
            out.append(int(rivals[(words[rivals] @ row).argmax()]))
        return out

    # ----- De audio a texto -----

    @property
    def languages(self):
        return {k.strip("<|>"): v for k, v in self.rules.get("lang_to_id", {}).items()}

    def prompt(self, language):
        start, rules = [self.cfg["decoder_start_token_id"]], self.rules
        if self.languages:
            if language not in self.languages:
                raise ValueError(f"Whisper no conoce el idioma «{language}»")
            start += [self.languages[language], rules.get("task_to_id", {}).get("transcribe", 50359)]
        return [*start, rules.get("no_timestamps_token_id", 50363)]

    def guess(self, heard):
        """El idioma más probable de un trozo."""
        names = self.languages
        scores = self.after(heard, [self.cfg["decoder_start_token_id"]])
        return max(names, key=lambda n: scores[names[n]])

    def nobody(self, heard, language):
        """¿Es solo ruido? Con ruido, Whisper duda de que haya voz y cree oír noruego (nn), no el idioma del audio."""
        scores = self.after(heard, [self.cfg["decoder_start_token_id"]])
        chance = np.exp(scores - scores.max())
        doubt = float(chance[self.rules.get("no_timestamps_token_id", 50363) - 1] / chance.sum()) > NOBODY
        best = max(self.languages, key=lambda n: scores[self.languages[n]], default=None)
        if best is None:  # modelo de un solo idioma
            return doubt
        return best != language and (best == "nn" or (doubt and language is not None))

    def after(self, heard, tokens):
        """Las puntuaciones de todo el vocabulario tras ``tokens``."""
        kept = []
        choose, self.choose = self.choose, lambda x, first: kept.append(x) or [self.stop] * len(x)
        try:
            self.write([heard], tokens)
        finally:
            self.choose = choose
        return self.w["decoder.embed_tokens.weight"] @ kept[0][0]

    def decode(self, ids):
        if self.tokenizer is None:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        return self.tokenizer.decode(ids).strip()

    def transcribe(self, audio, language=None):
        """(idioma, [(inicio, fin, texto)]) de un audio a 16 kHz en FP32."""
        out = []
        for language, _, parts in self.hear(audio, language):  # noqa: B020 - el último es el detectado
            out += parts
        return language, out

    def hear(self, audio, language=None):
        """Como ``transcribe``, según va: (idioma, segundos ya oídos, [(inicio, fin, texto)])."""
        audio = np.ascontiguousarray(audio, F)
        pieces = cut(audio)
        if language and self.languages and language not in self.languages:
            raise ValueError(f"Whisper no conoce el idioma «{language}»")
        for i in range(0, len(pieces), TOGETHER):
            until, group, heard = pieces[min(i + TOGETHER, len(pieces)) - 1][1] / RATE, [], []
            for a, b, loud in pieces[i : i + TOGETHER]:
                group.append((a, b, amplified(audio[a:b], loud)))
                heard.append(self.attend(group[-1][2]))
            faint = [k for k, piece in enumerate(pieces[i : i + TOGETHER]) if piece[2] <= QUIET]
            if faint:
                clear = [x for k, x in enumerate(heard) if k not in faint]
                likely = language or (self.guess(max(clear, key=len)) if clear and self.languages else None)
                empty = {k for k in faint if self.nobody(heard[k], likely)}
                group, heard = ([x for k, x in enumerate(row) if k not in empty] for row in (group, heard))
            if not group:
                yield language, until, []
                continue
            long = [math.ceil((b - a) / HOP) for a, b, _ in group]
            if language is None and self.languages:
                language = self.guess(max(heard, key=len))
            start = self.prompt(language)
            ids, bad = self.write(heard, start, [20 + n * 0.12 for n in long])
            short = {j for j, t in enumerate(ids) if long[j] > 600 and len(t) * 200 < long[j]}  # menos de una palabra cada 2 s
            if bad or short:  # recortado no salió bien: como lo haría el Whisper original
                again = sorted(bad | short)
                whole = [self.listen(spectrum(group[j][2], self.filters, WHOLE)) for j in again]
                fixed, wrong = self.write(whole, start, [20 + long[j] * 0.12 for j in again])
                for k, j in enumerate(again):
                    if j in bad or (k not in wrong and len(fixed[k]) > len(ids[j])):
                        ids[j] = fixed[k]
            yield language, until, [(a / RATE, b / RATE, text) for (a, b, _), t in zip(group, ids, strict=True) if (text := self.decode(t))]


def load_wav(path):
    """Un WAV de cualquier frecuencia, en un canal a 16 kHz."""
    import wave

    with wave.open(str(path), "rb") as f:
        rate, channels, wide, raw = f.getframerate(), f.getnchannels(), f.getsampwidth(), f.readframes(f.getnframes())
    if wide != 2:
        raise ValueError("Solo se admiten WAV de 16 bits")
    x = np.frombuffer(raw, "<i2").astype(F).reshape(-1, channels).mean(1) / 32768
    if rate == RATE or not len(x):
        return x
    if rate > RATE:  # media móvil: evita que lo agudo se convierta en ruido
        k = max(1, round(rate / RATE))
        x = np.convolve(x, np.ones(k, F) / k, "same")
    return np.interp(np.arange(int(len(x) * RATE / rate)) * rate / RATE, np.arange(len(x)), x).astype(F)


def main(argv=None):
    from .sonido import listener

    p = argparse.ArgumentParser(prog="kiboengine voz", description="Pasa a texto un audio")
    p.add_argument("modelo", type=Path)
    p.add_argument("audio", type=Path, help="WAV de 16 bits")
    p.add_argument("--idioma", help="es, en, pt… Sin él, se detecta")
    p.add_argument("--hilos", type=int)
    p.add_argument("--tiempos", action="store_true", help="con el minuto de cada fragmento")
    a = p.parse_args(argv)
    try:
        audio, t = load_wav(a.audio), time.perf_counter()
        with listener(a.modelo, a.hilos) as m:
            ready = time.perf_counter()
            language, parts = m.transcribe(audio, a.idioma)
            end = time.perf_counter()
    except (ValueError, OSError, EOFError) as exc:
        p.error(str(exc))
    for start, _, text in parts:
        print(f"[{int(start) // 60:02}:{int(start) % 60:02}] {text}" if a.tiempos else text)
    long = len(audio) / RATE
    print(f"\nIdioma {language or 'sin indicar'}. {long:.1f} s de audio en {end - ready:.2f} s ({long / max(end - ready, 1e-9):.0f} veces más rápido que hablar). Abrir el modelo, {ready - t:.2f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
