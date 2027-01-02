"""Voz a texto y texto a voz con modelos de muchas familias, en formato ONNX.

Whisper tiene núcleo propio (``voz.py``). Los demás los calcula sherpa-onnx, como llama.cpp hace con los textos.
KiboEngine reconoce la familia por lo que el archivo lleva dentro, corta y amplifica el audio, prepara el texto y,
en español, lo convierte en sonidos con sus propias reglas.

    python -m kiboengine hablar MODELO "Hola, ¿qué tal?" --salida hola.wav
    python -m kiboengine voz MODELO audio.wav
"""

import argparse
import functools
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import wave
import zipfile
from pathlib import Path

import numpy as np

from . import fonetica

F = np.float32
VERSION = "2.0.4"
MISSING = f"Falta el motor de audio. Instálalo con: pip install sherpa-onnx=={VERSION}"
# Lo que se descarga en Windows la primera vez, desde PyPI, con la huella que debe tener.
BUILDS = {  # según la versión de Python
    "310": "31ec191f6ef8a44005a98dff8cbfab2868f66a453a84c1ef0fd68f49a9c8b30e",
    "311": "1c2299520ce51c73f6e3a3911837645dd43fd66cb2e13dbb2d4e4f90248861f4",
    "312": "ede4c032ce527c953138c226e91228ed987c790987b7ac8c11b37da37ef66779",
    "313": "b2ebde323122c5fc999fc12c86c928366345821b919055b6b46e5d172fea17c8",
}
TAG = "{}{}".format(*sys.version_info[:2])
WHEELS = {
    "sherpa-onnx": (f"sherpa_onnx-{VERSION}-cp{TAG}-cp{TAG}-win_amd64.whl", BUILDS.get(TAG)),
    "sherpa-onnx-core": ("sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl", "c4ae7a06bedc35b52f1278c2dbddd5d33758ae0573a11357bcf87577c8502574"),
}
TONGUES = dict(ar="Árabe", bg="Búlgaro", ca="Catalán", cs="Checo", da="Danés", de="Alemán", el="Griego", en="Inglés", es="Español", et="Estonio", fi="Finés", fr="Francés", hi="Hindi", hr="Croata", hu="Húngaro", id="Indonesio", it="Italiano", ja="Japonés", ko="Coreano", lt="Lituano", lv="Letón", nl="Neerlandés", pl="Polaco", pt="Portugués", ro="Rumano", ru="Ruso", sk="Eslovaco", sl="Esloveno", sv="Sueco", tr="Turco", uk="Ucraniano", vi="Vietnamita", zh="Chino")  # fmt: skip
KOKORO = dict(a="en-us", b="en-gb", e="es-419", f="fr", h="hi", i="it", j="ja", p="pt-br", z="zh")
SUPERTONIC = "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi".split()
LONG = 260  # letras de una frase, como mucho


# ----- Qué hay en una carpeta -----


def facts(f):
    """Lo que un archivo ONNX dice de sí mismo, sin leer sus pesos."""

    def number(g):
        n = shift = 0
        while b := g.read(1):
            n |= (b[0] & 127) << shift
            shift += 7
            if b[0] < 128:
                return n
        raise EOFError

    if isinstance(f, (str, Path)):
        with open(f, "rb") as opened:
            return facts(opened)
    out = {}
    while True:
        try:
            key = number(f)
        except EOFError:
            return out
        if key & 7 == 0:
            number(f)
        elif key & 7 in (1, 5):
            f.seek(8 if key & 7 == 1 else 4, 1)
        elif key & 7 == 2:
            size = number(f)
            if key >> 3 != 14:
                f.seek(size, 1)
                continue
            g, pair = io.BytesIO(f.read(size)), {}
            while g.tell() < size:
                part = number(g)
                pair[part >> 3] = g.read(number(g)).decode("utf-8", "replace")
            out[pair.get(1, "")] = pair.get(2, "")
        else:
            raise ValueError("No es un archivo ONNX válido")


def stamped(values):
    """Esos mismos datos, listos para añadir al final de un ONNX."""

    def number(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])

    def field(k, data):
        return number(k << 3 | 2) + number(len(data)) + data

    return b"".join(field(14, field(1, k.encode()) + field(2, str(v).encode())) for k, v in values.items())


SINGLE = (  # voz a texto en un solo archivo: lo que dice su ficha y la familia
    (r"sense_?voice", "sense_voice"), (r"paraformer", "paraformer"), (r"^EncDec.*CTC|^nemo.*ctc", "nemo_ctc"), (r"zipformer.*ctc", "zipformer_ctc"), (r"wenet", "wenet_ctc"),
    (r"telespeech", "telespeech_ctc"), (r"dolphin", "dolphin_ctc"), (r"omnilingual", "omnilingual_asr_ctc"), (r"medasr", "medasr_ctc"), (r"w2v|wav2vec", "w2v_bert_ctc"), (r"fire-?_?red", "fire_red_asr_ctc"), (r"tdnn", "tdnn_ctc"),
)  # fmt: skip
NOT_YET = "No reconozco la familia de este modelo de audio. Se admiten Whisper en SafeTensors, las voces de Piper y los modelos ONNX preparados para sherpa-onnx"


def study(names, read):
    """Qué es un conjunto de archivos: {way: oido | habla, family, files, …}. ``read(nombre)`` da su ficha ONNX."""
    nets = sorted((n for n in names if n.lower().endswith((".onnx", ".ort"))), key=lambda n: ("int8" not in n.lower(), n))
    others = {n.lower(): n for n in names}

    def net(pattern):
        return next((n for n in nets if re.search(pattern, n.lower())), None)

    def side(*options):
        return next((others[o] for o in options if o in others), None)

    def made(way, family, **files):
        lost = [k for k, v in files.items() if v is None]
        if lost:
            raise ValueError(f"A este modelo de audio le faltan archivos: {', '.join(lost)}")
        return dict(way=way, family=family, files=files)

    tokens = side("tokens.txt") or next((n for n in names if n.lower().endswith("tokens.txt")), None)
    if not nets:
        raise ValueError(NOT_YET)
    # Texto a voz
    if net(r"lm_main") and net(r"lm_flow"):
        return {**made("habla", "pocket", lm_main=net("lm_main"), lm_flow=net("lm_flow"), encoder=net("encoder"), decoder=net("decoder"), text_conditioner=net("text_conditioner"), vocab_json=side("vocab.json"), token_scores_json=side("token_scores.json")), "sample": True, "tongues": ["en"]}
    if net("vector_estimator"):
        files = {k: net(k) for k in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")}
        out = made("habla", "supertonic", **files, tts_json=side("tts.json"), unicode_indexer=side("unicode_indexer.bin"), voice_style=side("voice.bin"))
        return {**out, "tongues": SUPERTONIC, "voices": [dict(id=i, name=f"Voz {i + 1}") for i in range(10)]}
    # Voz a texto en varias piezas
    if net("conv_frontend"):
        return made("oido", "qwen3_asr", conv_frontend=net("conv_frontend"), encoder=net("encoder"), decoder=net("decoder"), tokenizer="tokenizer" if any(n.startswith("tokenizer/") for n in names) else None)
    if net("uncached"):
        return made("oido", "moonshine", preprocessor=net("preprocess"), encoder=net("encode"), uncached_decoder=net("uncached"), cached_decoder=net(r"(^|[^n])cached"), tokens=tokens)
    if net("decoder_model_merged"):
        return made("oido", "moonshine_v2", encoder=net("encoder_model"), decoder=net("decoder_model_merged"), tokens=tokens)
    if net("encoder_adaptor") and net("llm"):
        return made("oido", "funasr_nano", encoder_adaptor=net("encoder_adaptor"), llm=net("llm"), embedding=net("embedding"), tokenizer=next((n.split("/")[0] for n in names if n.lower().endswith("/tokenizer.json")), None))
    first, second = net("encoder"), net("decoder")
    if first and second:
        said = read(first)
        kind = said.get("model_type", "")
        if "zipvoice" in said.get("comment", "").lower():
            raise ValueError("ZipVoice todavía no se admite: usa Supertonic, Kokoro o una voz de Piper")
        if "decode_chunk_len" in said or "streaming" in said.get("comment", "").replace("non-streaming", ""):
            raise ValueError("Es un modelo para escuchar en directo, y KiboEngine todavía no los usa. Busca su versión para archivos («offline»)")
        if net("joiner"):
            return {**made("oido", "transducer", encoder=first, decoder=second, joiner=net("joiner"), tokens=tokens), "options": dict(model_type="nemo_transducer") if kind.startswith("EncDec") else {}}
        for pattern, family in ((r"^whisper", "whisper"), (r"^EncDecMultiTask", "nemo_canary"), (r"cohere", "cohere_transcribe"), (r"fire-?_?red", "fire_red_asr")):
            if re.search(pattern, kind, re.IGNORECASE):
                return made("oido", family, encoder=first, decoder=second, tokens=tokens)
        raise ValueError(NOT_YET)
    # En un solo archivo
    main = next((n for n in nets if not re.search(r"vocos|hifigan|vocoder", n.lower())), nets[0])
    said, paper = read(main), side(f"{main}.json".lower())
    kind = said.get("model_type", "")
    if kind in ("kokoro", "kitten-tts"):
        people = [n.strip() for n in said.get("speaker_names", "").split(",") if n.strip()] or [str(i) for i in range(int(said.get("n_speakers", 1)))]
        voices = [dict(id=i, name=person(n) if kind == "kokoro" else n, **(dict(tongue=KOKORO.get(n[:1], "en-us")) if kind == "kokoro" else {})) for i, n in enumerate(people)]
        words = [n for n in names if re.fullmatch(r"lexicon-(us-en|zh)\.txt", n)]
        return {**made("habla", kind.split("-")[0], model=main, voices=side("voices.bin"), tokens=tokens), "voices": voices, "phonemes": said.get("voice", "en-us"), "lexicon": sorted(words)}
    if kind.startswith("matcha"):
        return {**made("habla", "matcha", acoustic_model=main, vocoder=net(r"vocos|hifigan|vocoder"), tokens=tokens), "phonemes": said.get("voice", "en-us")}
    if kind == "vits" or paper:
        out = made("habla", "vits", model=main)
        if kind == "vits" and (tokens or not paper):
            out = made("habla", "vits", model=main, tokens=tokens)
            lex = side("lexicon.txt")
            out.update(phonemes=said.get("voice") if said.get("comment") == "piper" or not lex else None, lexicon=[lex] if lex else [], people=int(said.get("n_speakers", 1)))
        else:
            out["paper"] = paper
        return out
    for pattern, family in SINGLE:
        if re.search(pattern, kind, re.IGNORECASE):
            return made("oido", family, model=main, tokens=tokens)
    raise ValueError(NOT_YET)


def person(name):
    """«ef_dora» → «Dora»."""
    return re.sub(r"^[a-z]{2}_", "", name).capitalize()


def tongue_name(code):
    return TONGUES.get((code or "").split("-")[0].lower(), code or "")


def inspect(root):
    """La ficha de una carpeta con un modelo de audio en ONNX."""
    root = Path(root)
    names = [p.relative_to(root).as_posix() for p in [*root.glob("*"), *root.glob("*/*")] if p.is_file() and ".cache" not in p.parts]
    out = study(names, lambda n: facts(root / n))
    if out["family"] == "vits":
        if paper := out.get("paper"):
            data = json.loads((root / paper).read_text(encoding="utf-8"))
            if data.get("phoneme_type", "espeak") not in ("espeak", "phonemes") or "phoneme_id_map" not in data:
                raise ValueError("Esta voz de Piper usa un alfabeto que KiboEngine todavía no conoce")
            out.update(phonemes=data["espeak"]["voice"], people=data.get("num_speakers", 1))
        extra = next((root / n for n in names if n.endswith(".onnx.json")), None)
        named = json.loads(extra.read_text(encoding="utf-8")).get("speaker_id_map") or {} if extra else {}
        called = {v: k for k, v in named.items()}
        out["voices"] = [dict(id=i, name=called.get(i) or ("Voz única" if out["people"] == 1 else f"Voz {i + 1}")) for i in range(out["people"])]
    out.setdefault("voices", [dict(id=0, name="Voz única")] if out["way"] == "habla" else [])
    if out["way"] == "habla" and "tongues" not in out:
        out["tongues"] = list(dict.fromkeys(v.get("tongue") or out.get("phonemes") or "" for v in out["voices"]))
    out["gb"] = sum((root / n).stat().st_size for n in names) / 1e9
    return out


def card(root):
    """Lo que la aplicación necesita saber del modelo."""
    what = inspect(root)
    plan = dict(mode=what["way"], engine="sonido", family=what["family"], total_gb=round(what["gb"], 2))
    if what["way"] == "oido":
        return dict(plan, reason="Pasa la voz a texto con sherpa-onnx")
    return dict(plan, reason="Lee un texto en voz alta", voices=what["voices"], tongues=[dict(id=t, name=tongue_name(t)) for t in what["tongues"]], sample=bool(what.get("sample")))


# ----- El motor -----


def home():
    return Path(os.environ.get("KIBO_DATOS") or Path.home() / ".kiboengine")


def engine(tell=None):
    """sherpa-onnx: el instalado, o el que KiboEngine descarga una vez en Windows."""
    place = home() / f"sherpa-onnx-{VERSION}-{TAG}"
    if (place / "sherpa_onnx").is_dir() and str(place) not in sys.path:
        sys.path.insert(0, str(place))
    try:
        import sherpa_onnx
    except ImportError as exc:
        if place.is_dir():
            raise ValueError(f"El motor de audio no se pudo abrir: {exc}. Borra la carpeta {place} y prueba otra vez") from exc
        if sys.platform != "win32" or platform.machine() != "AMD64" or TAG not in BUILDS:
            raise ValueError(MISSING) from exc
        if tell:
            tell("Descargando el motor de audio, 21 MB. Solo esta vez")
        fetch(place)
        return engine()
    return sherpa_onnx


def fetch(place):
    """Descarga el motor de PyPI y comprueba que es exactamente el que se probó."""
    from urllib.request import urlopen

    half = place.with_name(f"{place.name}-{os.getpid()}")
    shutil.rmtree(half, ignore_errors=True)
    try:
        for package, (name, print_) in WHEELS.items():
            with urlopen(f"https://pypi.org/pypi/{package}/{VERSION}/json", timeout=60) as f:
                url = next(u["url"] for u in json.load(f)["urls"] if u["filename"] == name)
            with urlopen(url, timeout=120) as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != print_:
                raise ValueError("El motor de audio descargado no es el esperado. No se ha instalado")
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                z.extractall(half, [n for n in z.namelist() if ".data/" not in n and not n.endswith(".lib")])
        half.rename(place)
    except (OSError, StopIteration) as exc:
        raise ValueError("No se pudo descargar el motor de audio. Hace falta internet la primera vez") from exc
    finally:
        shutil.rmtree(half, ignore_errors=True)


def cores():
    try:
        import psutil

        return max(1, min(8, psutil.cpu_count(logical=False) or 1))
    except ImportError:
        return max(1, min(8, (os.cpu_count() or 2) // 2))


# ----- Voz a texto -----


class Listener:
    """Un modelo que escucha. Se usa igual que ``voz.Whisper``."""

    def __init__(self, root, threads=None, tell=None):
        self.root, self.threads, self.what = Path(root), threads or cores(), inspect(root)
        if self.what["way"] != "oido":
            raise ValueError("Este modelo habla, pero no escucha. Para pasar voz a texto elige otro")
        self.lib, self.model, self.tongue = engine(tell), None, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.model = None

    def silence(self):
        """Whisper lo prepara aparte. Aquí basta con abrir el modelo."""
        self.open(None)

    def open(self, language):
        family, options = self.what["family"], dict(self.what.get("options") or {})
        if family == "nemo_canary":
            options.update(src_lang=language or "es", tgt_lang=language or "es")
        elif family in ("whisper", "cohere_transcribe"):
            options.update(language=language or ("" if family == "whisper" else "es"))
        elif family == "sense_voice":
            options.update(language=language if language in ("zh", "en", "ja", "ko", "yue") else "", use_itn=True)
        wanted = json.dumps(options, sort_keys=True)
        if self.model is None or self.tongue != wanted:
            self.model = None
            files = {k: str(self.root / v) for k, v in self.what["files"].items()}
            if family == "paraformer":
                files["paraformer"] = files.pop("model")
            try:
                self.model = getattr(self.lib.OfflineRecognizer, f"from_{family}")(**files, **options, num_threads=self.threads)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"No se pudo abrir el modelo de voz: {exc}") from exc
            self.tongue = wanted

    def transcribe(self, audio, language=None):
        out = []
        for language, _, parts in self.hear(audio, language):  # noqa: B020
            out += parts
        return language, out

    def hear(self, audio, language=None):
        """Según va: (idioma, segundos ya oídos, [(inicio, fin, texto)])."""
        from .voz import RATE, amplified, cut

        self.open(language)
        for a, b, loud in cut(np.ascontiguousarray(audio, F)):
            stream = self.model.create_stream()
            stream.accept_waveform(RATE, amplified(audio[a:b], loud))
            self.model.decode_stream(stream)
            text = re.sub(r"<\|[^|]*\|>", "", stream.result.text).strip()
            yield language, b / RATE, [(a / RATE, b / RATE, text)] if re.search(r"\w", text) else []


def listener(root, threads=None, tell=None):
    """El que escucha con este modelo: el núcleo propio si es Whisper en SafeTensors, o sherpa-onnx."""
    from .voz import Whisper

    return Whisper(root, threads) if (Path(root) / "model.safetensors").exists() else Listener(root, threads, tell)


# ----- Texto a voz -----


def clean(text):
    """El texto que se lee, sin las marcas de formato con las que escriben los modelos."""
    text = re.sub(r"```.*?(?:```|$)", "\n", text, flags=re.DOTALL)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^[ \t]*\|?[ \t:|-]*-{3,}[ \t:|-]*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*(?:#{1,6}|>|[-*+•])\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*\|(.*)\|[ \t]*$", lambda m: ", ".join(c.strip() for c in m[1].split("|") if c.strip()) + ".", text, flags=re.MULTILINE)
    text = re.sub(r"[*`~]+|(?<!\w)_+|_+(?!\w)", "", text)
    text = re.sub("[\U0001f000-\U0001ffff\u2600-\u27bf\u200d\ufe0f]", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def sentences(text):
    """[(frase, ¿termina párrafo?)]. Las muy largas se parten por una coma o un espacio."""
    out = []
    for paragraph in re.split(r"\n+", text):
        parts = [p.strip() for p in re.split(r"(?<=[.!?…。！？])\s+", paragraph) if re.search(r"\w", p)]
        short = []
        for p in parts:
            while len(p) > LONG:
                at = max((p.rfind(c, 40, LONG) for c in (";", ":", ",")), default=-1)
                at = at if at > 0 else p.rfind(" ", 40, LONG)
                at = at if at > 0 else LONG
                short.append(p[: at + 1].strip())
                p = p[at + 1 :].strip()
            if re.search(r"\w", p):
                short.append(p)
        out += [(p, k == len(short) - 1) for k, p in enumerate(short)]
    return out


@functools.lru_cache(1)
def speller():
    """eSpeak NG, si el usuario lo tiene. Solo hace falta para voces que no hablan español."""
    for p in (shutil.which("espeak-ng"), *(Path(os.environ.get(v, "")) / "eSpeak NG" / "espeak-ng.exe" for v in ("ProgramFiles", "ProgramFiles(x86)"))):
        if p and Path(p).is_file():
            return str(p)


def phonemes(text, tongue):
    """Los sonidos de una frase, en números Unicode."""
    if tongue.split("-")[0] == "es":
        said = " ".join(fonetica.ipa(text, lisp=tongue == "es"))
    else:
        if not speller():
            raise ValueError(f"Esta voz habla {tongue_name(tongue).lower()}. Para ese idioma hace falta el programa gratuito eSpeak NG. En español no hace falta nada más")
        said = []
        for part in re.findall(r"[^.,;:!?]+[.,;:!?]*", text):
            flags = dict(creationflags=0x08000000) if sys.platform == "win32" else {}
            done = subprocess.run([speller(), "-q", "--ipa", "-v", tongue, "--stdin"], input=part, capture_output=True, encoding="utf-8", timeout=30, check=False, **flags)
            sound = re.sub(r"\([a-z-]+\)|[\u200d_]", "", " ".join(done.stdout.split()))
            tail = re.search(r"[.,;:!?]+\s*$", part)
            if sound:
                said.append(sound + (tail[0].strip()[0] if tail else ""))
        said = " ".join(said)
    return [ord(c) for c in said]


def prepared(root, what):
    """Una voz tal como la publica Piper no lleva su ficha dentro. Se guarda una copia que sí."""
    data = json.loads((root / what["paper"]).read_text(encoding="utf-8"))
    source = root / what["files"]["model"]
    mark = hashlib.sha256(f"{source.resolve()}|{source.stat().st_size}|{source.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    place = home() / "voces" / mark
    if not (place / "tokens.txt").exists():
        place.mkdir(parents=True, exist_ok=True)
        half = place / "model.half"
        shutil.copyfile(source, half)
        with half.open("ab") as f:
            f.write(stamped(dict(model_type="vits", comment="piper", language=data.get("language", {}).get("name_english", ""), voice=data["espeak"]["voice"], has_espeak=1, n_speakers=data.get("num_speakers", 1), sample_rate=data["audio"]["sample_rate"])))
        half.replace(place / "model.onnx")
        lines = "".join(f"{sign} {ids[0]}\n" for sign, ids in data["phoneme_id_map"].items() if sign != "\n")
        (place / "tokens.txt").write_text(lines, encoding="utf-8", newline="\n")
    return dict(model=str(place / "model.onnx"), tokens=str(place / "tokens.txt"))


class Speaker:
    """Un modelo que habla.

    with Speaker(carpeta) as voz:
        voz.save("Hola", "hola.wav")
    """

    def __init__(self, root, threads=None, tell=None):
        self.root, self.what = Path(root), inspect(root)
        if self.what["way"] != "habla":
            raise ValueError("Este modelo escucha, pero no habla. Para leer un texto en voz alta elige otro")
        s, family, w = engine(tell), self.what["family"], self.what
        self.lib, self.voices, self.tongues = s, w["voices"], w["tongues"]
        files = prepared(self.root, w) if w.get("paper") else {k: str(self.root / v) for k, v in w["files"].items()}
        if w.get("lexicon") and family in ("kokoro", "vits"):
            files["lexicon"] = ",".join(str(self.root / n) for n in w["lexicon"])
        part = getattr(s, f"OfflineTts{family.capitalize()}ModelConfig")()
        for k, v in files.items():
            setattr(part, k, v)
        model = s.OfflineTtsModelConfig()
        setattr(model, family, part)
        model.num_threads = threads or cores()
        config = s.OfflineTtsConfig(model=model, max_num_sentences=1)
        try:
            if not config.validate():
                raise ValueError("faltan archivos o no son los esperados")
            self.model = s.OfflineTts(config)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"No se pudo abrir la voz: {exc}") from exc
        self.rate = self.model.sample_rate

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.model = None

    def usual(self, language=None):
        """La primera voz que habla ese idioma."""
        wanted = (language or "es").split("-")[0]
        return next((v["id"] for v in self.voices if (v.get("tongue") or "").split("-")[0] == wanted), 0)

    def say(self, text, voice=None, speed=1.0, language=None, sample=None):
        """Va dando (sonido en FP32, parte ya leída de 0 a 1). ``sample`` es (audio, frecuencia) de la voz que se imita."""
        pieces = sentences(clean(text))
        if not pieces:
            raise ValueError("No hay nada que leer")
        if self.what.get("sample") and sample is None:
            raise ValueError("Este modelo necesita una muestra de la voz: unos segundos de alguien hablando")
        voice = self.usual(language) if voice is None else int(voice)
        if voice not in {v["id"] for v in self.voices}:
            raise ValueError("Esa voz no existe en este modelo")
        if not 0.5 <= float(speed) <= 2:
            raise ValueError("La velocidad va de 0,5 a 2")
        tongue = next(v for v in self.voices if v["id"] == voice).get("tongue") or self.what.get("phonemes")
        if self.what["family"] == "supertonic":
            language = (language or "es").split("-")[0]
            if language not in self.tongues:
                raise ValueError(f"Este modelo no habla {tongue_name(language).lower()}")
        total, done = sum(len(p) for p, _ in pieces), 0
        for phrase, last in pieces:
            g = self.lib.GenerationConfig()
            g.sid, g.speed = voice, float(speed)
            if sample is not None:
                g.reference_audio, g.reference_sample_rate = np.asarray(sample[0], F).tolist(), int(sample[1])
            told = phrase
            if self.what["family"] == "supertonic":
                g.extra, g.num_steps = dict(lang=language), 8
                told = fonetica.words(phrase) if language == "es" else phrase
            elif tongue and not (self.what.get("lexicon") and tongue.startswith(("en", "zh")) and not speller()):
                if not (sound := phonemes(phrase, tongue)):
                    continue
                g.phoneme_codepoints = [sound]
            got = self.model.generate(told, g)
            done += len(phrase)
            sound = np.array(got.samples, F)
            if len(sound):
                yield np.concatenate([sound, np.zeros(int(self.rate * (0.35 if last else 0.12)), F)]), done / total

    def save(self, text, path, **options):
        """Guarda el texto leído en un WAV y devuelve sus segundos."""
        parts = [p for p, _ in self.say(text, **options)]
        if not parts:
            raise ValueError("El modelo no dijo nada con ese texto")
        sound = np.concatenate(parts)
        write_wav(path, sound, self.rate)
        return len(sound) / self.rate


def integers(sound):
    return (np.clip(sound, -1, 1) * 32767).astype("<i2")


def write_wav(path, sound, rate):
    with wave.open(path if hasattr(path, "write") else str(path), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes(integers(sound).tobytes())


def main(argv=None):
    from .voz import RATE, load_wav

    p = argparse.ArgumentParser(prog="kiboengine hablar", description="Lee un texto en voz alta y lo guarda en un WAV")
    p.add_argument("modelo", type=Path)
    p.add_argument("texto", nargs="?", help="Lo que se lee. Sin él, se toma de la entrada estándar")
    p.add_argument("--archivo", type=Path, help="Un archivo de texto")
    p.add_argument("--salida", type=Path, default=Path("voz.wav"))
    p.add_argument("--voz", type=int, help="Número de la voz")
    p.add_argument("--voces", action="store_true", help="Solo enseña las voces del modelo")
    p.add_argument("--idioma", help="es, en, pt…")
    p.add_argument("--velocidad", type=float, default=1.0)
    p.add_argument("--muestra", type=Path, help="WAV con la voz que se imita, en los modelos que lo permiten. Usa solo voces con permiso de su dueño")
    p.add_argument("--hilos", type=int)
    a = p.parse_args(argv)
    try:
        if a.voces:
            for v in inspect(a.modelo)["voices"]:
                print(v["id"], v["name"], tongue_name(v.get("tongue")))
            return
        text = a.archivo.read_text(encoding="utf-8") if a.archivo else a.texto or sys.stdin.read()
        sample = (load_wav(a.muestra), RATE) if a.muestra else None
        with Speaker(a.modelo, a.hilos, tell=lambda t: print(t, file=sys.stderr)) as s:
            t = time.perf_counter()
            long = s.save(text, a.salida, voice=a.voz, speed=a.velocidad, language=a.idioma, sample=sample)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(f"{a.salida}: {long:.1f} s de voz en {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
