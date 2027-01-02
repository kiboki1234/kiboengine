"""Modelos de audio de otras familias: reconocerlos, prepararles el texto y usarlos desde la aplicación."""

import base64
import io
import json
import sys
import types

import numpy as np
import pytest

from kiboengine import sonido
from kiboengine.run import inspect


def net(path, **said):
    """Lo mínimo para parecer un ONNX: un campo cualquiera y su ficha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x08\x09" + b"\x3a\x03abc" + sonido.stamped(said))


def test_the_card_inside_an_onnx_is_read_and_written(tmp_path):
    net(tmp_path / "a.onnx", model_type="vits", comment="ñ" * 200)
    assert sonido.facts(tmp_path / "a.onnx") == dict(model_type="vits", comment="ñ" * 200)


CASES = [  # archivos, ficha del principal, qué es
    (["model.int8.onnx", "model.onnx", "tokens.txt"], dict(model_type="sense_voice_ctc"), ("oido", "sense_voice")),
    (["model.onnx", "tokens.txt"], dict(model_type="EncDecHybridRNNTCTCBPEModel"), ("oido", "nemo_ctc")),
    (["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"], dict(model_type="EncDecRNNTBPEModel"), ("oido", "transducer")),
    (["encoder.onnx", "decoder.onnx", "tokens.txt"], dict(model_type="EncDecMultiTaskModel"), ("oido", "nemo_canary")),
    (["tiny-encoder.onnx", "tiny-decoder.onnx", "tiny-tokens.txt"], dict(model_type="whisper-tiny"), ("oido", "whisper")),
    (["preprocess.onnx", "encode.onnx", "uncached_decode.onnx", "cached_decode.onnx", "tokens.txt"], {}, ("oido", "moonshine")),
    (["encoder_model.ort", "decoder_model_merged.ort", "tokens.txt"], {}, ("oido", "moonshine_v2")),
    (["conv_frontend.onnx", "encoder.onnx", "decoder.onnx", "tokenizer/vocab.json"], {}, ("oido", "qwen3_asr")),
    (["model.onnx", "voices.bin", "tokens.txt"], dict(model_type="kokoro", speaker_names="af_bella,ef_dora", voice="en-us"), ("habla", "kokoro")),
    (["model.onnx", "voices.bin", "tokens.txt"], dict(model_type="kitten-tts", n_speakers=8, voice="en-us"), ("habla", "kitten")),
    (["model-steps-3.onnx", "vocos-22khz.onnx", "tokens.txt"], dict(model_type="matcha-tts", voice="en-us"), ("habla", "matcha")),
    (["es.onnx", "tokens.txt"], dict(model_type="vits", comment="piper", voice="es", n_speakers=2), ("habla", "vits")),
    (["lm_main.onnx", "lm_flow.onnx", "encoder.onnx", "decoder.onnx", "text_conditioner.onnx", "vocab.json", "token_scores.json"], {}, ("habla", "pocket")),
    (["duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx", "tts.json", "unicode_indexer.bin", "voice.bin"], {}, ("habla", "supertonic")),
]


@pytest.mark.parametrize("files, said, expected", CASES, ids=[c[2][1] for c in CASES])
def test_each_family_is_told_by_what_it_carries(tmp_path, files, said, expected):
    for name in files:
        net(tmp_path / name, **said) if name.endswith((".onnx", ".ort")) else ((tmp_path / name).parent.mkdir(exist_ok=True), (tmp_path / name).write_text("{}"))
    what = sonido.inspect(tmp_path)
    assert (what["way"], what["family"]) == expected and all((tmp_path / f).exists() for f in what["files"].values())
    plan = inspect(tmp_path)
    assert plan["mode"] == expected[0] and plan["engine"] == "sonido" and (expected[0] == "oido" or plan["voices"])
    if expected[1] == "sense_voice":
        assert what["files"]["model"] == "model.int8.onnx"
    if expected[1] == "transducer":
        assert what["options"] == dict(model_type="nemo_transducer")
    if expected[1] == "kokoro":
        assert [(v["name"], v["tongue"]) for v in plan["voices"]] == [("Bella", "en-us"), ("Dora", "es-419")]


def test_what_cannot_run_says_why(tmp_path):
    for name, files, said, why in (
        ("raro", ["model.onnx"], dict(model_type="otro"), "No reconozco"), ("directo", ["encoder.onnx", "decoder.onnx", "joiner.onnx"], dict(model_type="zipformer2", decode_chunk_len=32), "en directo"),
        ("roto", ["model.onnx"], dict(model_type="paraformer"), "faltan archivos: tokens"), ("zip", ["encoder.onnx", "decoder.onnx"], dict(comment="ZipVoice text encoder"), "ZipVoice"),
    ):  # fmt: skip
        for f in files:
            net(tmp_path / name / f, **said)
        with pytest.raises(ValueError, match=why):
            inspect(tmp_path / name)


def test_markdown_is_not_read_aloud():
    text = "## Plan\n\n- **Uno**: ver [la web](http://a.b)\n- `dos` 🎉\n\n```py\nx = 1\n```\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert sonido.clean(text).split() == "Plan Uno: ver la web dos a, b. 1, 2.".split()
    pieces = sonido.sentences("Hola. ¿Qué tal?\nBien.\n" + "palabra " * 90)
    assert [p for p, _ in pieces[:3]] == ["Hola.", "¿Qué tal?", "Bien."] and [e for _, e in pieces[:3]] == [False, True, True]
    assert all(len(p) <= sonido.LONG + 1 for p, _ in pieces) and " ".join(p for p, _ in pieces[3:]).split() == ["palabra"] * 90


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """sherpa-onnx de mentira: cada letra o sonido dura 100 muestras."""
    asked = []

    class Config:
        def __init__(self, **k):
            self.__dict__.update(k)

        def validate(self):
            return True

    class Tts:
        sample_rate = 8000

        def __init__(self, config):
            self.config = config

        def generate(self, text, g):
            asked.append((text, g))
            return types.SimpleNamespace(samples=[0.5] * 100 * len(text), sample_rate=8000)

    class Recognizer:
        def __init__(self, **k):
            asked.append(k)

        def create_stream(self):
            return types.SimpleNamespace(accept_waveform=lambda rate, x: asked.append(x), result=types.SimpleNamespace(text="<|es|>hola"))

        def decode_stream(self, s):
            pass

        from_paraformer = from_sense_voice = classmethod(lambda cls, **k: cls(**k))

    fake = types.SimpleNamespace(OfflineTts=Tts, GenerationConfig=Config, OfflineTtsConfig=Config, OfflineTtsModelConfig=Config, OfflineTtsVitsModelConfig=Config, OfflineTtsKokoroModelConfig=Config, OfflineTtsPocketModelConfig=Config, OfflineRecognizer=Recognizer)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    return asked


def test_a_voice_says_spanish_with_our_own_sounds(tmp_path, engine):
    net(tmp_path / "v/model.onnx", model_type="kokoro", speaker_names="af_bella,ef_dora", voice="en-us")
    for n in ("voices.bin", "tokens.txt"):
        (tmp_path / "v" / n).write_text("")
    with sonido.Speaker(tmp_path / "v", 1) as s:
        assert s.save("Hola. Son 2.", tmp_path / "a.wav") > 0
        assert [g.sid for _, g in engine] == [1, 1]  # la primera que habla español
        assert ["".join(map(chr, g.phoneme_codepoints[0])) for _, g in engine] == ["ˈola.", "sˈon dˈos."]
        for bad in (dict(voice=9), dict(speed=5)):
            with pytest.raises(ValueError):
                list(s.say("Hola", **bad))
        with pytest.raises(ValueError, match="nada"):
            list(s.say("```x```"))
    with pytest.raises(ValueError, match="habla"):
        sonido.Listener(tmp_path / "v")


def test_a_piper_voice_as_its_author_publishes_it(tmp_path, engine):
    net(tmp_path / "v/es.onnx")
    data = dict(audio=dict(sample_rate=22050), espeak=dict(voice="es"), phoneme_type="espeak", num_speakers=2, speaker_id_map=dict(ana=0, luis=1), phoneme_id_map={"_": [0], " ": [3], "a": [14]}, language=dict(name_english="Spanish"))
    (tmp_path / "v/es.onnx.json").write_text(json.dumps(data))
    before = (tmp_path / "v/es.onnx").read_bytes()
    with sonido.Speaker(tmp_path / "v", 1) as s:
        used = s.model.config.model.vits
        assert [v["name"] for v in s.voices] == ["ana", "luis"]
    said = sonido.facts(used.model)
    assert said["comment"] == "piper" and said["sample_rate"] == "22050" and said["n_speakers"] == "2"
    assert open(used.tokens, encoding="utf-8").read() == "_ 0\n  3\na 14\n" and (tmp_path / "v/es.onnx").read_bytes() == before


def test_a_quiet_recording_is_amplified_for_every_family(tmp_path, engine):
    net(tmp_path / "o/model.onnx", model_type="paraformer")
    (tmp_path / "o/tokens.txt").write_text("")
    sound = (0.2 * np.sin(np.arange(16000 * 50) * 0.1)).astype(np.float32)
    sound[16000 * 20 :] *= 0.01
    with sonido.listener(tmp_path / "o", 1) as m:
        language, parts = m.transcribe(sound, "es")
    assert language == "es" and parts[0][0] == 0 and parts[-1][1] == 50 and {p[2] for p in parts} == {"hola"}
    heard = [x for x in engine if isinstance(x, np.ndarray)]
    assert len(heard) == len(parts) and all(np.abs(x).mean() > 0.02 for x in heard)


def test_without_the_engine_it_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path))
    monkeypatch.setattr(sonido.sys, "platform", "linux")
    with pytest.raises(ValueError, match="pip install sherpa-onnx"):
        sonido.engine()


def test_the_engine_is_only_installed_if_it_is_the_tested_one(monkeypatch, tmp_path):
    import urllib.request

    def fake(url, timeout):
        package = next((p for p in sonido.WHEELS if f"/{p}/" in url), None)
        return io.BytesIO(json.dumps(dict(urls=[dict(filename=sonido.WHEELS[package][0], url="http://x")])).encode() if package else b"otra cosa")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(ValueError, match="no es el esperado"):
        sonido.fetch(tmp_path / "motor")
    assert not list(tmp_path.iterdir())


def test_the_window_asks_for_a_reading(tmp_path, monkeypatch):
    import http.client
    import threading

    pytest.importorskip("PIL")
    from kiboengine.app import server as web

    net(tmp_path / "models/voz/es.onnx", model_type="vits", comment="piper", voice="es", n_speakers=1)
    (tmp_path / "models/voz/tokens.txt").write_text("")
    server = web.serve(tmp_path, 0)
    app, port = server.RequestHandlerClass.app, server.server_address[1]
    app.machine.fixed.update(ram_gb=16.5, avx2=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    asked = []

    def say(root, order):
        asked.append(order)
        yield dict(sound=base64.b64encode(b"\1\0" * 50).decode(), rate=8000, done=1)
        yield dict(end=dict(seconds=1, total=2))

    app.mouth.say = say

    def send(path, body):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    try:
        card = app.library.installed()[0]
        assert card["mode"] == "habla" and card["kind"] == "audio" and not card["problem"] and card["voices"] == [dict(id=0, name="Voz única")]
        status, out = send("/api/hablar", dict(model="voz", text="Hola", speed=1.2, sample=base64.b64encode(b"\0\0" * 9).decode()))
        assert status == 200 and b'"end"' in out and asked[0]["speed"] == 1.2 and asked[0]["voice"] is None and asked[0]["sample"].endswith(".pcm")
        status, out = send("/v1/audio/speech", dict(model="voz", input="Hola", voice="alloy"))
        assert status == 200 and out[:4] == b"RIFF" and len(out) == 144
        assert send("/api/hablar", dict(model="voz", text=" "))[0] == 400 and send("/api/hablar", dict(model="../x", text="a"))[0] == 400
        assert send("/v1/audio/speech", dict(model="voz", input="a", response_format="mp3"))[0] == 400
    finally:
        app.close()
        server.shutdown()
        server.server_close()


def test_the_finder_sees_audio_models(tmp_path):
    from kiboengine.app.finder import Finder
    from kiboengine.app.library import Library

    place = tmp_path / "fuera/voz"
    net(place / "es.onnx", model_type="vits", comment="piper", voice="es", n_speakers=1)
    (place / "tokens.txt").write_text("")
    library = Library(tmp_path / "models")
    finder = Finder(library, least=10)
    finder.run([tmp_path / "fuera"])
    assert list(finder.found) == ["voz"] and finder.found["voz"]["mode"] == "habla"
    finder.take(["voz"])
    card = library.installed()[0]
    assert card["linked"] and card["mode"] == "habla" and library.ready("voz", "habla")[0] == place.resolve()


@pytest.mark.skipif(not (sys.platform == "win32" and sys.version_info[:2] == (3, 12) and __import__("os").environ.get("CI")), reason="descarga 21 MB y solo importa en Windows")
def test_windows_gets_an_engine_that_opens(tmp_path):
    import os
    import subprocess

    code = "from kiboengine import sonido; s = sonido.engine(print); print(s.__file__, s.OfflineTtsConfig, hasattr(s.OfflineRecognizer, 'from_transducer'))"
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "KIBO_DATOS": str(tmp_path)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and str(tmp_path) in done.stdout and "True" in done.stdout, done.stdout + done.stderr
