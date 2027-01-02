"""Whisper en el núcleo propio, comparado con la implementación de Hugging Face."""

import json

import numpy as np
import pytest

from kiboengine import voz
from kiboengine.core.native import native


def test_native_pieces_match_plain_arithmetic():
    lib, rng = native(), np.random.default_rng(3)
    e = lib.kibo_open(1, 3)
    try:
        x = rng.standard_normal((70, 64), np.float32)
        w, b, out = rng.standard_normal(64, np.float32), rng.standard_normal(64, np.float32), np.empty((70, 64), np.float32)
        lib.kibo_even(e, x.ctypes.data, 70, 64, w.ctypes.data, b.ctypes.data, 1e-5, out.ctypes.data)
        y = x - x.mean(1, keepdims=True)
        assert np.allclose(out, y / np.sqrt((y * y).mean(1, keepdims=True) + 1e-5) * w + b, atol=1e-5)
        q = rng.integers(-127, 128, (1100, 64)).astype(np.int8)
        small, sums = rng.integers(-8191, 8192, (5, 64)).astype(np.int16), np.empty((5, 1100), np.int32)
        lib.kibo_rank(e, small.ctypes.data, 5, q.ctypes.data, 1100, 64, sums.ctypes.data)
        assert (sums == small.astype(np.int64) @ q.astype(np.int64).T).all()
        tiny = np.array([-40, -14, -9, -1, 0, 2, 30, 5], np.float32)
        lib.kibo_curve(e, tiny.ctypes.data, 8, 0)
        assert not ((tiny != 0) & (np.abs(tiny) < 1.2e-38)).any() and abs(tiny[3] + 0.158655) < 1e-5  # sin números casi cero, que frenan al procesador
    finally:
        lib.kibo_close(e)


def test_silences_and_loops():
    rng = np.random.default_rng(0)
    talk = lambda s: (0.1 * rng.standard_normal(int(s * voz.RATE))).astype(np.float32)  # noqa: E731
    hush = lambda s: np.zeros(int(s * voz.RATE), np.float32)  # noqa: E731
    parts = voz.cut(np.concatenate([talk(15), hush(1), talk(18), hush(30)]))
    assert len(parts) == 2 or all(b - a <= voz.PIECE * voz.RATE for a, b, _ in parts)
    assert 15 <= parts[0][1] / voz.RATE <= 16 and parts[-1][1] / voz.RATE < 60
    assert voz.cut(hush(5)) == [] and voz.cut(hush(0)) == []
    assert voz.loops([1, 2, 3] * 5) and voz.loops(list(range(12)) * 2) and not voz.loops([7, 7, 7]) and not voz.loops(list(range(50)))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(5)
    cfg = transformers.WhisperConfig(
        vocab_size=300, num_mel_bins=80, d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128,
        max_source_positions=1500, max_target_positions=448, eos_token_id=280, bos_token_id=280, pad_token_id=280, decoder_start_token_id=281, suppress_tokens=[1, 2], begin_suppress_tokens=[3, 280],
    )  # fmt: skip
    m = transformers.WhisperForConditionalGeneration(cfg).eval().float()
    with torch.no_grad():
        m.model.decoder.embed_tokens.weight.mul_(8)
    root = tmp_path_factory.mktemp("voz")
    m.save_pretrained(root)
    rules = dict(suppress_tokens=[1, 2], begin_suppress_tokens=[3, 280], no_timestamps_token_id=290, lang_to_id={"<|es|>": 284, "<|en|>": 285}, task_to_id=dict(transcribe=288))
    (root / "generation_config.json").write_text(json.dumps(rules))
    return root, m


def test_matches_the_official_model(tiny, tmp_path, monkeypatch):
    import torch
    from transformers import WhisperFeatureExtractor

    root, m = tiny
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    audio = (0.2 * np.sin(np.arange(voz.RATE * 4) * np.linspace(0.05, 0.4, voz.RATE * 4))).astype(np.float32)
    want = WhisperFeatureExtractor()(audio, sampling_rate=voz.RATE, return_tensors="pt").input_features
    with voz.Whisper(root, 2) as v, torch.no_grad():
        sound = voz.spectrum(audio, v.filters, voz.WHOLE)
        assert np.abs(sound.T - want[0].numpy()).max() < 1e-4
        heard, official = v.listen(sound), m.model.encoder(want)[0]
        assert np.abs(heard - official[0].numpy()).max() < 0.03 * float(official.abs().max())
        ids = v.prompt("es")
        assert ids == [281, 284, 288, 290]
        scores = m(encoder_outputs=(torch.tensor(heard)[None],), decoder_input_ids=torch.tensor([ids])).logits[0, -1].numpy()
        assert np.abs(v.after(heard, ids) - scores).max() < 0.05 * np.abs(scores).max()
        # Varios trozos a la vez dan lo mismo que de uno en uno.
        other = v.listen(voz.spectrum(audio[: voz.RATE], v.filters, 300))
        together, alone = v.write([heard, other], ids, [30, 30])[0], [v.write([x], ids, [30])[0][0] for x in (heard, other)]
        assert together == alone and not {1, 2} & {t for row in alone for t in row} and alone[0][0] != 3
        # Lo que se oye tras el audio es lo mismo que oiría en silencio, y se guarda para la próxima vez.
        assert v.silence().shape == (1500, 64) and len(v.attend(audio)) == 300 + 300
        with voz.Whisper(root, 1) as again:
            again.listen = None
            assert np.abs(again.silence() - v.silence()).max() < 0.01
        with pytest.raises(ValueError, match="idioma"):
            v.transcribe(audio, "xx")
        assert v.transcribe(np.zeros(voz.RATE, np.float32), "es") == ("es", [])


def test_a_voice_that_goes_quiet_is_still_heard(tiny, tmp_path, monkeypatch):
    """Antes, lo que sonaba bajo se tomaba por silencio: de un audio largo quedaba solo el principio."""
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    sound = (0.2 * np.sin(np.arange(voz.RATE * 60) * 0.1)).astype(np.float32)
    sound[voz.RATE * 20 :] *= 0.01
    with voz.Whisper(tiny[0], 2) as v:
        v.decode = lambda ids: "algo"
        v.nobody = lambda heard, language: False  # en lo bajo también habla alguien
        language, parts = v.transcribe(sound, "es")
        assert language == "es" and parts[0][0] == 0 and parts[-1][1] == 60
        assert sum(b - a for a, b, _ in parts) == pytest.approx(60)
        v.nobody = lambda heard, language: True  # es solo ruido de fondo
        assert v.transcribe(sound, "es")[1][-1][1] < 40
        seen = list(v.hear(sound, "es"))
        assert seen[-1][1] == 60  # lo descartado también cuenta como oído


def test_noise_is_told_from_a_quiet_voice(tiny, tmp_path, monkeypatch):
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    with voz.Whisper(tiny[0], 2) as v:
        v.rules["lang_to_id"]["<|nn|>"] = 286

        def says(**scores):
            x = np.full(300, -20, np.float32)
            for name, score in scores.items():
                x[dict(nada=289, es=284, en=285, nn=286)[name]] = score
            v.after = lambda heard, tokens: x

        for scores, noise in ((dict(nada=2, nn=0), True), (dict(nada=0, nn=0.5), True), (dict(nada=2, es=0), False), (dict(nada=2, en=0), True), (dict(nada=0, en=1), False)):
            says(**scores)
            assert v.nobody(None, "es") is noise, scores
        says(nada=0, nn=1)
        assert not v.nobody(None, "nn")


def test_wav_of_any_rate(tmp_path):
    import wave

    t = np.arange(48000) / 48000
    with wave.open(str(tmp_path / "a.wav"), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(48000)
        f.writeframes(np.repeat((0.5 * np.sin(2 * np.pi * 300 * t) * 32767).astype("<i2"), 2).tobytes())
    x = voz.load_wav(tmp_path / "a.wav")
    assert len(x) == voz.RATE and np.abs(x[100:-100] - 0.5 * np.sin(2 * np.pi * 300 * np.arange(voz.RATE) / voz.RATE)[100:-100]).max() < 0.03


def test_the_window_sends_audio_and_gets_text(tiny, tmp_path, monkeypatch):
    import http.client
    import shutil
    import threading

    pytest.importorskip("PIL")
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    from tokenizers import Tokenizer, models, pre_tokenizers

    from kiboengine.app import server as web

    shutil.copytree(tiny[0], tmp_path / "models/whisper-mini")
    tok = Tokenizer(models.WordLevel({f"p{i}": i for i in range(300)}, unk_token="p0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "models/whisper-mini/tokenizer.json"))
    server = web.serve(tmp_path, 0)
    app, port = server.RequestHandlerClass.app, server.server_address[1]
    app.machine.fixed.update(ram_gb=16.5, avx2=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(path, body, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", path, body, {"Content-Type": "application/octet-stream", **headers})
        r = c.getresponse()
        return r.status, r.read().decode()

    try:
        card = app.library.installed()[0]
        assert card["mode"] == "oido" and card["kind"] == "audio" and not card["problem"]
        t = np.arange(voz.RATE * 2)
        audio = (0.3 * np.sin(t * 0.1) * 32767).astype("<i2").tobytes()
        status, text = send("/api/voz?modelo=whisper-mini&idioma=es", audio)
        events = [json.loads(e[6:]) for e in text.split("\n\n") if e]
        assert status == 200 and events[-1]["end"]["total"] == 2 and any(e.get("parts") for e in events)
        assert send("/api/voz?modelo=whisper-mini&idioma=es", b"")[0] == 400
        assert send("/api/voz?modelo=../x&idioma=es", audio)[0] == 400
        assert send("/api/voz?modelo=whisper-mini", audio, **{"Content-Type": "text/plain"})[0] == 400
        assert send("/api/voz?modelo=whisper-mini", audio, Origin="http://otra.com")[0] == 403
        assert "xx" in send("/api/voz?modelo=whisper-mini&idioma=xx", audio)[1]
        assert not list((tmp_path / ".voz").iterdir()) and not app.busy()  # no queda ninguna grabación
    finally:
        app.close()
        server.shutdown()
        server.server_close()
