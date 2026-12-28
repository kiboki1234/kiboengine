"""El motor como librería: sin la aplicación, con varias preguntas y soltando lo que ocupa."""

import subprocess
import sys
import threading
import weakref
from pathlib import Path

import numpy as np
import pytest

from kiboengine import Engine, sampling

ROOT = Path(__file__).resolve().parents[1]
ASK = "What is the capital of France?"


@pytest.fixture(scope="module", params=["enjambre", "universal"])
def model(request, tmp_path_factory):
    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    pytest.importorskip("transformers")
    if request.param == "universal":
        return source
    from test_app import moe

    folder = tmp_path_factory.mktemp("api") / "modelo"
    moe(folder, source)
    return folder


def test_the_engine_does_not_need_the_app():
    """Ningún módulo de la aplicación, ni PyTorch, se carga al usar el motor."""
    code = (
        "import sys, kiboengine\n"
        "assert not any(m.startswith('kiboengine.') for m in sys.modules)\n"
        "import kiboengine.api, kiboengine.dialog, kiboengine.run, kiboengine.swarm, kiboengine.gemma, kiboengine.ternary, kiboengine.tuning\n"
        "kiboengine.tuning.machine(); kiboengine.Engine\n"
        "bad = [m for m in sys.modules if m.startswith('kiboengine.app') or m in ('torch', 'huggingface_hub', 'PIL', 'zstandard', 'transformers')]\n"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_a_conversation(model):
    seen = []
    with Engine(model, context=512, on_progress=seen.append) as engine:
        reply = engine.chat(ASK, max_tokens=12)
        parts = list(reply)
        said = "".join(parts)
        assert said and said == reply.text == str(reply) and reply.done and 1 <= reply.stats["tokens"] <= 12
        if engine.mode == "universal":
            assert "Paris" in said
        else:
            assert seen and seen[-1] == 100
        used = engine.info["used"]
        more = [dict(role="user", content=ASK), dict(role="assistant", content=said), dict(role="user", content="And of Spain?")]
        assert engine.chat(more, max_tokens=12).text
        assert engine.info["used"] > used
        assert engine.chat(ASK, max_tokens=12).text == said  # otra conversación no se mezcla con la anterior
        assert engine.chat(ASK, max_tokens=3).stats["limited"] is False  # aún sin empezar
        short = engine.chat(ASK, max_tokens=3)
        assert said.startswith(short.text) and short.stats["limited"]


def test_sampling(model):
    with Engine(model, context=512) as engine:
        plain = engine.chat(ASK, max_tokens=16).text
        a, b, c = (engine.chat(ASK, max_tokens=16, temperature=1.5, seed=s).text for s in (1, 1, 2))
        assert a == b != c
        assert engine.chat(ASK, max_tokens=16, temperature=1.0, top_p=0.0).text == plain
        for wrong in (dict(temperature=-1), dict(temperature="1"), dict(temperature=float("nan")), dict(top_p=2), dict(seed=1.5), dict(max_tokens=0), dict(effort="mucho")):
            with pytest.raises(ValueError):
                engine.chat(ASK, **wrong)


def test_leaving_an_answer_halfway(model):
    engine = Engine(model, context=512)
    said = engine.chat(ASK, max_tokens=12).text
    left = engine.chat("Tell me a long story", max_tokens=200)
    next(iter(left))
    assert engine.chat(ASK, max_tokens=12).text == said  # no se bloquea ni arrastra lo anterior
    with pytest.raises(RuntimeError, match="cortó"):
        next(iter(left))
    long = engine.chat("Tell me a long story", max_tokens=300)
    for i, _ in enumerate(long.pieces()):
        if i == 2:
            engine.stop()
    assert long.done and long.stats["tokens"] < 10
    for wrong in ("", [], [dict(role="assistant", content="x")], [dict(role="tool", content="x")], ["hola"]):
        with pytest.raises(ValueError):
            engine.chat(wrong)
    left = engine.chat("Tell me a long story", max_tokens=200)
    next(iter(left))
    held = weakref.ref(engine._chat.model)
    engine.close()
    engine.close()
    engine.stop()
    assert held() is None  # la memoria vuelve aunque el programa siga
    with pytest.raises(RuntimeError, match="cerrado"):
        engine.chat(ASK)


def test_two_threads_do_not_mix(model):
    with Engine(model, context=512) as engine:
        going, over = threading.Event(), []

        def long():
            reply = engine.chat("Tell me a long story", max_tokens=150)
            for _ in reply.pieces():
                going.set()
            over.append(reply.stats["tokens"])

        thread = threading.Thread(target=long)
        thread.start()
        going.wait(30)
        try:
            engine.chat(ASK, max_tokens=2)
            cut = True
        except RuntimeError as exc:
            cut = False
            assert "otro hilo" in str(exc)
        thread.join(60)
        assert not thread.is_alive() and bool(over) != cut


def test_too_long_or_not_text(model, tmp_path):
    with Engine(model, context=256) as engine:
        with pytest.raises(ValueError, match="cabe"):
            engine.chat("hola " * 600).text
        assert engine.chat(ASK, max_tokens=4).text  # sigue sirviendo
    with pytest.raises(ValueError, match="No existe"):
        Engine(tmp_path / "nada")
    (tmp_path / "model_index.json").write_text('{"_class_name": "QwenImagePipeline"}')
    with pytest.raises(ValueError, match="solo admite texto"):
        Engine(tmp_path)


def test_sampler_follows_the_probabilities():
    p = np.array([0.5, 0.3, 0.15, 0.05])
    pick = sampling.sampler(sampling.check(1.0, None, 7))
    got = np.bincount([pick(np.log(p)) for _ in range(20000)], minlength=4) / 20000
    assert abs(got - p).max() < 0.015
    pick = sampling.sampler(sampling.check(1.0, 0.75, 7))
    got = np.bincount([pick(np.log(p)) for _ in range(20000)], minlength=4) / 20000
    assert abs(got - np.array([0.625, 0.375, 0, 0])).max() < 0.015
    assert sampling.check() is None and sampling.check(0) is None and sampling.sampler(None) is None
