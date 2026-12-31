"""KiboMicro: las mismas palabras que el motor grande con la RAM de una placa."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import FMA

pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.5")
ROOT = Path(__file__).parents[1]
from kiboengine.micro_index import build  # noqa: E402
from test_swarm import IDS, fixture, small  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    if not shutil.which("gcc") or sys.platform == "win32":
        pytest.skip("Sin compilador")
    root = tmp_path_factory.mktemp("micro")
    program = root / "kibo_micro"
    flags = ["-std=c11", "-O2", *FMA, "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    subprocess.run(["gcc", *flags, "-o", program, ROOT / "micro/main.c", ROOT / "micro/kibo_micro.c", "-lm"], check=True)
    fixture(root / "model")
    build(root / "model", root / "m.kibo", 64)
    return root


def play(made, memory, new, pos, tokens, buffer=4096):
    out = subprocess.run(
        [made / "kibo_micro", made / "m.kibo", made / memory, str(new), str(pos), *map(str, tokens)],
        capture_output=True, text=True, check=True, env={"KIBO_BUFFER": str(buffer)},
    )
    return [(int(a), float(b)) for a, b in (line.split() for line in out.stdout.splitlines())]


@pytest.mark.parametrize("buffer", [512, 4096, 65536])
def test_same_words_and_scores_as_the_big_engine(made, buffer):
    with small(made / "model") as m:
        expected, logits = [], None
        for t in IDS:
            logits = m.forward([t])
        for _ in range(30):
            expected.append((int(logits.argmax()), float(logits.max())))
            logits = m.forward([expected[-1][0]])
    got = play(made, f"kv{buffer}", 30, 0, IDS, buffer)
    assert [t for t, _ in got] == [t for t, _ in expected]
    np.testing.assert_allclose([s for _, s in got], [s for _, s in expected], rtol=2e-5)


def test_a_conversation_continues_from_storage(made):
    whole = play(made, "a", 12, 0, IDS)
    first = play(made, "b", 5, 0, IDS)
    rest = play(made, "b", 7, len(IDS) + 4, [first[-1][0]])
    assert first + rest == whole
