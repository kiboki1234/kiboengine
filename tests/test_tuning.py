"""Ajustes del motor: automáticos según el equipo, propios dentro de lo posible y con su efecto explicado."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kiboengine import tuning

SMALL = dict(cores=4, ram=7.8, free=4.0, card=None, vram=0, volume="C:")
MINE = dict(cores=8, ram=15.3, free=9.0, card="RTX 3050 Ti", vram=4.0, volume="D:")
BIG = dict(cores=24, ram=64.0, free=50.0, card="RTX 4090", vram=24.0, volume="C:")
PLAN = dict(mode="enjambre", total_gb=65.3, per_token_gb=1.9, shared_gb=3.2)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))


@pytest.mark.parametrize("pc", [SMALL, MINE, BIG])
def test_each_computer_gets_values_it_can_use(pc):
    auto, room = tuning.automatic(pc), tuning.limits(pc)
    for k, v in auto.items():
        assert v is None or room[k][0] <= v <= room[k][1], k
    rows = tuning.view(pc, plan=PLAN)["knobs"]
    assert [r["key"] for r in rows] == list(tuning.NAMES) and all(r["hint"] and r["more"] and r["less"] and not r["mine"] for r in rows)
    assert auto["tarjeta"] is bool(pc["card"])
    assert tuning.automatic(BIG)["ram_expertos"] > tuning.automatic(MINE)["ram_expertos"] == 6 > tuning.automatic(SMALL)["ram_expertos"] - 1e-9


def test_own_values_are_checked_kept_and_applied():
    base = dict(threads=4, cache_mib=3000, grow_mib=6144, reserve_mib=1536, video_mib=512, gpu_mib=None, awake=True)
    assert tuning.apply(base) == {**base, "bulk": "medir", "readers": 4}
    tuning.store(dict(ram_expertos=2, ram_libre="3", hilos=6, tarjeta="no", lecturas=8, lote=8192, umbral=40), MINE)
    out = tuning.apply(base)
    assert (out["cache_mib"], out["grow_mib"], out["reserve_mib"], out["threads"], out["gpu_mib"]) == (2048, 2048, 3072, 6, 0)
    assert (out["readers"], out["stretch"], out["bulk"], out["video_mib"]) == (8, 8192, 40, 512)
    for bad in (dict(hilos=9), dict(hilos=0), dict(ram_libre="nan"), dict(ram_expertos=99), dict(nada=1), dict(lote="x")):
        with pytest.raises(ValueError):
            tuning.store(bad, MINE)
    assert tuning.manual()["hilos"] == 6
    tuning.store(dict(hilos=None), MINE)
    assert "hilos" not in tuning.manual() and tuning.manual()["lecturas"] == 8
    tuning.place().write_text("{roto")
    assert tuning.manual() == {} and tuning.apply(base)["readers"] == 4


def test_the_effect_follows_the_measurements():
    tuning.keep(dict(medido=dict(equipo=tuning.signature(MINE), disco={"1": 0.8, "2": 1.4, "4": 2.0, "8": 2.9, "16": 2.95}, procesador={"4": 100, "8": 170})))
    auto = tuning.automatic(MINE)
    assert auto["lecturas"] == 8  # la menor que llega al 95 % de lo mejor
    assert tuning.best_readers({"1": 1.9, "2": 1.9, "4": 1.9}) == 4
    slow = tuning.view(MINE, dict(lecturas=1), PLAN)
    assert slow["after"]["segundos"] > slow["before"]["segundos"] and next(k for k in slow["knobs"] if k["key"] == "lecturas")["warn"]
    less = tuning.view(MINE, dict(ram_expertos=1), PLAN)
    assert less["after"]["ram_gb"] < less["before"]["ram_gb"] and less["after"]["segundos"] > less["before"]["segundos"]
    more = next(k for k in tuning.view(MINE, dict(hilos=8))["knobs"] if k["key"] == "hilos")
    assert "1,7" in more["hint"] and more["warn"]
    assert tuning.measured({**MINE, "ram": 31.0}) == {}  # otro equipo: hay que volver a medir
    assert not tuning.manual()  # mirar no guarda nada


def test_measuring_works_without_models(tmp_path):
    pc = {**SMALL, "cores": 2}
    out = tuning.measure(tmp_path, pc)
    assert min(out["disco"].values()) > 0 and not any(tmp_path.glob(tuning.PROBE)) and out["procesador"]["2"] > 0 and tuning.measured(pc) == out


def test_own_values_never_change_the_answer(tmp_path_factory):
    pytest.importorskip("transformers", minversion="5.5")
    from test_swarm import fixture

    from kiboengine.swarm import open_model, settings

    root = tmp_path_factory.mktemp("oss")
    fixture(root)
    text, out = np.random.default_rng(0).integers(3, 60, 90).tolist(), []
    for values in ({}, dict(hilos=1, lecturas=1, ram_expertos=0.5), dict(lecturas=16, umbral=2, lote=4096)):
        tuning.store({**dict.fromkeys(tuning.NAMES), **values}, tuning.machine({}))
        with open_model(root, context=128, **settings(root)) as m:
            out.append(m.forward(text).tobytes())
    assert out[0] == out[1] == out[2]


@pytest.mark.skipif(os.name == "nt", reason="el controlador simulado se compila en Linux")
def test_the_card_is_measured_apart(tmp_path):
    from conftest import FMA

    fake = tmp_path / "fake.so"
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w", "-o", str(fake), str(Path(__file__).with_name("fake_cuda.c"))], check=True)
    out = tuning.card_table(str(fake))
    assert out["subir"] > 0 and out["bajar"] > 0 and out["calculo"] >= 0
    assert tuning.card_table(str(tmp_path / "no.so")) is None
