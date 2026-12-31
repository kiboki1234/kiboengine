"""Expertos en la GPU: mismos bits que en la CPU, sustituciones y fallos de la tarjeta."""

import ctypes
import shutil
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FMA

from kiboengine import swarm
from kiboengine.core import store
from kiboengine.swarm import Swarm
from kiboengine.swarm_gpu import Gpu, GpuError

HERE = Path(__file__).parent


def test_real_gpu_gives_the_same_bits_as_the_cpu():
    """En un equipo con NVIDIA comprueba la tarjeta de verdad, con las dimensiones de gpt-oss."""
    h = i = 2880
    sizes = [2 * i * h // 2, 2 * i * h // 32, h * i // 2, h * i // 32]
    for kind, extras in ((0, (8 * i, 4 * h)), (1, ())):
        m = object.__new__(Swarm)
        m.lib, m.h, m.i, m.family = swarm.native(), h, i, SimpleNamespace(kind=kind)
        shape = sizes if kind == 0 else [2 * h * i] * 3
        try:
            m.gpu = gpu = Gpu(shape, h, i, 4, m.gate, kind=kind, extras=extras, dense=67 * h * 2, limit_mib=128)
        except GpuError as exc:
            pytest.skip(str(exc))
        try:
            m.check_gpu(shape)
        finally:
            gpu.close()


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    if not shutil.which("gcc"):
        pytest.skip("Sin compilador para el controlador simulado")
    path = tmp_path_factory.mktemp("cuda") / "fake.so"
    flags = ["-O2", "-ffp-contract=off", *FMA, "-shared", "-fPIC", "-w"]
    subprocess.run(["gcc", *flags, "-o", str(path), str(HERE / "fake_cuda.c")], check=True)
    return path


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.5")
    from test_swarm import fixture

    root = tmp_path_factory.mktemp("oss")
    fixture(root)
    return root


@pytest.fixture
def build(fake, root, monkeypatch):
    monkeypatch.setattr(swarm, "Gpu", partial(Gpu, library=str(fake)))

    def make(fail=-1, skew=0.0, gpu_mib=1, bulk=2, **kw):
        monkeypatch.setattr(swarm, "BULK", bulk)
        monkeypatch.setattr(swarm, "DENSE", bulk)
        ctypes.CDLL(str(fake)).fake_set(fail, ctypes.c_double(skew))
        base = dict(context=160, cache_mib=0, threads=2, reserve_mib=0, ahead=0, gpu_mib=gpu_mib)
        return Swarm(root, **{**base, **kw})

    return make


IDS = [3, 17, 5, 99, 42, 8, 61, 7, 7, 23, 90, 12]


def play(m, seed=0):
    """Logits exactos de una entrada, 60 tokens variados y otra entrada en medio."""
    rng = np.random.default_rng(seed)
    out = [m.forward(IDS)]
    out += [m.forward([int(t)]) for t in rng.integers(0, 128, 9)]
    out.append(m.forward(rng.integers(0, 128, 40).tolist()))
    return np.stack(out + [m.forward([int(t)]) for t in rng.integers(0, 128, 60)])


@pytest.mark.parametrize("bulk", [2, 5, 1000])
@pytest.mark.parametrize("room", [2, 7, 48])
def test_gpu_never_changes_a_bit(build, room, bulk):
    with build(gpu_mib=0) as m:
        expected, reads = play(m), m.cache.misses
    with build(bulk=bulk) as m:
        m.gpu.free = m.gpu.free[:room]
        assert play(m).tobytes() == expected.tobytes()
        assert m.gpu_error is None and m.gpu_hits > 0 and m.cache.misses < reads
        m.settle_moves()
        assert len(m.gpu_items) + len(m.gpu.free) + len(m.cache.moving) == room
        assert not m.cache.busy and m.cache.made <= m.cache.limit


@pytest.mark.parametrize("ahead", [0, 4])
def test_gpu_failure_continues_on_the_cpu(build, ahead):
    with build(gpu_mib=0) as m:
        expected = play(m)
    for fail in (20, 21, 26, 40, 90, 200, 400):
        with build(fail=fail, ahead=ahead) as m:
            assert play(m).tobytes() == expected.tobytes()
            assert m.gpu is None and "999" in m.gpu_error


def test_inexact_gpu_is_rejected_at_start(build):
    with build(skew=1e-3) as m:
        assert m.gpu is None and "mismo resultado" in m.gpu_error
        assert m.forward([1]).shape == (128,)


def test_failed_read_with_copies_in_flight_loses_no_slot(build):
    with build(gpu_mib=0) as m:
        expected = play(m)
    with build() as m:
        m.gpu.free = m.gpu.free[:9]
        play(m)
        m.reset()
        for after in (30, 0, 3, 11):
            m.lib.kibo_fail(m.engine[1], after)
            with pytest.raises(IOError):
                play(m)
            m.reset()
        assert play(m).tobytes() == expected.tobytes()
        m.settle_moves()
        assert len(m.gpu_items) + len(m.gpu.free) + len(m.cache.moving) == 9


def test_cache_grows_with_spare_memory(build, monkeypatch):
    import psutil

    with build(gpu_mib=0, grow_mib=64) as m:
        low = m.cache.limit
        free = type("V", (), dict(available=8 * 2**30))
        monkeypatch.setattr(psutil, "virtual_memory", lambda: free)
        for t in IDS:
            m.checked = 0
            m.forward([t])
        assert m.cache.limit > low
        free.available, m.reserve, m.checked = 0, 2**40, 0
        m.forward([1])
        assert m.cache.limit == m.cache.minimum


def test_reads_split_in_chunks_give_the_same_expert(build, monkeypatch):
    with build(gpu_mib=0) as m:
        expected = play(m)
    monkeypatch.setattr(store, "CHUNK", 4096)
    with build(gpu_mib=0) as m:
        assert play(m).tobytes() == expected.tobytes()


@pytest.mark.parametrize("look", [1, 2, 3])
@pytest.mark.parametrize("gpu_mib", [0, 1])
def test_looking_ahead_reads_early_and_never_changes_a_bit(build, look, gpu_mib):
    with build(gpu_mib=0) as m:
        expected = play(m)
    with build(gpu_mib=gpu_mib, look=look) as m:
        if m.gpu:
            m.gpu.free = m.gpu.free[:6]
        assert play(m).tobytes() == expected.tobytes()
        assert m.guessed > 0 and 0 < m.guessed_right <= m.guessed
        assert not m.cache.busy and m.cache.made <= m.cache.limit and not m.look.asked
        assert (m.look.seen[1] > 8).any()


def test_failed_early_read_never_changes_the_result(build):
    with build(gpu_mib=0) as m:
        expected = play(m)
    for after in range(40, 400, 60):
        with build(gpu_mib=0, look=2) as m:
            m.lib.kibo_fail(m.engine[1], after)
            try:
                assert play(m).tobytes() == expected.tobytes()
            except IOError:
                m.reset()
                assert play(m).tobytes() == expected.tobytes()


def test_shared_weights_live_in_the_card(build):
    """La atención entera en la tarjeta: mismos bits, sin copia en RAM, y vuelve a la CPU si la tarjeta falla."""
    with build(gpu_mib=0) as m:
        expected = play(m)
    with build(gpu_mib=8, hold=True, look=1) as m:
        assert not m.gpu.shared  # si la tarjeta guardara las matrices de la RAM, no se liberaría nada
        assert m.gpu and m.gpu.held and all(w[k][0] is None for w in m.layers for k in "qkvo")
        assert play(m).tobytes() == expected.tobytes()
        assert m.gpu_error is None
        launches = ctypes.CDLL(m.gpu.lib._name).fake_count()
    for fail in range(launches // 5, launches, launches // 7):
        with build(gpu_mib=8, hold=True, fail=fail) as m:
            assert play(m).tobytes() == expected.tobytes(), fail
            assert m.gpu is None and all(w[k][0] is not None for w in m.layers for k in "qkvo")


def test_card_is_kept_awake_only_while_writing(build):
    """El relleno no cambia nada, se para al dejar de escribir y no existe si no se pide."""
    import time

    with build(gpu_mib=0) as m:
        expected = play(m)
    for awake in (False, True):
        with build(gpu_mib=8, hold=True, awake=awake) as m:
            count = ctypes.CDLL(m.gpu.lib._name).fake_vigils
            before = count()
            assert play(m).tobytes() == expected.tobytes() and m.gpu_error is None
            assert (count() > before) == awake
            time.sleep(0.6)
            quiet = count()
            time.sleep(0.2)
            assert count() == quiet


@pytest.mark.parametrize("wins", [False, True])
def test_each_computer_decides_where_attention_runs(build, monkeypatch, wins):
    with build(gpu_mib=0) as m:
        expected = play(m)
    measured = []

    def compare(self, gpu):
        measured.append(Swarm.measure(self, gpu))
        return wins

    monkeypatch.setattr(Swarm, "measure", Swarm.compare, raising=False)
    monkeypatch.setattr(Swarm, "compare", compare)
    with build(gpu_mib=None, awake=True) as m:
        assert len(measured) == 1 and min(m.duel.values()) >= 0
        assert bool(m.gpu.held) == wins and (m.layers[0]["q"][0] is None) == wins
        assert play(m).tobytes() == expected.tobytes()


@pytest.mark.parametrize("kind", [0, 1, 2])
@pytest.mark.parametrize("rows,cols,n", [(64, 64, 32), (67, 96, 13), (130, 192, 70), (5, 32, 2)])
def test_tiles_give_the_same_bits_as_the_cpu(fake, kind, rows, cols, n):
    lib, rng = swarm.native(), np.random.default_rng(kind)
    sizes = {0: [rows * cols // 2, rows * cols // 32] * 2, 1: [2 * rows * cols] * 3, 2: [rows * cols // 32 * 18] * 2}[kind]
    x = rng.standard_normal((n, cols)).astype(np.float32)
    bias = rng.standard_normal(rows).astype(np.float32)
    want = np.empty((n, rows), np.float32)
    if kind == 0:
        w, scales = rng.integers(0, 256, sizes[0], np.uint8), rng.integers(100, 127, sizes[1], np.uint8)
        lib.kibo_mxfp4(x.ctypes.data, n, w.ctypes.data, scales.ctypes.data, bias.ctypes.data, rows, cols // 32, want.ctypes.data)
    elif kind == 1:
        w = (rng.standard_normal((rows, cols)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        lib.kibo_dense_rows(x.ctypes.data, n, w.ctypes.data, rows, cols, want.ctypes.data)
    else:
        w = rng.integers(0, 256, sizes[0], np.uint8)
        w.reshape(-1, 18)[:, 1] = rng.choice([0x20, 0x28, 0xA4], len(w) // 18)
        lib.kibo_q4(x.ctypes.data, n, w.ctypes.data, rows, cols, want.ctypes.data)
    gpu = Gpu([65536, 65536], 64, 64, 2, None, library=str(fake), limit_mib=1)
    try:
        places = [gpu.alloc(a.nbytes) for a in (x, w, want)]
        gpu.upload(places[0], x), gpu.upload(places[1], w)
        extra = {}
        if kind == 0:
            extra = dict(scales=gpu.alloc(scales.nbytes), bias=gpu.alloc(bias.nbytes))
            gpu.upload(extra["scales"], scales), gpu.upload(extra["bias"], bias)
        gpu.tile(kind, places[0], places[1], places[2], rows, cols, n, **extra)
        got = np.empty_like(want)
        gpu.download(got, places[2])
    finally:
        gpu.close()
    assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("window", [0, 24, 101])
@pytest.mark.parametrize("heads,groups,d,at,n,room", [(16, 2, 64, 0, 300, 512), (16, 2, 64, 37, 261, 400), (4, 4, 128, 5, 200, 256), (4, 2, 96, 0, 129, 129)])
def test_long_attention_gives_the_same_bits_as_the_cpu(fake, monkeypatch, window, heads, groups, d, at, n, room):
    from kiboengine import reading
    from kiboengine.core.native import Attend

    monkeypatch.setattr(reading, "FEWEST", 1)
    lib, rng = swarm.native(), np.random.default_rng(n)
    q, keys, values = (rng.standard_normal(s).astype(np.float32) for s in ((n, heads, d), (groups, room, d), (groups, room, d)))
    sinks = rng.choice([-1e30, 0.5, 3.0], heads).astype(np.float32)
    want, got = (np.empty((n, heads, d), np.float32) for _ in range(2))
    engine = lib.kibo_open(1, 2)
    scale = d**-0.5
    lib.kibo_attend(engine, ctypes.byref(Attend(*(a.ctypes.data for a in (q, keys, values, sinks, want)), n, heads, groups, d, room, at, window, scale)))
    size = 2 * 2**20
    gpu = Gpu([65536, 65536], 64, 64, 2, None, library=str(fake), limit_mib=1, desk=size)
    try:
        batch = reading.fits(n, at, window, heads // groups, d, size)
        assert batch > 0
        gpu.attend(q, keys, values, sinks, at, window, scale, got)
    finally:
        gpu.close()
        lib.kibo_close(engine)
    assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("gpu_mib", [0, 1])
@pytest.mark.parametrize("cache_mib", [0, 1])
def test_disk_works_during_the_attention_of_long_texts(build, gpu_mib, cache_mib):
    text = np.random.default_rng(6).integers(0, 128, 120).tolist()
    with build(gpu_mib=0) as m:
        expected = m.forward(text).tobytes()
        assert not m.guessed
    with build(gpu_mib=gpu_mib, cache_mib=cache_mib, look=1) as m:
        for _ in range(2):
            assert m.forward(text).tobytes() == expected and not m.cache.busy
            assert not cache_mib or m.guessed and m.guessed_right > 0.5 * m.guessed
            m.reset()
        assert m.gpu_error is None or not gpu_mib
        m.lib.kibo_fail(m.engine[1], 3)  # una lectura adelantada que falla no estropea nada
        try:
            got = m.forward(text)
        except IOError:
            m.reset()
            got = m.forward(text)
        assert got.tobytes() == expected


def test_foreseen_experts_are_read_once(build):
    """Con sitio para una capa y poco más, adelantar no debe echar lo que aún no se ha usado."""
    text = np.random.default_rng(8).integers(0, 128, 150).tolist()
    with build(gpu_mib=0) as m:
        expected, layers = m.forward(text).tobytes(), m.n * m.experts
    with build(gpu_mib=0, look=1, threads=2) as m:
        m.cache.limit, before = m.experts * 2 + 20, m.reads.sum()
        assert m.forward(text).tobytes() == expected and not m.cache.busy and not m.kept
        assert m.guessed and m.reads.sum() - before <= layers
