"""Copia parcial en un segundo disco: mismas respuestas, reparto real y tolerancia a fallos."""

import os
import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.5")
from test_swarm import IDS, fixture, small  # noqa: E402

from kiboengine.core import twin  # noqa: E402


@pytest.fixture
def made(tmp_path, monkeypatch):
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    fixture(tmp_path / "model")
    with small(tmp_path / "model", cache_mib=0, ahead=0) as m:
        words = list(m.generate(IDS, 30))
        assert m.twin == 0 and m.reads.sum() > 0
    return tmp_path, words


def play(root, **kw):
    with small(root / "model", cache_mib=0, ahead=0, **kw) as m:
        return list(m.generate(IDS, 30)), m.lib.kibo_twin_bytes(m.engine[1]), m.read_bytes


@pytest.mark.parametrize("room", [60_000, 10**9])
def test_both_disks_serve_reads_and_the_answer_is_the_same(made, room):
    root, words = made
    count, size = twin.make(root / "model", root / "otro", room, say=lambda _: None)
    assert count and size <= room
    got, second, total = play(root)
    assert got == words and 0 < second < total


def test_a_missing_or_foreign_copy_is_ignored(made):
    root, words = made
    twin.make(root / "model", root / "otro", 10**9, say=lambda _: None)
    (data,) = (root / "otro").glob("*.bin")
    content = data.read_bytes()
    data.write_bytes(content[:-1])
    assert play(root)[:2] == (words, 0)
    data.unlink()
    assert play(root)[:2] == (words, 0)


def test_losing_the_second_disk_falls_back_to_the_original(made):
    if os.name == "nt":
        pytest.skip("Windows no deja recortar un archivo que está abierto")
    root, words = made
    twin.make(root / "model", root / "otro", 10**9, say=lambda _: None)
    with small(root / "model", cache_mib=0, ahead=0) as m:
        assert m.twin
        (data,) = (root / "otro").glob("*.bin")
        with data.open("r+b") as f:
            f.truncate(0)  # como un disco que se desconecta a mitad
        assert list(m.generate(IDS, 30)) == words


def test_reads_accumulate_between_sessions_and_decide_the_copy(made):
    root, _ = made
    path = twin.history(root / "model")
    first = np.load(path)
    play(root)
    assert np.load(path).sum() > first.sum()
    reads = np.zeros_like(first)
    reads[2, 5], reads[1, 3] = 9, 4
    np.save(path, reads)
    twin.make(root / "model", root / "otro", 2 * twin.table_of(root / "model")[1], say=lambda _: None)
    (info,) = (root / "otro").glob("*.json")
    assert sorted(x[:2] for x in json.loads(info.read_text())["held"]) == [[1, 3], [2, 5]]


@pytest.fixture
def alone(made, monkeypatch):
    """Un equipo con dos SSD y un modelo que no cabe en la RAM."""
    root, words = made
    monkeypatch.setattr(twin, "ENOUGH", 1)
    monkeypatch.setattr(twin, "KEEP_FREE", 0)
    place = root / "otro"
    twin.adjust(velocidades={str(place): [2.0, 2.5, 4.4]})

    def auto(stop=lambda: False, **kw):
        said = []
        result = twin.auto(root / "model", say=said.append, stop=stop, **{**dict(candidates=[place], ram=1), **kw})
        return result, said

    return root, words, auto, place


def test_everything_is_done_alone(alone):
    root, words, auto, place = alone
    result, said = auto()
    assert result["estado"] == "lista" and said and result["ahorro"] > 0.1
    got, second, total = play(root)
    assert got == words and 0 < second < total
    assert auto()[1] == []  # ya está bien: no vuelve a escribir


def test_it_says_why_it_does_nothing(alone, monkeypatch):
    root, words, auto, place = alone
    assert auto(ram=10**12)[0]["estado"] == "no"
    assert auto(candidates=[])[0]["estado"] == "no"
    twin.adjust(velocidades={str(place): [2.0, 2.0, 2.1]})  # dos particiones del mismo disco
    assert auto()[0]["estado"] == "no"
    twin.adjust(velocidades={str(place): [2.0, 2.5, 4.4]})
    monkeypatch.setattr(twin, "KEEP_FREE", 10**15)
    assert auto()[0]["estado"] == "espacio"
    monkeypatch.setattr(twin, "ENOUGH", 10**9)
    assert auto()[0]["estado"] == "aprende"
    assert not twin.copies()


def test_stopping_halfway_is_safe_and_continues_later(alone, monkeypatch):
    root, words, auto, place = alone
    monkeypatch.setattr(twin.Copy, "BATCH", 1)
    calls = iter([False, False, False, True])
    assert auto(stop=lambda: next(calls, True))[0]["estado"] == "a medias"
    assert twin.Copy(root / "model", place).count()[0] == 3
    got, second, _ = play(root)
    assert got == words and second > 0
    assert auto()[0]["estado"] == "lista"
    assert twin.Copy(root / "model", place).count()[0] > 3
    assert play(root)[0] == words


def test_a_full_disk_shrinks_and_then_removes_the_copy(alone, monkeypatch):
    root, words, auto, place = alone
    size = auto()[0]["bytes"]
    real = twin.shutil.disk_usage
    monkeypatch.setattr(twin, "DANGER", 10**15)
    monkeypatch.setattr(twin.shutil, "disk_usage", lambda p: real(p)._replace(free=10**12))
    monkeypatch.setattr(twin, "KEEP_FREE", 10**12 + size // 2)
    monkeypatch.setattr(twin, "LEAST", 0)
    result, _ = auto()
    assert result["estado"] == "lista" and size * 0.3 < result["bytes"] <= size // 2
    assert play(root)[0] == words
    monkeypatch.setattr(twin, "LEAST", 10**15)
    result, _ = auto()
    assert result["estado"] == "espacio" and not list(place.glob("*.bin")) and not twin.copies()
    assert play(root)[:2] == (words, 0)


def test_changes_of_habit_renew_only_what_pays_off(alone):
    root, words, auto, place = alone
    copy = twin.Copy(root / "model", place)
    reads = np.zeros_like(np.load(twin.history(root / "model")))
    reads[0, :6] = 10
    copy.update(reads, 6 * copy.slot, say=lambda _: None)
    before = {tuple(x[:2]) for x in copy.held}
    reads[1, :6] = 11  # apenas más: no compensa escribir
    copy.update(reads, 6 * copy.slot, say=lambda _: None)
    assert {tuple(x[:2]) for x in copy.held} == before
    reads[2, :3] = 40
    copy.update(reads, 6 * copy.slot, say=lambda _: None)
    now = {tuple(x[:2]) for x in copy.held}
    assert {(2, 0), (2, 1), (2, 2)} <= now and len(now & before) == 3
    copy.update(reads, 2 * copy.slot, say=lambda _: None)  # menos sitio
    assert copy.count()[0] == 2 and copy.data.stat().st_size == 2 * copy.slot
    assert play(root)[0] == words


def test_a_bad_disk_is_noticed(alone, monkeypatch):
    root, words, auto, place = alone
    crc = twin.zlib.crc32
    monkeypatch.setattr(twin.zlib, "crc32", lambda b, calls=[0]: (calls.__setitem__(0, calls[0] + 1), crc(b) + (calls[0] == 3))[1])  # noqa: B006
    with pytest.raises(OSError, match="no coincide"):
        auto()
    monkeypatch.undo()
    monkeypatch.setenv("KIBO_DATOS", str(root / "datos"))
    assert play(root)[0] == words


def test_disks_of_this_computer():
    from kiboengine.core import disks

    assert all(place.name == "KiboEngine-copia" for place in disks.others("."))
