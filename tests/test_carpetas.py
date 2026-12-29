"""Buscar modelos que ya están en el PC y cambiar la carpeta de las descargas."""

import json
import os
import shutil

import pytest

pytest.importorskip("safetensors")

from test_app import client, until  # noqa: E402,F401
from test_general import small  # noqa: E402

from kiboengine.app import finder  # noqa: E402
from kiboengine.app.library import Library  # noqa: E402


def gguf(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    small(path)
    return path


@pytest.fixture
def pc(tmp_path):
    """Un disco con un modelo suelto, uno de Ollama, uno incompleto y un proyector de imagen."""
    root = tmp_path / "disco"
    loose = gguf(root / "LM Studio/autor/modelo-Q4_K_M.gguf")
    shutil.copy(loose, root / "LM Studio/autor/mmproj-modelo.gguf")
    (root / "roto-Q4.gguf").write_bytes(loose.read_bytes()[:200])
    store = root / ".ollama/models"
    blob = store / "blobs" / ("sha256-" + "ab" * 32)
    blob.parent.mkdir(parents=True)
    shutil.copy(loose, blob)
    tag = store / "manifests/registry.ollama.ai/library/chico/8b"
    tag.parent.mkdir(parents=True)
    tag.write_text(json.dumps(dict(layers=[dict(mediaType="application/vnd.ollama.image.model", digest=blob.name.replace("-", ":", 1))])))
    return root


def search(client, folder):  # noqa: F811
    client.app.finder.least = 100
    assert client("/api/buscar", dict(pick=True, folder=str(folder)))[0] == 200
    until(lambda: client("/api/buscar")[1]["ended"])
    return client("/api/buscar")[1]


def test_finds_and_adds_without_copying(client, pc):  # noqa: F811
    got = search(client, pc)
    assert {c["id"] for c in got["found"]} == {"modelo-Q4_K_M", "chico-8b"} and got["unfit"] == 1
    assert client("/api/buscar/anadir", dict(ids=["modelo-Q4_K_M", "chico-8b"]))[0] == 200
    have = {c["id"]: c for c in client("/api/modelos")[1]["installed"]}
    assert have.keys() == {"modelo-Q4_K_M", "chico-8b"} and all(c["linked"] and c["mode"] == "general" for c in have.values())
    assert sum(p.stat().st_size for p in client.app.library.models.rglob("*") if p.is_file()) < 1000
    assert not search(client, pc)["found"]  # ya están
    assert client("/api/modelos/chico-8b", method="DELETE")[0] == 200
    assert len(list((pc / ".ollama/models/blobs").iterdir())) == 1  # el archivo del usuario sigue
    assert [c["id"] for c in search(client, pc)["found"]] == ["chico-8b"]
    assert client("/api/buscar", dict(pick=True, folder=str(pc / "nada")))[0] == 400
    assert client("/api/buscar/anadir", dict(ids=["../x"]))[0] == 400


def test_models_that_are_not_for_text_are_named_but_not_offered(tmp_path):
    from test_swarm import fixture

    from kiboengine.run import inspect

    (tmp_path / "otros").mkdir()
    voice = tmp_path / "otros/whisper"
    fixture(voice)
    cfg = dict(model_type="whisper", architectures=["WhisperForConditionalGeneration"])
    (voice / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="no es un modelo de texto"):
        inspect(voice)
    look = finder.Finder(Library(tmp_path / "models"), least=1)
    look.run([tmp_path / "otros"])
    assert not look.found and look.view()["others"] == ["whisper"]


def test_whole_folder_outside(tmp_path):
    from test_swarm import fixture

    (tmp_path / "otros").mkdir()
    fixture(tmp_path / "otros/mini")
    library = Library(tmp_path / "models")
    look = finder.Finder(library, least=1)
    look.run([tmp_path / "otros"])
    assert list(look.found) == ["mini"] and look.found["mini"]["mode"] == "enjambre"
    look.take(["mini"])
    folder, card = library.ready("mini", "enjambre")
    assert folder == (tmp_path / "otros/mini").resolve() and card["linked"]
    shutil.rmtree(folder)
    assert "Ya no está" in library.installed()[0]["problem"]


def test_changes_folder_and_keeps_the_old_one(client, tmp_path):  # noqa: F811
    old = client.app.library.models
    gguf(old / "viejo/viejo.gguf")
    new = tmp_path / "otro disco"
    status, places = client("/api/carpetas", dict(folder=str(new)))
    assert status == 200 and places["current"] == str(new.resolve()) and places["others"][0]["path"] == str(old)
    gguf(new / "nuevo/nuevo.gguf")
    assert {c["id"] for c in client("/api/modelos")[1]["installed"]} == {"viejo", "nuevo"}
    assert client.app.library.path("viejo") == old / "viejo" and client.app.library.path("otro").parent == new.resolve()
    again = Library(old, client.app.home / "carpetas.json")  # al volver a abrir
    assert again.models == new.resolve() and len(again.installed()) == 2
    third = tmp_path / "otra"
    client("/api/carpetas", dict(folder=str(third)))
    assert len(client("/api/modelos")[1]["installed"]) == 2
    client("/api/carpetas", dict(forget=str(new.resolve())))
    assert [c["id"] for c in client("/api/modelos")[1]["installed"]] == ["viejo"] and (new / "nuevo/nuevo.gguf").exists()
    assert client("/api/carpetas", dict(folder="suelta"))[0] == 400


def test_takes_another_installation_and_survives_a_missing_disk(tmp_path):
    (tmp_path / "KiboEngine/models").mkdir(parents=True)
    library = Library(tmp_path / "models", tmp_path / "carpetas.json")
    assert library.move(tmp_path / "KiboEngine") == (tmp_path / "KiboEngine/models").resolve()
    (tmp_path / "archivo").touch()
    (tmp_path / "carpetas.json").write_text(json.dumps(dict(descargas=str(tmp_path / "archivo/x"), otras=[])))
    library = Library(tmp_path / "models", tmp_path / "carpetas.json")
    assert library.models == tmp_path / "models" and library.places()["lost"]


@pytest.mark.skipif(os.name == "nt", reason="crear enlaces pide permisos en Windows")
def test_does_not_follow_links(client, pc):  # noqa: F811
    (pc / "vuelta").symlink_to(pc, target_is_directory=True)
    assert len(search(client, pc)["found"]) == 2
