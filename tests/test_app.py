"""La aplicación de escritorio de punta a punta: servidor, conversación, trabajos, descargas y seguridad."""

import base64
import io
import json
import os
import platform
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from kiboengine.app import jobs, library, machine
from kiboengine.app import server as web

ROOT = Path(__file__).parents[1]
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Client:
    def __init__(self, server):
        self.port, self.app = server.server_address[1], server.RequestHandlerClass.app

    def raw(self, path, body=None, method=None, **headers):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data, headers, method=method)
        return OPEN.open(request, timeout=120)

    def __call__(self, path, body=None, method=None, **headers):
        try:
            with self.raw(path, body, method, **headers) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def events(self, path, body):
        with self.raw(path, body) as r:
            for line in r:
                if line.startswith(b"data: "):
                    yield line[6:].strip().decode()


@pytest.fixture
def client(tmp_path):
    server = web.serve(tmp_path, 0)
    server.RequestHandlerClass.app.machine.fixed.update(ram_gb=16.5, avx2=True)  # las pruebas no dependen del equipo
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Client(server)
    server.RequestHandlerClass.app.close()
    server.shutdown()
    server.server_close()


def until(check, limit=60):
    end = time.time() + limit
    while time.time() < end:
        if value := check():
            return value
        time.sleep(0.05)
    raise AssertionError("No ocurrió a tiempo")


def test_every_reference_in_the_report_exists():
    folder = Path(web.__file__).parent / "web"
    page, code = ((folder / f"investigacion.{kind}").read_text(encoding="utf-8") for kind in ("html", "js"))
    listed = len(re.findall(r'^    \["', code, re.M))
    assert {int(n) for n in re.findall(r'href="#r(\d+)"', page)} == set(range(1, listed + 1))
    for name in re.findall(r'<(?:figure|table) id="([^"]+)"', page):
        assert f'"{name}"' in code
    for name in re.findall(r'data-fig="([^"]+)"', page):
        assert f'<figure id="{name}"' in page
    assert page.count("<table") == page.count("<caption>")
    assert "style=" not in page  # la política de la página lo bloquea


def test_only_this_computer_and_this_window(client):
    assert client("/api/estado")[0] == 200
    assert client("/api/estado", Host="malo.example")[0] == 403  # reenlace de DNS
    assert client("/api/estado", Origin="https://malo.example")[0] == 403
    assert client("/api/estado", Sec_Fetch_Site="cross-site")[0] == 403
    assert client("/api/chat/soltar", {}, Content_Type="text/plain")[0] == 400  # formulario de otra página
    for path in ("/../app.log", "/%2e%2e/app.log", "/creaciones/../app.log", "/api/conversaciones/..%2f..%2fapp"):
        assert client(path)[0] in (400, 404)
    assert client("/api/modelos/..", method="DELETE")[0] in (400, 404)
    assert client("/api/modelos/%2e%2e", method="DELETE")[0] == 400
    for name in ("app.js", "agentes.js", "tema.js", "visor.js", "estilo.css", "icono.svg", "investigacion.html", "investigacion.js", "investigacion.json"):
        with client.raw(f"/{name}") as r:
            assert r.status == 200
    with client.raw("/") as r:
        assert "default-src 'self'" in r.headers["Content-Security-Policy"] and b"KiboEngine" in r.read()


def test_conversations_are_saved(client):
    data = dict(title="Hola", model="m", messages=[dict(role="user", content="ñandú")])
    assert client("/api/conversaciones/abcdef123456", data)[0] == 200
    assert client("/api/conversaciones")[1][0]["title"] == "Hola"
    assert client("/api/conversaciones/abcdef123456")[1] == data
    client("/api/conversaciones/abcdef123456", method="DELETE")
    assert client("/api/conversaciones")[1] == []


def moe(folder, source):
    """Un modelo de expertos diminuto con el tokenizador de SmolLM2."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers", minversion="5.5")
    torch.manual_seed(0)
    cfg = tr.Qwen3MoeConfig(
        vocab_size=49152, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, num_experts=8, num_experts_per_tok=2, max_position_embeddings=512,
    )  # fmt: skip
    tr.Qwen3MoeForCausalLM(cfg).bfloat16().save_pretrained(folder)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(source / name, folder / name)


@pytest.mark.parametrize("mode", ["universal", "enjambre"])
def test_chat_streams_remembers_and_stops(client, mode):
    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    folder = client.app.library.models / "prueba"
    if mode == "universal":
        folder.mkdir()
        for f in source.iterdir():
            os.link(f, folder / f.name) if f.stat().st_dev == folder.stat().st_dev else shutil.copyfile(f, folder / f.name)
    else:
        moe(folder, source)
    card = client("/api/modelos")[1]["installed"][0]
    assert card["mode"] == mode and card["problem"] is None and (mode == "enjambre" or card["seconds_per_word"] > 0)
    first = [dict(role="user", content="What is the capital of France?")]
    events = [json.loads(e) for e in client.events("/api/chat", dict(model="prueba", messages=first, max_tokens=12))]
    done = events[-1]["done"]
    said = "".join(e.get("text", "") for e in events)
    assert events[0].get("loading") and 1 <= done["tokens"] <= 12
    if mode == "universal":
        assert "Paris" in said
    # Segundo turno: con expertos solo se procesa lo nuevo, y da lo mismo que leerlo todo.
    more = [*first, dict(role="assistant", content=said), dict(role="user", content="And of Spain?")]
    again = [json.loads(e) for e in client.events("/api/chat", dict(model="prueba", messages=more, max_tokens=12))]
    if mode == "enjambre":
        assert again[-1]["done"]["used"] > done["used"]
    # API de OpenAI, con y sin stream.
    status, answer = client("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=12))
    assert status == 200 and answer["choices"][0]["message"]["content"] == said
    parts = list(client.events("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=12, stream=True)))
    assert parts[-1] == "[DONE]"
    assert "".join(json.loads(p)["choices"][0]["delta"].get("content", "") for p in parts[:-1]) == said
    assert client("/v1/models")[1]["data"][0]["id"] == "prueba"
    # Con temperatura, la misma semilla da lo mismo.
    drawn = [client("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=12, temperature=1.5, seed=s))[1]["choices"][0] for s in (1, 1, 2)]
    assert drawn[0] == drawn[1] != drawn[2]
    cut = client("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=2))[1]["choices"][0]
    assert cut["finish_reason"] == "length" and said.startswith(cut["message"]["content"])
    assert client("/v1/chat/completions", dict(model="prueba", messages=first, temperature=9))[0] == 400
    # Cambiar de modo recarga el modelo y responde lo mismo. Sin pedirlo, se conserva.
    for pace in ("ultra", "tranquilo"):
        until(lambda: client("/api/estado")[1]["chat"]["state"] == "listo")
        parts = [json.loads(e) for e in client.events("/api/chat", dict(model="prueba", messages=first, max_tokens=12, pace=pace))]
        assert "".join(e.get("text", "") for e in parts) == said
        assert client("/api/estado")[1]["chat"]["pace"] == pace
    assert client("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=12))[0] == 200
    assert client("/api/estado")[1]["chat"]["pace"] == "tranquilo"
    assert client("/api/chat", dict(model="prueba", messages=first, pace="turbo"))[0] == 400
    # Detener, y también cerrar la conexión a medias, dejan el modelo listo.
    stream = client.events("/api/chat", dict(model="prueba", messages=[dict(role="user", content="Tell me a long story")], max_tokens=400))
    next(stream)
    client("/api/chat/parar", {})
    assert json.loads(list(stream)[-1])["done"]["tokens"] < 400
    with client.raw("/api/chat", dict(model="prueba", messages=[dict(role="user", content="Another long story")], max_tokens=400)) as r:
        r.readline()
    until(lambda: client("/api/estado")[1]["chat"]["state"] == "listo")
    assert client("/v1/chat/completions", dict(model="prueba", messages=first, max_tokens=12))[1]["choices"][0]["message"]["content"] == said
    assert client("/api/chat", dict(model="prueba", messages=[dict(role="assistant", content="x")]))[0] == 400
    client("/api/chat/soltar", {})
    assert client("/api/estado")[1]["chat"] is None


FAKE = """
import json, sys, time
from pathlib import Path
import imageio.v2 as imageio, numpy as np
args = sys.argv[1:]
if args[1] == "video-grande":
    out = Path(args[args.index("--output") + 1]); out.mkdir(exist_ok=True)
    prompt = args[args.index("--prompt") + 1]
    print("Loading text_encoder", flush=True)
    for step in range(1, 5):
        print(f"Paso {step}/4, capa 40/40, 1 s", flush=True)
        time.sleep(0.4 if prompt.startswith("lenta") else 0.02)
    if prompt == "mala" and not (out / "vista").exists():
        (out / "vista").write_text("x"); raise SystemExit("Memoria insuficiente")
    shade = 40 if prompt.startswith("lenta") else 200
    if "--image" in args:  # la escena arranca del color en que acabó la anterior
        first = Path(args[args.index("--image") + 1])
        assert "imagen" in args[args.index("--model") + 1]
        shade = max(20, int(imageio.imread(first)[0, 0, 0]) - 60)
    imageio.mimwrite(out / "wan.mp4", [np.full((64, 64, 3), shade, np.uint8)] * 5, fps=16)
    imageio.imwrite(out / "ultimo.png", np.full((64, 64, 3), shade, np.uint8))
    (out / "metricas.json").write_text(json.dumps(dict(status="complete")))
elif args[1] == "imagen":
    out = Path(args[args.index("--output") + 1]); out.mkdir(exist_ok=True)
    print("Leyendo la petición", flush=True); print("Paso 2/4, capa 30/60, 1 s", flush=True)
    (out / "imagen.png").write_bytes(args[args.index("--prompt") + 1].encode())
else:
    out = Path(args[args.index("--output") + 1]); out.mkdir()
    assert Path(args[2]).is_file()
    if "--atras" in args:
        assert Path(args[args.index("--atras") + 1]).is_file()
        print("Aviso: la foto de detrás no se usó porque su silueta no encaja con la forma", flush=True)
    print("Paso 5/50, 1 s por paso", flush=True)
    for n in ("modelo.glb", "vista.png", "entrada.png"): (out / n).write_bytes(b"x")
"""


@pytest.fixture
def studio(client, monkeypatch, tmp_path):
    """Cola real con generadores de mentira."""
    pytest.importorskip("imageio_ffmpeg")
    script, real = tmp_path / "fake.py", jobs.python
    script.write_text(FAKE)

    def python(*args, **kw):
        if args[0] != "kiboengine":
            return real(*args, **kw)
        return jobs.subprocess.Popen([sys.executable, str(script), *map(str, args)], **kw)

    monkeypatch.setattr(jobs, "python", python)
    monkeypatch.setattr(client.app.library, "ready", lambda name, *modes: (tmp_path, dict(id=name, name=name, mode=modes[0], kind="texto", gb=1)))
    return client


def state(client, name):
    return next(j for j in client("/api/estado")[1]["jobs"] if j["id"] == name)


def video(client, *scenes):
    status, job = client("/api/video", dict(model="w", scenes=scenes, size="832x480", frames=33, seed="7"))
    assert status == 200, job
    return job["id"]


def test_scenes_become_one_video(studio):
    import imageio.v2 as imageio

    one, two = video(studio, "a", "b", " "), video(studio, "c")
    assert state(studio, two)["status"] == "en cola"
    job = until(lambda: state(studio, two)["status"] == "listo" and state(studio, one))
    assert job["status"] == "listo" and job["options"]["scenes"] == ["a", "b"] and "video.mp4" in job["files"]
    path = studio.app.runner.get(one).folder / "video.mp4"
    with imageio.get_reader(path) as r:
        assert sum(1 for _ in r) == 10 and r.get_meta_data()["fps"] == 16
    with studio.raw(f"/creaciones/{one}/video.mp4", Range="bytes=4-11") as r:  # avanzar dentro del vídeo
        assert r.status == 206 and r.read() == path.read_bytes()[4:12]
    assert studio(f"/api/trabajos/{one}", method="DELETE")[0] == 200 and not path.exists()


def test_an_image_from_a_description(studio):
    body = dict(model="q", prompt=" un faro ", size="1664x928", seed="3")
    name = studio("/api/imagen", body)[1]["id"]
    job = until(lambda: (j := state(studio, name))["status"] == "listo" and j)
    assert job["files"] == ["imagen.png"] and job["options"]["width"] == 1664 and job["options"]["seed"] == 3
    with studio.raw(f"/creaciones/{name}/imagen.png") as r:
        assert r.read() == b"un faro"
    for wrong in (dict(prompt="  "), dict(size="9x9"), dict(pace="x")):
        assert studio("/api/imagen", {**body, **wrong})[0] == 400


def test_failure_stop_and_resume(studio):
    bad = video(studio, "a", "mala")
    job = until(lambda: (j := state(studio, bad))["status"] == "falló" and j)
    assert job["error"] == "Memoria insuficiente"
    first = (studio.app.runner.get(bad).folder / "escena-1" / "wan.mp4").stat().st_mtime_ns
    studio(f"/api/trabajos/{bad}/continuar", {})
    until(lambda: state(studio, bad)["status"] == "listo")
    assert (studio.app.runner.get(bad).folder / "escena-1" / "wan.mp4").stat().st_mtime_ns == first  # no se repite
    slow = video(studio, "lenta")
    until(lambda: state(studio, slow).get("progress", 0) > 0.1)
    assert studio("/api/chat", dict(model="m", messages=[dict(role="user", content="hola")]))[0] == 400
    assert studio(f"/api/trabajos/{slow}", method="DELETE")[0] == 400
    studio(f"/api/trabajos/{slow}/parar", {})
    until(lambda: state(studio, slow)["status"] == "detenido")
    # Un cierre a medias se nota al volver a abrir.
    studio.app.runner.get(slow).save(status="en marcha")
    other = jobs.Runner(studio.app.data, studio.app.library, lambda: None, None)
    assert other.get(slow)["status"] == "detenido"


def test_a_finished_video_continues(studio, monkeypatch, tmp_path):
    import imageio.v2 as imageio

    def frames(name):
        with imageio.get_reader(studio.app.runner.get(name).folder / "video.mp4") as r:
            return [int(f.mean()) for f in r]

    name = video(studio, "cohete")
    until(lambda: state(studio, name)["status"] == "listo")
    status, answer = studio(f"/api/trabajos/{name}/escenas", dict(scenes=["aluniza"], links=["sigue"]))
    assert status == 400 and "desde imagen" in answer["error"]  # falta el modelo, y lo dice
    card = dict(id="imagen", name="imagen", mode="video-imagen", kind="video", gb=1, problem=None)
    monkeypatch.setattr(studio.app.library, "continuer", lambda: (tmp_path / "imagen", card))
    monkeypatch.setattr(studio.app, "gpu", dict(name="RTX 3050 Ti", used=0, total=4.0, load=0))
    monkeypatch.setattr(studio.app.graphics, "version", "2.6.0+cu124")
    first = (studio.app.runner.get(name).folder / "escena-1" / "wan.mp4").stat().st_mtime_ns
    assert studio(f"/api/trabajos/{name}/escenas", dict(scenes=["aluniza"], links=["sigue"]))[0] == 200
    until(lambda: state(studio, name)["status"] == "listo")
    got = frames(name)
    assert len(got) == 9 and abs(got[0] - 200) < 6 and abs(got[-1] - 140) < 6  # el fotograma repetido no sale dos veces
    assert (studio.app.runner.get(name).folder / "escena-1" / "wan.mp4").stat().st_mtime_ns == first
    assert studio(f"/api/trabajos/{name}/escenas", dict(scenes=["otra"], links=["corte"]))[0] == 200
    until(lambda: state(studio, name)["status"] == "listo")
    assert len(frames(name)) == 14 and len(set(state(studio, name)["options"]["seeds"])) == 3
    for left in (9, 5):
        assert studio(f"/api/trabajos/{name}/quitar", {})[0] == 200
        until(lambda: state(studio, name)["status"] == "listo")
        assert len(frames(name)) == left
    assert studio(f"/api/trabajos/{name}/quitar", {})[0] == 400
    # También vale para vídeos hechos antes de esta función.
    job = studio.app.runner.get(name)
    (job.folder / "escena-1" / "ultimo.png").replace(job.folder / "escena-1" / "frame-032.png")
    job.save(options={k: v for k, v in job["options"].items() if k not in ("links", "seeds")})
    studio(f"/api/trabajos/{name}/escenas", dict(scenes=["aluniza"], links=["sigue"]))
    until(lambda: state(studio, name)["status"] == "listo")
    assert len(frames(name)) == 9
    # Y para empezar desde una imagen propia.
    raw = io.BytesIO()
    __import__("PIL.Image").Image.new("RGB", (64, 64), (220, 220, 220)).save(raw, "PNG")
    body = dict(model="w", scenes=["a"], links=["imagen"], image=base64.b64encode(raw.getvalue()).decode(), size="832x480", frames=33)
    own = studio("/api/video", body)[1]["id"]
    until(lambda: state(studio, own)["status"] == "listo")
    assert abs(frames(own)[0] - 160) < 6
    assert studio("/api/video", dict(body, links=["sigue"]))[0] == 400
    # Un minuto: doce tramos encadenados.
    long = dict(model="w", scenes=["cohete"] * 12, links=["corte"] + ["sigue"] * 11, size="832x480", frames=81)
    minute = studio("/api/video", long)[1]["id"]
    until(lambda: state(studio, minute)["status"] == "listo", 120)
    assert len(frames(minute)) == 12 * 4 + 1  # los de mentira tienen 5 fotogramas


def test_shape_from_image(studio):
    from PIL import Image

    raw = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(raw, "JPEG")
    body = dict(model="t", image=base64.b64encode(raw.getvalue()).decode(), name="taza", resolution=256)
    name = studio("/api/3d", body)[1]["id"]
    job = until(lambda: (j := state(studio, name))["status"] == "listo" and j)
    assert set(job["files"]) >= {"modelo.glb", "vista.png"} and not job["note"]
    more = studio("/api/3d", dict(body, sides=dict(atras=body["image"])))[1]["id"]
    job = until(lambda: (j := state(studio, more))["status"] == "listo" and j)
    assert job["options"]["sides"] == ["atras"] and job["note"].startswith("La foto de detrás no se usó")
    assert studio("/api/3d", dict(body, sides={"../x": body["image"]}))[0] == 400
    status, answer = studio("/api/3d", dict(body, image=base64.b64encode(b"no es una imagen").decode()))
    assert status == 400 and "imagen" in answer["error"]


def test_download_pauses_resumes_and_marks_the_folder(client, monkeypatch, tmp_path):
    script = tmp_path / "bajar.py"
    script.write_text(
        "import sys,time\nfrom pathlib import Path\nf=Path(sys.argv[2])/sys.argv[3]\n"
        "p=f/'parte.bin'\nn=p.stat().st_size if p.exists() else 0\n"
        "while n<400000:\n    p.open('ab').write(b'x'*20000); n+=20000; time.sleep(.1)\n(f/'.descarga.json').unlink()\n"
    )
    monkeypatch.setattr(jobs, "python", lambda *a, **kw: jobs.subprocess.Popen([sys.executable, str(script), *map(str, a)], **kw))
    monkeypatch.setattr(jobs.shutil, "disk_usage", lambda _: type("D", (), dict(free=500e9)))
    assert client("/api/modelos/descargar", dict(id="gpt-oss-20b"))[0] == 200
    until(lambda: client("/api/estado")[1]["downloads"].get("gpt-oss-20b", {}).get("done", 0) > 0)
    client("/api/modelos/pausar", dict(id="gpt-oss-20b"))
    until(lambda: not client("/api/estado")[1]["downloads"])
    card = client("/api/modelos")[1]["installed"][0]
    assert card["incomplete"] and card["problem"] == "La descarga no ha terminado" and card["kind"] == "texto"
    assert not client("/api/estado")[1]["download_errors"]
    assert client("/api/modelos/descargar", dict(id="gpt-oss-20b"))[0] == 200
    until(lambda: not client("/api/estado")[1]["downloads"])
    assert not (client.app.library.models / "gpt-oss-20b" / library.MARK).exists()
    monkeypatch.setattr(jobs.shutil, "disk_usage", lambda _: type("D", (), dict(free=12e9)))
    status, answer = client("/api/modelos/descargar", dict(id="gpt-oss-120b"))
    assert status == 400 and "GB" in answer["error"]
    assert client("/api/modelos/gpt-oss-20b", method="DELETE")[0] == 200
    assert client("/api/modelos")[1]["installed"] == []


def test_what_can_run_is_decided_before_downloading():
    files = ["model.safetensors"]
    assert library.judge(dict(model_type="llama", architectures=["LlamaForCausalLM"]), files) == "universal"
    assert library.repo_name("https://huggingface.co/Qwen/Qwen3-4B/tree/main?x=1") == "Qwen/Qwen3-4B"
    cases = [
        (dict(model_type="llama"), ["m.bin"], "GGUF"),
        (dict(model_type="llama", quantization_config={}, architectures=["X"]), files, "modelo de texto"),
        (dict(model_type="llama", quantization_config=dict(bits=4)), files, "cuantizada"),
        (dict(model_type="x", auto_map={"a": "b"}), files, "código"),
        (dict(model_type="deepseek_v3", n_routed_experts=256), files, "ficha"),
    ]
    for cfg, names, text in cases:
        with pytest.raises(ValueError, match=text):
            library.judge(cfg, names)
    for bad in ("nada", "../x", "a/..", ""):
        with pytest.raises(ValueError):
            library.repo_name(bad)


def test_estimates_agree_with_the_measured_speeds():
    """Medidas de docs/MOTOR.md en un PC con 16 GB de RAM y 4 GB de vídeo."""
    for plan, seconds in (
        (dict(mode="enjambre", total_gb=65.2, per_token_gb=1.9), 1 / 1.66),
        (dict(mode="enjambre", total_gb=13.8, per_token_gb=1.61), 1 / 3.75),
        (dict(mode="universal", total_gb=8.0, per_token_gb=8.0), 1 / 0.49),
    ):
        assert machine.estimate(plan, 7.5, 3.9, 2.0) == pytest.approx(seconds, rel=0.35)


def test_reasoning_is_separated_from_the_answer():
    from kiboengine.dialog import Tags

    class Tok:
        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    def split(text):
        view, out = Tags(Tok()), dict(think="", text="")
        for c in text:
            if piece := view.add(ord(c)):
                out[piece[0]] += piece[1]
        return out["think"], out["text"]

    assert split("<think>\nuno < dos</think>\n\nTres") == ("\nuno < dos", "Tres")
    view = Tags(Tok(), "Pregunta<think>\n")  # la plantilla ya abrió la etiqueta
    assert [view.add(ord(c)) for c in "a</think>b"][-1] == ("text", "b") and view.spoken
    assert split("Hola <think> no") == ("", "Hola <think> no")
    assert split("<b>x") == ("", "<b>x")


def test_library_entries_are_checked_again_when_downloading(client, monkeypatch):
    from kiboengine.app import server as web

    ids = [c["id"] for c in library.CATALOG]
    assert len(set(ids)) == len(ids) and all(c["page"].startswith("https://huggingface.co/") and c["use"] for c in library.CATALOG)
    asked, started = [], []

    def consult(repo):
        asked.append(repo)
        if "Phi" in repo or "phi" in repo:
            raise ValueError("Su autor pide aceptar una licencia")
        return dict(library.text("x", repo, 8.1, ""), mode="universal")

    monkeypatch.setattr(web, "consult", consult)
    monkeypatch.setattr(client.app.downloads, "start", started.append)
    monkeypatch.setitem(client.app.machine.fixed, "ram_gb", 32.0)
    assert client("/api/modelos/descargar", dict(id="Qwen3-8B"))[0] == 200
    assert asked == ["Qwen/Qwen3-8B"] and started[0]["name"] == "Qwen3 8B" and started[0]["gb"] == 8.1
    assert client("/api/modelos/descargar", dict(id="phi-4"))[0] == 400 and len(started) == 1


def test_templates_that_mark_what_the_model_wrote(tmp_path):
    from kiboengine.swarm import chat

    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{% if m.role == 'assistant' %}{% generation %}[{{ m.content }}]{% endgeneration %}{% else %}{{ m.content }}{% endif %}{% endfor %}", encoding="utf-8")
    assert chat(tmp_path, "c", "low", [dict(role="user", content="a"), dict(role="assistant", content="b")]) == "a[b]c"


def pc(ram, vram=0.0, disk=2.0, avx2=True):
    return dict(ram_gb=ram, vram_gb=vram, disk_gb_s=disk, avx2=avx2)


def test_each_computer_gets_its_own_answer():
    """El mismo catálogo en cinco equipos distintos."""
    cards = {c["id"]: c for c in library.CATALOG}

    def look(machine_, ram_free):
        out = []
        for c in library.CATALOG:
            each = machine.estimate(c, ram_free, machine_["vram_gb"], machine_["disk_gb_s"]) if c["kind"] == "texto" else None
            level, reason = machine.verdict(c, machine_, each)
            assert bool(reason) == (level != "bien")
            out.append({**c, "level": level, "seconds_per_word": each})
        return {c["id"]: c["level"] for c in out if not c.get("check")}, machine.recommend([c for c in out if c["kind"] == "texto" and not c.get("check")])

    mine, best = look(pc(16.5, 4), 8)
    assert set(mine.values()) == {"bien"} and best == "gpt-oss-120b"
    small, best = look(pc(8.4), 4)  # portátil de 8 GB sin NVIDIA
    assert small[library.WAN14] == "no" and small["TripoSG"] == "lento" and small["OLMoE-1B-7B-0924-Instruct"] == "bien"
    assert best in ("Qwen_Qwen3.6-35B-A3B-Q4_K_M", "gemma-4-26B-A4B-it-qat-q4_0-gguf", "gpt-oss-20b", "OLMoE-1B-7B-0924-Instruct")
    tiny, best = look(pc(4.2), 1.5)
    light = {"whisper-base", *(c["id"] for c in library.CATALOG if c.get("engine") == "sonido")}  # los de voz caben casi en cualquier equipo
    assert tiny["whisper-base"] == "bien" and {v for k, v in tiny.items() if k not in light} == {"no"} and best is None
    slow, _ = look(pc(16.5, 4, disk=0.15), 8)  # disco mecánico
    assert slow["gpt-oss-120b"] == slow[library.WAN14] == "lento"
    old, _ = look(pc(32, 12, avx2=False), 20)
    assert set(old.values()) == {"no"}
    fast = machine.estimate(cards["gpt-oss-120b"], 24, 12, 6.0)
    assert fast < 0.5 * machine.estimate(cards["gpt-oss-120b"], 4, 0, 1.0)


def test_limits_are_enforced_by_the_server(client, monkeypatch):
    client.app.machine.fixed["ram_gb"] = 4.2
    status, answer = client("/api/modelos/descargar", dict(id="gpt-oss-120b"))
    assert status == 400 and "RAM" in answer["error"]
    data = client("/api/modelos")[1]
    assert data["best"] is None and {c["level"] for c in data["catalog"] if c["id"] != "whisper-base" and c.get("engine") != "sonido"} == {"no"} and data["machine"]["disk_gb_s"] is None


def test_disk_is_measured_once_with_real_weights(client):
    folder = client.app.library.models / "m"
    folder.mkdir()
    (folder / "pesos.safetensors").write_bytes(os.urandom(2**20) * 210)
    speed = client("/api/modelos")[1]["machine"]["disk_gb_s"]
    assert speed > 0 and machine.Machine(client.app.home, client.app.library.models).disk == speed


def test_graphics_component_matches_the_card(client, monkeypatch, tmp_path):
    from kiboengine.app import components

    assert components.choose(None)[:2] in (("2.6.0", None), ("2.6.0+cpu", components.OFFICIAL + "cpu"))  # sin NVIDIA, la versión pequeña
    assert "cu124" in components.choose(dict(name="RTX 3050 Ti", total=4.0))[1]
    assert "cu128" in components.choose(dict(name="RTX 5070 Ti", total=16.0))[1]
    app, calls = client.app, []
    app.graphics.version = None
    app.gpu = dict(name="RTX 3050 Ti", used=0, total=4.0, load=0)
    app.machine.fixed["ram_gb"] = 32
    monkeypatch.setattr(app.library, "ready", lambda name, *modes: (tmp_path, dict(id=name, name=name, mode=modes[0], kind="video", gb=1)))
    body = dict(model="w", scenes=["x"], size="832x480", frames=33)
    assert "componente" in client("/api/video", body)[1]["error"]
    script = tmp_path / "pip.py"
    script.write_text("import sys,time; time.sleep(.3); sys.exit(int('mal' in sys.argv))")

    def fake(*args, **kw):
        calls.append(args)
        return jobs.subprocess.Popen([sys.executable, str(script)], **kw)

    monkeypatch.setattr(components, "python", fake)
    monkeypatch.setattr(components, "installed", lambda: "2.6.0+cu124")
    monkeypatch.setattr(components.shutil, "disk_usage", lambda _: type("D", (), dict(free=90e9)))
    assert client("/api/componente", {})[0] == 200
    assert client("/api/estado")[1]["graphics"]["installing"] and app.busy()
    until(lambda: not client("/api/estado")[1]["graphics"]["installing"])
    view = client("/api/estado")[1]["graphics"]
    assert view["ready"] and not view["better"] and not view["error"] and "torch==2.6.0+cu124" in calls[0]
    app.graphics.version = "2.6.0"  # la de procesador, con una NVIDIA delante
    assert client("/api/estado")[1]["graphics"]["better"]


def test_installed_copy_uses_the_chosen_folder(monkeypatch, tmp_path):
    from kiboengine.app import desktop

    chosen = tmp_path / "Mis módelos"
    (tmp_path / "carpeta.txt").write_text(f"{chosen}\r\n", encoding="utf-16")
    monkeypatch.setenv("KIBO_INSTALL", str(tmp_path))
    assert desktop.data_folder() == chosen and chosen.is_dir()
    monkeypatch.delenv("KIBO_INSTALL")
    assert desktop.data_folder() == Path.cwd()


def test_a_model_that_dies_while_loading_is_explained(client, monkeypatch, tmp_path):
    script = tmp_path / "muere.py"
    script.write_text("import time; time.sleep(1.2)")
    monkeypatch.setattr(jobs, "python", lambda *a, **kw: jobs.subprocess.Popen([sys.executable, str(script)], **kw))
    monkeypatch.setattr(client.app.library, "ready", lambda name, *m: (tmp_path, dict(id=name, name=name, mode=m[0], kind="texto", gb=1)))
    body = dict(model="m", messages=[dict(role="user", content="hola")])
    assert "memoria" in json.loads(list(client.events("/api/chat", body))[-1])["error"]
    assert "memoria" in json.loads(list(client.events("/v1/chat/completions", dict(body, stream=True)))[-1])["error"]["message"]
    status, answer = client("/v1/chat/completions", body)
    assert status == 400 and "memoria" in answer["error"]


def test_a_missing_or_old_driver_is_explained(client, monkeypatch):
    from kiboengine.app import components

    card = dict(name="RTX 3050 Ti", used=0, total=4.0, load=0, driver="617.42")
    assert components.driver(None, False) is None and components.driver(card) is None
    assert components.driver(dict(card, driver="528.10"))["level"] == "antiguo"
    assert ("572.61" if os.name == "nt" else "570.26") in components.driver(dict(card, name="RTX 5060", driver="566.10"))["text"]
    client.app.gpu, client.app.card = None, True
    monkeypatch.setattr(web, "read_gpu", lambda: None)
    warning = client("/api/estado")[1]["driver"]
    assert warning["level"] == "falta" and warning["link"].startswith("https://www.nvidia.com/")


def test_live_use_of_the_computer(client, monkeypatch):
    from types import SimpleNamespace as Row

    from kiboengine.app import gauge

    first = client("/api/medidor")[1]
    assert 0 <= first["cpu"] <= 100 and 0 < first["ram"]["used"] < first["ram"]["total"] and first["gpu"] is None
    g, done = gauge.Gauge(client.app.home, every=0.05), Row(read_bytes=0, write_bytes=0)
    monkeypatch.setattr(gauge, "drives", lambda _: {"PhysicalDrive1": "D: E:", "PhysicalDrive9": "X:"})
    monkeypatch.setattr(gauge.psutil, "disk_io_counters", lambda perdisk: dict(PhysicalDrive1=Row(**vars(done))))
    assert g.read()["disks"] == [dict(name="D: E:", read=0, write=0)]
    done.read_bytes += 10**8
    assert g.read()["disks"][0]["read"] == 0  # aún no toca medir otra vez
    time.sleep(0.1)
    assert 1e8 < g.read()["disks"][0]["read"] <= 1e9
    time.sleep(0.06)
    assert g.read()["disks"][0]["read"] == 0


def test_measuring_the_computer_gives_a_report_to_share(client, monkeypatch):
    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    moe(client.app.library.models / "prueba", source)
    monkeypatch.setattr("kiboengine.app.bench.REST", 1)
    assert client("/api/medicion", dict(model="prueba"))[0] == 200
    assert client("/api/medicion", dict(model="prueba"))[0] == 400  # de una en una
    assert "midiendo" in client("/api/chat/cargar", dict(model="prueba"))[1]["error"]
    until(lambda: not client("/api/estado")[1]["bench"]["running"], 120)
    bench = client("/api/estado")[1]["bench"]
    assert bench["error"] is None
    with client.raw(f"/mediciones/{bench['last']}.txt") as r:
        text = r.read().decode()
    assert "tokens/s" in text and "igual en las 3 pruebas" in text and web.__version__ in text
    for private in (str(Path.home()), str(client.app.home), platform.node()):
        assert private not in text
    assert client("/mediciones/..%2fapp.log")[0] in (400, 404)
    # Detenerla no deja informe ni error, y el PC queda libre.
    client("/api/medicion", dict(model="prueba"))
    client("/api/medicion/parar", {})
    until(lambda: not client("/api/estado")[1]["bench"]["running"])
    after = client("/api/estado")[1]["bench"]
    assert after["last"] == bench["last"] and after["error"] is None and not client.app.busy()


def test_electricity_is_measured_or_declared_unknown(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("La herramienta de mentira es un guion de Linux")
    from kiboengine.app import bench, energy

    assert energy.package({"RAPL_Package0_PKG": 15000.0, "RAPL_Package0_Core0_CORE": 4000.0, "_Total": 19000.0}) == 15
    assert energy.package({"_Total": 0.0}) is None
    tool = tmp_path / "nvidia-smi"
    tool.write_text("#!/bin/sh\nwhile true; do echo '20.0, 1500'; sleep 0.05; done\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    meter, begin = energy.Meter(every=0.05), time.perf_counter()
    time.sleep(0.8)
    found = meter.mean(begin + 0.3, time.perf_counter())
    meter.close()
    assert found["gpu"] == 20 and found["cpu"] is None and meter.smi.poll() is not None
    none = dict(system=None, cpu=None, gpu=8.0, ghz=None, gpu_mhz=None, plugged=True)
    busy = dict(none, gpu=20.0, ghz=1.9)
    rows = dict(bench.electricity(dict(idle=none, runs=[dict(speed=2.0, power=dict(writing=busy))] * 3)))
    assert rows["Consumo tarjeta"].endswith("10,0 J por token, 2,8 Wh por 1.000 tokens") and "cargador" in rows["Consumo total"]
    assert rows["Reloj del procesador"].startswith("1,90 GHz") and "Consumo procesador" not in rows and "Plan de energía" not in rows
    held = dict(bench.electricity(dict(idle=none, plan=dict(limit=99, boost=0, mhz=0), runs=[dict(speed=2.0, power=dict(writing=busy))] * 3)))
    assert held["Plan de energía"] == "límite del 99 %, turbo apagado"
    assert bench.electricity({}) == []


def test_tools_travel_in_the_format_of_the_api(client, monkeypatch):
    call = dict(id="call_1", type="function", function=dict(name="clima", arguments='{"ciudad": "Quito"}'))
    card = dict(type="function", function=dict(name="clima", description="Clima", parameters=dict(type="object", properties=dict(ciudad=dict(type="string")))))
    asked = []

    class Loaded:
        def ask(self, messages, limit, effort, talk, sampling, tools):
            asked.append((messages, tools))
            yield dict(think="miro")
            if messages[-1]["role"] == "user" and tools:
                yield dict(call=call)
            else:
                yield dict(text="18 grados")
            yield dict(done=dict(tokens=5))

    monkeypatch.setattr(client.app, "load", lambda *_: Loaded())
    talk = [dict(role="user", content="¿Clima en Quito?")]
    body = dict(model="x", messages=talk, tools=[card])
    choice = client("/v1/chat/completions", body)[1]["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["tool_calls"] == [call] and choice["message"]["content"] is None
    parts = [json.loads(p)["choices"][0] for p in list(client.events("/v1/chat/completions", dict(body, stream=True)))[:-1]]
    assert [c for p in parts for c in p["delta"].get("tool_calls", [])] == [dict(call, index=0)] and parts[-1]["finish_reason"] == "tool_calls"
    more = [*talk, choice["message"], dict(role="tool", tool_call_id="call_1", content="18")]
    choice = client("/v1/chat/completions", dict(body, messages=more))[1]["choices"][0]
    assert choice["message"]["content"] == "18 grados" and choice["finish_reason"] == "stop"
    assert asked[-1][0][1]["tool_calls"] == [call] and asked[-1][1][0]["function"]["name"] == "clima"
    assert client("/v1/chat/completions", dict(body, tool_choice="none"))[1]["choices"][0]["finish_reason"] == "stop" and asked[-1][1] is None
    for wrong in (dict(tool_choice="required"), dict(functions=[card]), dict(tools=[dict(type="x")]), dict(messages=more[:2]), dict(messages=[talk[0], more[2]])):
        assert client("/v1/chat/completions", {**body, **wrong})[0] == 400


def test_opening_another_version_replaces_the_one_that_is_idle(tmp_path, monkeypatch):
    from kiboengine.app import desktop

    monkeypatch.setattr(web, "__version__", "0.1.0")
    script = (
        "import kiboengine.app.server as s, kiboengine.app.desktop as d, sys\n"
        f"s.__version__='0.1.0'; d.main(['--servidor','--port',sys.argv[1],'--home',{str(tmp_path)!r}])"
    )
    import socket
    import subprocess

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    old = subprocess.Popen([sys.executable, "-c", script, str(port)])
    try:
        state = until(lambda: desktop.alive(port))
        assert state["version"] == "0.1.0" and not desktop.working(state)
        assert desktop.working(dict(state, jobs=[dict(status="en marcha")])) and desktop.working(dict(state, downloads=dict(x=1)))
        shown = []
        monkeypatch.setattr(desktop, "window", lambda url, home: shown.append(desktop.alive(port)["version"]))
        monkeypatch.setattr(desktop, "QUIET", 0)
        desktop.main(["--port", str(port), "--home", str(tmp_path)])
        assert old.wait(20) == 0 and len(shown) == 1 and shown[0] == "0.1.0"  # la versión de ``web`` en esta prueba
    finally:
        old.kill()


def test_experimental_section_continues_a_sentence(client, tmp_path):
    if platform.machine().lower() in ("arm64", "aarch64"):
        pytest.skip("KiboMicro viene compilado para x86")
    pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.5")
    from test_swarm import fixture
    from tokenizers import Tokenizer, models, pre_tokenizers

    from kiboengine.app import micro

    if not micro.PROGRAM.exists():
        pytest.skip("Sin KiboMicro compilado")
    root = client.app.library.models / "gpt-oss-mini"
    root.parent.mkdir(parents=True, exist_ok=True)
    fixture(root)
    tok = Tokenizer(models.WordLevel({f"p{i}": i for i in range(128)}, unk_token="p0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    assert client("/api/experimental", dict(model="gpt-oss-mini", text=" ", count=8))[0] == 400
    assert client("/api/experimental", dict(model="otro", text="p3", count=8))[0] == 400
    status, answer = client("/api/experimental", dict(model="gpt-oss-mini", text="p3 p17 p5", count=8))
    assert status == 200, answer
    until(lambda: not client("/api/estado")[1]["micro"]["running"])
    view = client("/api/estado")[1]["micro"]
    assert view["error"] is None and view["made"] == 8 and len(view["said"].split()) == 8
    assert 0 < view["engine_kb"] < 200 and view["read"] == view["total"] == 3
    assert not client.app.busy() and not list((client.app.home / "kibomicro").glob("*.memoria"))


def test_gemma_thoughts_are_separated():
    from kiboengine.dialog import Thoughts

    class Tok:
        words = ["<|channel>", "<channel|>", "thou", "ght\n", "pienso", " algo", "\n", "Hola", " tú"]

        def token_to_id(self, word):
            return self.words.index(word)

        def decode(self, ids):
            return "".join(self.words[i] for i in ids if i > 1)

    view = Thoughts(Tok())
    out = [view.add(i) for i in (0, 2, 3, 4, 5, 1, 6, 7, 8)]
    assert [x for x in out if x] == [("think", "pienso"), ("think", " algo"), ("text", "Hola"), ("text", " tú")]
    view = Thoughts(Tok())
    assert [x for x in map(view.add, (7, 8)) if x] == [("text", "Hola"), ("text", " tú")]


def test_the_second_disk_is_prepared_alone_and_steps_aside(client, tmp_path, monkeypatch):
    """La aplicación lanza el repaso, cuenta lo que hace, se aparta al conversar y se puede quitar."""
    from kiboengine.core import disks, twin

    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(disks, "others", lambda folder: [])
    app = client.app
    folder = app.library.models / "prueba"
    moe(folder, source)
    app.twins.due = 0
    app.twins.tick()
    assert app.twins.running
    until(lambda: app.twins.models.get("prueba"))
    assert client("/api/estado")[1]["twins"]["models"]["prueba"]["estado"] == "no"  # cabe en la RAM
    until(lambda: not app.twins.running)
    # Con algo en marcha no empieza, y si había empezado se aparta.
    monkeypatch.setattr(app.twins, "allowed", lambda: False)
    app.twins.due = 0
    app.twins.tick()
    assert not app.twins.running
    monkeypatch.undo()
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    copy = twin.Copy(folder, tmp_path / "otro")
    copy.update(np.ones((len(copy.table), len(copy.table[0]))), 3 * copy.slot, say=lambda _: None)
    assert twin.copies()
    first = [dict(role="user", content="Hello")]
    list(client.events("/api/chat", dict(model="prueba", messages=first, max_tokens=4)))
    assert client("/api/segundo-disco", dict(auto=False))[1]["auto"] is False
    assert not twin.copies() and not list((tmp_path / "otro").glob("*")) if (tmp_path / "otro").exists() else True
    app.twins.due = 0
    app.twins.tick()
    assert not app.twins.running
    assert client("/api/segundo-disco", dict(auto=True))[1]["auto"] is True


def test_saved_readings_are_used_and_erased_with_the_conversation(client, tmp_path):
    """Un texto largo se guarda al leerlo, se reutiliza al volver a él y desaparece al borrar una conversación."""
    from kiboengine import memo

    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    app = client.app
    moe(app.library.models / "prueba", source)
    ask = lambda text: list(client.events("/api/chat", dict(model="prueba", messages=[dict(role="user", content=text)], max_tokens=4)))
    first = ask("word " * 400)
    until(lambda: memo.usage(app.memo)[1] >= 1)
    said = lambda events: "".join(json.loads(e).get("text", "") for e in events)
    ask("Hello")
    assert said(ask("word " * 400)) == said(first)
    assert client("/api/estado")[1]["memo"]["auto"] is True
    client("/api/conversaciones/0123456789ab", dict(messages=[]))
    client("/api/conversaciones/0123456789ab", method="DELETE")
    assert memo.usage(app.memo) == (0, 0)
    client("/api/lecturas", dict(auto=False))
    ask("word " * 400)
    assert memo.usage(app.memo) == (0, 0) and client("/api/estado")[1]["memo"]["auto"] is False


def test_engine_settings_from_the_window(client, tmp_path, monkeypatch):
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    first = client("/api/ajustes", {})[1]
    assert not any(k["mine"] for k in first["knobs"])
    seen = client("/api/ajustes", dict(values=dict(lecturas=2)))[1]
    assert next(k for k in seen["knobs"] if k["key"] == "lecturas")["value"] == 2
    assert not any(k["mine"] for k in client("/api/ajustes", {})[1]["knobs"])  # probar no guarda
    client("/api/ajustes", dict(values=dict(lecturas=2), save=True))
    assert [k["key"] for k in client("/api/ajustes", {})[1]["knobs"] if k["mine"]] == ["lecturas"]
    assert client("/api/ajustes", dict(values=dict(lecturas=99), save=True))[0] == 400
    assert client("/api/ajustes/medir", {})[1]["measured"]["procesador"]
    client("/api/ajustes", dict(values={}, save=True))
    assert not any(k["mine"] for k in client("/api/ajustes", {})[1]["knobs"])


def test_a_long_conversation_is_summed_up_with_a_real_model(client):
    """Con un modelo diminuto: al llenarse, resume y sigue. Lo resumido se puede ver, corregir y borrar."""
    source = ROOT / "models" / "SmolLM2-135M-Instruct"
    if not source.is_dir():
        pytest.skip("Falta SmolLM2")
    moe(client.app.library.models / "prueba", source)
    talk, messages = "0123456789ab", []
    for i in range(6):
        messages.append(dict(role="user", content=f"dato{i} " + "word " * 90))
        events = [json.loads(e) for e in client.events("/api/chat", dict(model="prueba", messages=messages, max_tokens=6, talk=talk))]
        assert "done" in events[-1], events[-1]
        messages.append(dict(role="assistant", content="".join(e.get("text", "") for e in events) or "ok"))
        if events[-1]["done"]["covered"]:
            break
    done = events[-1]["done"]
    assert 0 < done["covered"] < len(messages) and done["used"] <= done["context"]
    facts = client(f"/api/memoria/{talk}")[1]
    assert facts and facts[0]["kind"]
    client(f"/api/memoria/{talk}/{facts[0]['id']}", method="DELETE")
    assert len(client(f"/api/memoria/{talk}")[1]) == len(facts) - 1
    client(f"/api/conversaciones/{talk}", dict(messages=[]))
    client(f"/api/conversaciones/{talk}", method="DELETE")
    assert client(f"/api/memoria/{talk}")[1] == [] and not client.app.hilo.search(talk, "dato0 word")
    assert client("/api/chat", dict(model="prueba", messages=messages[-1:], talk="../x"))[0] == 400


def test_the_first_time_it_measures_and_recommends(client, monkeypatch):
    """Sin modelos: mide con un archivo que borra, guarda los ajustes y recomienda. Lo real corrige lo estimado."""
    from kiboengine import tuning
    from kiboengine.app import primera

    monkeypatch.setenv("KIBO_DATOS", str(client.app.home / "datos"))
    monkeypatch.setattr(tuning.trial, "__defaults__", (2**27, 15))
    monkeypatch.setattr(tuning, "processor", lambda n, seconds=0: 30.0 * min(n, 2))
    monkeypatch.setattr(web, "read_gpu", lambda: None)
    client.app.gpu = None
    client.app.first = primera.First(client.app)
    assert client("/api/estado")[1]["first"]["needed"]
    client("/api/primera", {})
    until(lambda: not client.app.first.running)
    first, data = client("/api/estado")[1]["first"], client("/api/modelos")[1]
    assert not first["needed"] and not first["error"] and data["machine"]["measured"] and data["machine"]["disk_gb_s"] > 0
    assert not (client.app.library.models / tuning.PROBE).exists()
    assert data["machine"]["chosen"]["hilos"] <= 2  # más núcleos no calculaban más
    monkeypatch.setattr(web.shutil, "disk_usage", lambda p: type("U", (), dict(free=500e9, total=900e9, used=0)))
    picks = client("/api/modelos")[1]["picks"]
    assert picks and len({p["id"] for p in picks}) == len(picks) <= 3
    assert picks[-1]["role"] in ("capaz", "equilibrado")
    # Una respuesta de verdad, el doble de lenta que lo estimado: ese modelo pasa a lo medido y los demás se corrigen.
    one, other = picks[0], picks[-1]
    client.app.heard(type("C", (), dict(id=one["id"], pace="normal")), dict(speed=0.5 / one["seconds_per_word"], tokens=90))
    client.app.heard(type("C", (), dict(id=other["id"], pace="normal")), dict(speed=99, tokens=5))  # demasiado corta
    after = {c["id"]: c for c in client("/api/modelos")[1]["catalog"]}
    assert after[one["id"]]["known"] and abs(after[one["id"]]["seconds_per_word"] / one["seconds_per_word"] - 2) < 0.1
    assert other is one or (not after[other["id"]]["known"] and after[other["id"]]["seconds_per_word"] > 1.5 * other["seconds_per_word"])
    # Otra memoria: es otro equipo.
    kept = tuning.saved()
    kept["medido"]["equipo"][1] += 16
    tuning.keep(kept)
    client.app.first.look()
    assert client.app.first.changed
    client("/api/primera", dict(skip=True))
    assert not client("/api/estado")[1]["first"]["needed"]


def test_stopping_the_first_measurement_leaves_nothing(client, monkeypatch):
    from kiboengine import tuning
    from kiboengine.app import primera

    monkeypatch.setenv("KIBO_DATOS", str(client.app.home / "datos"))
    client.app.first = primera.First(client.app)
    client("/api/primera", {})
    assert client("/api/chat/cargar", dict(model="x"))[0] == 400  # mientras tanto no se usa nada más
    client("/api/primera", dict(stop=True))
    until(lambda: not client.app.first.running)
    assert client.app.first.needed and not client.app.first.error and "medido" not in tuning.saved()
    assert not (client.app.library.models / tuning.PROBE).exists()


def test_three_models_with_their_role():
    def card(name, seconds, gb=10, level="bien"):
        return dict(id=name, seconds_per_word=seconds, gb=gb, level=level)

    def names(*args):
        return [(role, c["id"]) for role, c in machine.three(*args)]

    some = [card("a", 0.5), card("b", 0.1), card("c", 0.07), card("d", 0.3)]
    assert names(some, 100) == [("rapido", "c"), ("equilibrado", "b"), ("capaz", "a")]
    assert names(some[:2], 100) == [("equilibrado", "b"), ("capaz", "a")]
    assert names([card("a", 0.5), card("b", 0.05), card("c", 0.07, 8), card("d", 0.08, 5)], 100) == [("ligero", "d"), ("equilibrado", "b"), ("capaz", "a")]
    assert names([card("x", 9)], 100) == [("equilibrado", "x")]
    assert names(some, 15) == [] and names(some, 15, ["b"]) == [("equilibrado", "b")]
    assert names([card("n", 0.1, level="no")], 100) == []


def test_sin_identificadores_repetidos():
    """Dos elementos con el mismo id dejan sin efecto al segundo: así dejó de funcionar el botón de la foto en 3D."""
    import re
    from collections import Counter
    from pathlib import Path

    import kiboengine

    page = (Path(kiboengine.__file__).parent / "app/web/index.html").read_text(encoding="utf-8")
    assert not [k for k, n in Counter(re.findall(r'\bid="([^"]+)"', page)).items() if n > 1]


def test_acceso_directo_y_tarjeta_en_linux(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Solo en Linux")
    from kiboengine.app import linux

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "datos"))
    monkeypatch.setenv("APPIMAGE", "/home/ana/Mis cosas/Kibo 100%.AppImage")
    text = Path(linux.shortcut(tmp_path / "casa")).read_text(encoding="utf-8")
    assert f'Exec="/home/ana/Mis cosas/Kibo 100%%.AppImage" "--home" "{tmp_path / "casa"}"' in text
    assert (tmp_path / "datos/icons/hicolor/scalable/apps/kiboengine.svg").is_file()
    for name, vendor, kind in (("a", "0x8086", "0x030000"), ("b", "0x10de", "0x040300")):  # Intel, y el audio de una NVIDIA
        (tmp_path / "pci" / name).mkdir(parents=True)
        (tmp_path / "pci" / name / "vendor").write_text(vendor)
        (tmp_path / "pci" / name / "class").write_text(kind)
    assert not linux.nvidia_card(tmp_path / "pci")
    (tmp_path / "pci/b/class").write_text("0x030200")
    assert linux.nvidia_card(tmp_path / "pci")
