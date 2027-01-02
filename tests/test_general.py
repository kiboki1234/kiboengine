"""El modo general: cualquier GGUF, con un llama.cpp de mentira que habla como el de verdad."""

import io
import json
import os
import struct
import sys
import threading
import types
import zipfile

import pytest

from kiboengine import Engine, general
from kiboengine.app import library
from kiboengine.core.store import LINK, gguf_file
from kiboengine.run import inspect

FAKE = r'''#!{python}
import json, sys, time, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
if "--list-devices" in args:
    with open(sys.argv[0] + ".veces", "a") as f: f.write(os.environ.get("VK_LOADER_DRIVERS_SELECT", "todas") + " ")
    if os.environ.get("ATASCO", "-") in os.environ.get("VK_LOADER_DRIVERS_SELECT", "todas"): time.sleep(60)
    sys.exit(0)
model = args[args.index("--model") + 1]
if "rara" in model:
    print("error loading model architecture: unknown model architecture: 'marciano'", flush=True); sys.exit(1)
print("load_tensors: offloaded 7/9 layers to GPU", flush=True)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        said = body["messages"][-1]["content"]
        if self.headers["Authorization"] != "Bearer " + os.environ["LLAMA_API_KEY"]:
            self.send_response(401); self.end_headers(); return
        if said == "largo":
            self.send_response(400); self.end_headers()
            self.wfile.write(json.dumps(dict(error=dict(type="exceed_context_size_error", message="no"))).encode()); return
        self.send_response(200); self.end_headers()
        def tell(n, **delta):
            self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=delta)], timings=dict(cache_n=5, prompt_n=10, predicted_n=n))).encode() + b"\n\n"); self.wfile.flush()
        self.wfile.write(b'data: {{"choices": [], "prompt_progress": {{"processed": 5, "total": 10}}}}\n\n')
        if said == "eterno":
            for i in range(1, 4000):
                tell(i, content="a "); time.sleep(0.01)
        elif body.get("tools") and said == "suma":
            tell(1, tool_calls=[dict(index=0, id="x1", function=dict(name="sumar", arguments='{{"a": 2,'))])
            tell(2, tool_calls=[dict(index=0, function=dict(arguments=' "b": 3}}'))])
        else:
            tell(1, reasoning_content="pienso")
            tell(4, content="Hola")
            tell(5, content=" " + str(said) + str(body["temperature"]))
        self.wfile.write(b"data: [DONE]\n\n")
ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()
'''


def gguf(path, facts, tensors, start=0):
    """Un GGUF con pesos de cero. ``tensors``: nombre -> (forma, tipo, bytes)."""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()  # noqa: E731
    out = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(facts))
    for k, v in facts.items():
        out += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    at = 0
    for name, (shape, kind, size) in tensors.items():
        out += text(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", n) for n in shape[::-1]) + struct.pack("<IQ", kind, at)
        at += -(-size // 32) * 32
    out += bytes(-len(out) % 32)
    path.write_bytes(out + bytes(at))
    return path


def small(path, arch="marte", experts=0, **more):
    facts = {"general.architecture": arch, f"{arch}.block_count": 2, f"{arch}.embedding_length": 64, f"{arch}.attention.head_count": 4, f"{arch}.context_length": 8192, "tokenizer.chat_template": "{{ tools }}", **more}
    tensors = {"token_embd.weight": ((10, 64), 23, 3200)}  # un formato que el motor propio no conoce
    if experts:
        facts |= {f"{arch}.expert_count": experts, f"{arch}.expert_used_count": 2}
        tensors["blk.0.ffn_up_exps.weight"] = ((experts, 8, 64), 23, 32000)
    return gguf(path, facts, tensors)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("el programa de mentira es un script")
    program = tmp_path / "llama-server"
    program.write_text(FAKE.format(python=sys.executable))
    program.chmod(0o755)
    monkeypatch.setenv("KIBO_LLAMA", str(program))
    monkeypatch.setenv("KIBO_DATOS", str(tmp_path / "datos"))
    return program


def test_any_format_and_family_can_be_studied(tmp_path):
    s = general.study(small(tmp_path / "a.gguf", experts=8))
    assert (s["total"], s["word"]) == (35200, 3200 + 32000 // 4) and s["token_bytes"] == 2 * 4 * 32 * 2 and s["tools"]
    mixed = small(tmp_path / "mixta.gguf", **{"marte.full_attention_interval": 2})
    assert general.study(mixed)["token_bytes"] == s["token_bytes"] // 2
    folder = tmp_path / "m"
    folder.mkdir()
    small(folder / "a.gguf")
    assert inspect(folder)["mode"] == "general" and inspect(tmp_path / "a.gguf")["mode"] == "general"
    small(tmp_path / "clip.gguf", "clip")
    small(tmp_path / "busca.gguf", "bert", **{"bert.pooling_type": 1})
    (tmp_path / "corto.gguf").write_bytes((tmp_path / "a.gguf").read_bytes()[:300])
    for name, text in (("clip", "no es un modelo de texto"), ("busca", "no conversa"), ("corto", "incompleto|Cabecera")):
        with pytest.raises(ValueError, match=text):
            general.study(tmp_path / f"{name}.gguf")


def test_models_in_several_parts(tmp_path):
    first = small(tmp_path / "m-00001-of-00002.gguf")
    with pytest.raises(ValueError, match="Falta una parte"):
        general.study(first)
    gguf(tmp_path / "m-00002-of-00002.gguf", {"split.no": 1}, {"blk.1.x": ((10, 64), 23, 6400)})
    assert gguf_file(tmp_path) == first and general.study(first)["total"] == 9600


def test_the_split_depends_on_this_machine(tmp_path):
    s = dict(general.study(small(tmp_path / "a.gguf")), total=10e9, token_bytes=2**17, trained=131072)
    pc = lambda free, vram=0.0, ram=16.0: dict(cores=8, ram=ram, free=free, card="x" if vram else None, vram=vram, volume="/")  # noqa: E731
    args, setup = general.arrange("m", s, pc(13), chosen={})
    assert setup["where"] == "RAM" and "--no-repack" not in args and "--moe-cache-fit" not in args
    assert setup["context"] == 16384  # con 32.768 la conversación pasaría de un sexto de la RAM
    args, setup = general.arrange("m", s, pc(6), chosen={})
    assert setup["where"] == "RAM y disco" and "--no-repack" in args and 2 * 2**30 <= setup["most"] < 6 * 2**30
    assert [general.arrange("m", dict(s, total=40e9), pc(13), pace, chosen={})[1]["most"] / 2**30 for pace in ("tranquilo", "normal")] == pytest.approx([4.8, 8])
    assert general.arrange("m", s, pc(6, 24.0, 32.0), chosen={})[1]["where"] == "tarjeta"
    experts = dict(s, experts=64, used=4)
    args = general.arrange("m", experts, pc(13, 4.0), chosen={})[0]
    assert "--moe-cache-fit" in args and args[args.index("--moe-cache-cpu-share") + 1] == "0.95"
    args, _ = general.arrange("m", experts, pc(13, 4.0), chosen=dict(tarjeta=False, hilos=3, contexto=65536))
    assert args[args.index("--device") + 1] == "none" and args[args.index("--threads") + 1] == "3" and args[args.index("--ctx-size") + 1] == "65536"
    assert "--device" not in general.arrange("m", s, pc(13), chosen={})[0]  # sin NVIDIA puede haber una AMD o una Intel


def test_a_conversation(tmp_path, fake):
    small(tmp_path / "a.gguf")
    seen = []
    with Engine(tmp_path / "a.gguf", on_progress=seen.append) as e:
        reply = e.chat("tú")
        assert (reply.text, reply.thinking) == ("Hola tú0", "pienso") and reply.stats["tokens"] == 5 and seen == [50]
        assert e.chat("tú", temperature=0.5).text == "Hola tú0.5"
        assert e.info["used"] == 20 and "7 de 9 capas" in e.info["where"] and e.accepts_tools
        with pytest.raises(ValueError, match="no cabe"):
            _ = e.chat("largo").text

        def sumar(a: int, b: int) -> int:
            """Suma dos números."""
            return a + b

        call = e.chat("suma", tools=[sumar]).calls[0]
        assert call.name == "sumar" and call.arguments == dict(a=2, b=3)
        run = e.run("suma", [sumar])
        assert run.text.startswith("Hola 5")
        endless = e.chat("eterno")
        threading.Timer(0.4, e.stop).start()
        assert 2 < len(endless.text) < 4000
        assert e.chat("tú").text == "Hola tú0"
        process = e._chat.process
    assert process.poll() is not None


def test_a_driver_that_hangs_is_avoided(fake, monkeypatch):
    monkeypatch.setattr(general, "PATIENCE", 1.5)
    times = fake.with_name("llama-server.veces")
    assert general.way_in(fake, "RTX", "1") == "nvidia" == general.way_in(fake, "RTX", "1")
    assert times.read_text().split() == ["*nv*"]  # la segunda vez ya se sabe
    monkeypatch.setenv("ATASCO", "nv")
    assert general.way_in(fake, "RTX", "2") == "todas"
    monkeypatch.setenv("ATASCO", "")
    assert general.way_in(fake, "RTX", "3") == "ninguna" and general.way_in(fake, None, None) == "ninguna"


def test_problems_are_explained(tmp_path, fake, monkeypatch):
    small(tmp_path / "rara.gguf")
    with pytest.raises(ValueError, match="todavía no conoce la familia «marciano»"):
        Engine(tmp_path / "rara.gguf")
    monkeypatch.setenv("KIBO_LLAMA", str(tmp_path / "nada"))
    with pytest.raises(ValueError, match="Falta llama.cpp"):
        Engine(tmp_path / "rara.gguf")
    folder = tmp_path / "models/a"
    folder.mkdir(parents=True)
    small(folder / "a.gguf")
    shelf = library.Library(tmp_path / "models")
    assert "Falta llama.cpp" in shelf.installed()[0]["problem"]
    monkeypatch.setenv("KIBO_LLAMA", str(fake))
    assert shelf.installed()[0]["problem"] is None


def test_only_the_official_package_is_installed(tmp_path, monkeypatch):
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in (general.PROGRAM, "llama.dll", "llama-bench-impl.dll", "ggml-rpc.dll", "LICENSE-X", "../fuera.dll", "otro.exe"):
            z.writestr(name, "x")
    with pytest.raises(ValueError, match="no es el esperado"):
        general.unpack(archive, tmp_path / "a")
    monkeypatch.setattr(general, "DIGEST", __import__("hashlib").sha256(archive.read_bytes()).hexdigest())
    general.unpack(archive, tmp_path / "b")
    assert {p.name for p in (tmp_path / "b").iterdir()} == {general.PROGRAM, "llama.dll", "LICENSE-X", "fuera.dll", "LICENSE.txt", "VERSION.txt"}


def test_the_version_that_suits_this_machine():
    files = {f"x-{q}.gguf": gb * 10**9 for q, gb in (("Q2_K", 6), ("Q4_K_M", 11), ("Q6_K", 15), ("Q8_0", 20))}
    files |= {"mmproj-x.gguf": 10**9, "BF16/x-BF16-00001-of-00002.gguf": 10**10, "BF16/x-BF16-00002-of-00002.gguf": 10**10}
    options = library.versions(files)
    assert "mmproj-x" not in options and len(options["x-BF16"][0]) == 2 and options["x-BF16"][1] == 20
    assert [library.suited(options, room) for room in (14, 7, 3, 50, 100)] == ["x-Q4_K_M", "x-Q2_K", "x-Q2_K", "x-Q6_K", "x-Q8_0"]
    assert library.suited(library.versions({"raro.gguf": 1}), 5) == "raro"


def test_models_from_hugging_face_and_from_this_machine(tmp_path, monkeypatch):
    import huggingface_hub

    path = small(tmp_path / "GLM-Q4_K_M.gguf", experts=8)
    files = {"GLM-Q4_K_M.gguf": path.stat().st_size, "GLM-Q8_0.gguf": 5 * 10**9, "README.md": 5}
    info = types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=k, size=v) for k, v in files.items()], card_data=dict(license="mit"))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: types.SimpleNamespace(model_info=lambda *a, **k: info))
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: types.SimpleNamespace(open=lambda *a, **k: io.BytesIO(path.read_bytes())))
    card = library.consult("https://huggingface.co/x/GLM-GGUF/blob/main/GLM-Q4_K_M.gguf")
    assert card["mode"] == "general" and card["license"] == "mit" and card["sources"][0]["allow"][0] == "GLM-Q4_K_M.gguf" and len(card["choices"]) == 2
    assert library.consult("x/GLM-GGUF", "GLM-Q4_K_M")["id"] == "GLM-Q4_K_M"

    shelf = library.Library(tmp_path / "models")
    card = library.consult(f'"{path}"')
    shelf.link(card)
    have = shelf.installed()[0]
    assert have["linked"] and have["mode"] == "general" and json.loads((shelf.path(have["id"]) / LINK).read_text())["archivo"] == str(path)
    shelf.remove(have["id"])
    assert path.is_file()
    with pytest.raises(ValueError, match="No encuentro"):
        library.consult(str(tmp_path / "nada.gguf"))


def test_a_dense_model_that_almost_fits_has_no_ceiling(tmp_path):
    """Con tope, un denso relee casi todo del disco en cada palabra. Uno que no cabe ni de lejos sí lo lleva."""
    pc = dict(ram=15.3, free=10.0, vram=4.0, cores=8, card="x", volume="/")
    s = dict(general.study(small(tmp_path / "a.gguf")), token_bytes=163840, total=int(12.76e9), trained=32768)
    assert general.arrange("m.gguf", s, pc, "ultra", 6000, chosen={})[1]["most"] is None
    assert general.arrange("m.gguf", {**s, "total": int(47e9)}, pc, "ultra", 6000, chosen={})[1]["most"]
    assert general.arrange("m.gguf", {**s, "total": int(47e9), "experts": 64}, pc, "ultra", 6000, chosen={})[1]["most"]


def test_a_short_window_is_not_counted_as_a_long_one():
    """Gemma 4 26B: 25 de sus 30 capas solo recuerdan 1.024 tokens."""
    facts = {
        "general.architecture": "g", "g.block_count": 30, "g.context_length": 262144, "g.embedding_length": 2816, "g.attention.head_count": 16, "g.expert_count": 128, "g.expert_used_count": 8,
        "g.attention.head_count_kv": [2 if i % 6 == 5 else 8 for i in range(30)], "g.attention.key_length": 512, "g.attention.value_length": 512,
        "g.attention.key_length_swa": 256, "g.attention.value_length_swa": 256, "g.attention.sliding_window": 1024, "g.attention.sliding_window_pattern": [i % 6 != 5 for i in range(30)],
    }  # fmt: skip
    m = 2**20
    s = general.study("x", facts, {"token_embd.weight": 577 * m, "blk.0.a": 942 * m, "blk.0.ffn_up_exps.weight": 12251 * m})
    assert s["token_bytes"] * 4096 == 80 * m and s["fixed_bytes"] == 300 * m  # lo que reserva llama.cpp
    pc = dict(cores=8, ram=15.3, free=10, card="x", vram=4.0, volume="D:")
    args, plan = general.arrange("m", s, pc, chosen={})
    assert plan["context"] == 32768 and "--moe-cache-fit" in args and not plan["eyes_card"]
    args, plan = general.arrange("m", s, pc, chosen={}, eyes=1139 * m)
    assert plan["context"] == 16384 and plan["eyes_card"] and "--cpu-moe" in args and "--override-tensor" in args
    args, plan = general.arrange("m", s, dict(pc, vram=8.0), chosen={}, eyes=1139 * m)
    assert plan["context"] == 32768 and plan["eyes_card"] and "--moe-cache-fit" in args
    args, plan = general.arrange("m", s, pc, chosen={}, eyes=1139 * m, near=False)
    assert plan["context"] == 32768 and not plan["eyes_card"] and "--cpu-moe" not in args
    args, plan = general.arrange("m", s, dict(pc, vram=0), chosen={}, eyes=1139 * m)
    assert plan["context"] == 32768 and not plan["eyes_card"]


def test_el_paquete_de_linux_conserva_sus_enlaces(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("El paquete de Windows es un zip")
    import hashlib
    import io
    import tarfile

    archive = tmp_path / "x.tar.gz"
    with tarfile.open(archive, "w:gz") as t:
        for name in (general.PROGRAM, "libllama.so.1.2.0", "libggml-rpc.so", "llama-bench", "LICENSE", "../fuera.so"):
            item = tarfile.TarInfo(f"llama/{name}")
            item.size = 1
            t.addfile(item, io.BytesIO(b"x"))
        link = tarfile.TarInfo("llama/libllama.so.1")
        link.type, link.linkname = tarfile.SYMTYPE, "../../libllama.so.1.2.0"
        t.addfile(link)
    monkeypatch.setattr(general, "DIGEST", hashlib.sha256(archive.read_bytes()).hexdigest())
    general.unpack(archive, tmp_path / "b")
    general.unpack(archive, tmp_path / "b")  # otra vez encima
    assert {p.name for p in (tmp_path / "b").iterdir()} == {general.PROGRAM, "libllama.so.1.2.0", "libllama.so.1", "fuera.so", "LICENSE", "LICENSE.txt", "VERSION.txt"}
    assert os.access(tmp_path / "b" / general.PROGRAM, os.X_OK) and (tmp_path / "b/libllama.so.1").read_bytes() == b"x"
