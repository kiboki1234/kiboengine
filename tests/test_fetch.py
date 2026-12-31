"""La descarga continúa donde quedó tras un cierre o un corte de red, contra un Hugging Face de mentira."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")
DATA, SHA = os.urandom(48 * 2**20), "a" * 40


class Hub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    asked, slow, cut = [], True, 0

    def log_message(self, *_):
        pass

    def answer(self, body, code=200, **extra):
        self.send_response(code)
        for k, v in {"Content-Length": len(body), "X-Repo-Commit": SHA, **extra}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        return self.command != "HEAD"

    def do_GET(self):  # noqa: N802
        if "/resolve/" not in self.path:
            said = dict(id="a/b", sha=SHA, siblings=[dict(rfilename="pesos.safetensors", size=len(DATA))])
            if "/tree/" in self.path:  # así lo pregunta huggingface_hub en sus versiones nuevas
                said = [dict(type="file", oid="b" * 40, size=len(DATA), path="pesos.safetensors", lfs=dict(oid="b" * 64, size=len(DATA), pointerSize=134), xetHash="c" * 64)]
            body = json.dumps(said).encode()
            return self.answer(body, Content_Type="application/json") and self.wfile.write(body)
        begin = int(self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
        part = DATA[begin:]
        # Como el real, anuncia hf_xet: el programa no debe usarlo.
        if not self.answer(part, 206 if begin else 200, ETag='"' + "b" * 64 + '"', Accept_Ranges="bytes", X_Linked_Size=len(DATA), X_Xet_Hash="c" * 64,
                           **({"Content-Range": f"bytes {begin}-{len(DATA) - 1}/{len(DATA)}"} if begin else {})):  # fmt: skip
            return None
        Hub.asked.append(begin)
        for i in range(0, len(part), 2**20):
            if Hub.cut and i >= 12 * 2**20:
                Hub.cut -= 1
                return self.connection.close()
            self.wfile.write(part[i : i + 2**20])
            if Hub.slow:
                time.sleep(0.08)

    do_HEAD = do_GET  # noqa: N815


def test_a_download_continues_where_it_stopped(tmp_path):
    hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=hub.serve_forever, daemon=True).start()
    folder = tmp_path / "b"
    rest = folder / ".cache/huggingface/download/viejo.incomplete"  # de una versión con hf_xet
    rest.parent.mkdir(parents=True)
    rest.write_bytes(b"x" * 99)
    (folder / ".descarga.json").write_text(json.dumps(dict(id="b", gb=1, sources=[dict(repo="a/b", allow=["*.safetensors"])])))
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env.update(HF_ENDPOINT=f"http://127.0.0.1:{hub.server_port}", HF_HOME=str(tmp_path / "hf"), PYTHONPATH=str(Path(__file__).parents[1]))
    order = [sys.executable, "-m", "kiboengine.app.fetch", str(tmp_path), "b"]

    first = subprocess.Popen(order, env=env)
    got = lambda: sum(p.stat().st_size for p in folder.rglob("*.incomplete"))  # noqa: E731
    until = time.time() + 60
    while got() < 10**7 and time.time() < until:
        time.sleep(0.05)
    first.kill()  # como «Pausar» o cerrar la aplicación
    first.wait()
    kept = got()
    assert not rest.exists() and 10**7 <= kept < len(DATA)

    Hub.slow, Hub.cut = False, 1  # al continuar, además se corta la red una vez
    done = subprocess.run(order, env=env, capture_output=True, text=True, timeout=120)
    hub.shutdown()
    assert done.returncode == 0, done.stdout + done.stderr
    assert Hub.asked[0] == 0 and Hub.asked[1] == kept and 0 not in Hub.asked[1:]
    assert (folder / "pesos.safetensors").read_bytes() == DATA and not (folder / ".descarga.json").exists()
