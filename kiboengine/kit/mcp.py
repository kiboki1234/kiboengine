"""Herramientas de otros programas mediante MCP (https://modelcontextprotocol.io).

    with Mcp("npx", "-y", "@modelcontextprotocol/server-filesystem", "D:/Notas") as mcp:
        engine.run("…", tools=mcp.tools, confirm=en_terminal)

Un servidor MCP es un programa que se ejecuta en tu equipo con tus permisos. Usa solo los de quien te fíes.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import threading

from .. import __version__
from ..tools import NAME, Tool, read_tools

MODERN = "2026-07-28"  # desde esta versión no hay saludo inicial: cada petición lleva la versión consigo
VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
WHO = dict(name="KiboEngine", version=__version__)


class Refused(ValueError):
    def __init__(self, error):
        error = error if isinstance(error, dict) else dict(message=error)
        super().__init__(f"El servidor MCP dio un error: {error.get('message')}")
        self.code, self.data = error.get("code"), error.get("data")


class Late(ValueError):
    """No respondió a tiempo."""


class Mcp:
    """Un servidor MCP abierto. ``tools`` son sus herramientas, y todas piden permiso salvo las de ``libres``."""

    def __init__(self, *command, env=None, carpeta=None, libres=(), segundos=60):
        if not command:
            raise ValueError("Falta la orden que abre el servidor")
        program = shutil.which(command[0])  # en Windows, npx es npx.cmd
        if not program:
            raise ValueError(f"No se encuentra el programa {command[0]}")
        how = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else {}
        self.process = subprocess.Popen(
            [program, *map(str, command[1:])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**os.environ, **(env or {})}, cwd=carpeta, **how,
        )  # fmt: skip
        self.seconds, self.count, self.waiting, self.lock, self.modern = segundos, 0, {}, threading.Lock(), True
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            hello = self._greet()
            self.name = (hello.get("serverInfo") or (hello.get("_meta") or {}).get("io.modelcontextprotocol/serverInfo") or {}).get("name") or command[0]
            self.tools = self._read(hello, set(libres))
        except BaseException:
            self.close()
            raise

    def _greet(self):
        """Averigua si el servidor habla la versión nueva de MCP o una anterior, como pide la norma."""
        for wait in (min(10, self.seconds), self.seconds):
            try:
                hello = self._ask("server/discover", wait)
                if MODERN in (hello.get("supportedVersions") or [MODERN]):
                    return hello
            except Refused as exc:
                if exc.code == -32022:
                    known = (exc.data or {}).get("supported") if isinstance(exc.data, dict) else None
                    if not set(known or ()) & set(VERSIONS):
                        raise ValueError(f"El servidor usa una versión de MCP que no se admite: {known}") from None
            except Late:
                pass
            self.modern = False
            try:
                hello = self._ask("initialize", protocolVersion=VERSIONS[0], capabilities={}, clientInfo=WHO)
            except Refused as exc:
                if exc.code != -32022:
                    raise
                self.modern = True  # era de los nuevos, pero tardó en arrancar
                continue
            if hello.get("protocolVersion") not in VERSIONS:
                raise ValueError(f"El servidor usa una versión de MCP que no se admite: {hello.get('protocolVersion')}")
            self._send(method="notifications/initialized")
            return hello
        raise ValueError("No hubo acuerdo con el servidor MCP sobre la versión")

    def _read(self, hello, free):
        if "tools" not in (hello.get("capabilities") or {}):
            return []
        out, names, page = [], set(), {}
        while True:
            data = self._ask("tools/list", **page)
            for t in data.get("tools") or []:
                name = re.sub(r"[^\w-]", "_", t["name"], flags=re.A)
                name = (name if NAME.fullmatch(name) else f"mcp_{name}")[:64]
                if name in names:
                    continue
                names.add(name)
                card = read_tools([dict(type="function", function=dict(name=name, description=(t.get("description") or "")[:1000], parameters=t.get("inputSchema")))])[0][0]
                out.append(Tool(lambda _real=t["name"], **data: self.call(_real, data), card, ask=t["name"] not in free))
            if not data.get("nextCursor"):
                return out
            page = dict(cursor=data["nextCursor"])

    def _send(self, **data):
        raw = json.dumps(dict(jsonrpc="2.0", **data), ensure_ascii=False).encode() + b"\n"
        with self.lock:
            try:
                self.process.stdin.write(raw)
                self.process.stdin.flush()
            except (OSError, ValueError):
                raise ValueError("El servidor MCP se cerró") from None

    def _ask(self, method, wait=None, /, **params):
        wait = wait or self.seconds
        if self.modern:
            meta = {"protocolVersion": MODERN, "clientInfo": WHO, "clientCapabilities": {}}
            params["_meta"] = {f"io.modelcontextprotocol/{k}": v for k, v in meta.items()}
        with self.lock:
            self.count += 1
            number, box = self.count, queue.Queue()
            self.waiting[number] = box
        try:
            self._send(id=number, method=method, params=params)
            if self.process.poll() is not None and box.empty():
                raise ValueError("El servidor MCP se cerró")
            try:
                data = box.get(timeout=wait)
            except queue.Empty:
                if method != "initialize":  # es la única petición que no se puede cancelar
                    self._send(method="notifications/cancelled", params=dict(requestId=number))
                raise Late(f"El servidor MCP no respondió en {wait} segundos") from None
        finally:
            self.waiting.pop(number, None)
        if data is None:
            raise ValueError("El servidor MCP se cerró")
        if error := data.get("error"):
            raise Refused(error)
        return data.get("result") or {}

    def _listen(self):
        for line in self.process.stdout:
            try:
                data = json.loads(line)
            except ValueError:
                continue  # algunos servidores escriben avisos por la salida
            if not isinstance(data, dict):
                continue
            if "method" in data:
                if "id" in data and not self.modern:  # en las versiones anteriores, el servidor también puede preguntar: solo se contesta a la señal de vida
                    answer = dict(result={}) if data["method"] == "ping" else dict(error=dict(code=-32601, message="No admitido"))
                    try:
                        self._send(id=data["id"], **answer)
                    except ValueError:
                        break
            elif box := self.waiting.get(data.get("id")):
                box.put(data)
        for box in list(self.waiting.values()):
            box.put(None)

    def call(self, name, data):
        out = self._ask("tools/call", name=name, arguments=data)
        if out.get("resultType", "complete") != "complete":
            raise ValueError("Esta herramienta pide datos al usuario a mitad de camino, y eso no se admite")
        parts = []
        for c in out.get("content") or []:
            if c.get("type") == "text":
                parts.append(c.get("text") or "")
            elif c.get("type") == "resource" and "text" in (c.get("resource") or {}):
                parts.append(c["resource"]["text"])
            else:
                parts.append(f"[{c.get('type')} que este modelo no puede ver]")
        text = "\n".join(parts) or json.dumps(out.get("structuredContent") or "Hecho", ensure_ascii=False)
        if out.get("isError"):
            raise ValueError(text)
        return text

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass  # el servidor ya no estaba
        if self.process.poll() is None:
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                from .sistema import _finish

                if os.name == "nt":
                    _finish(self.process)
                else:
                    self.process.kill()
        self.process.wait(10)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
