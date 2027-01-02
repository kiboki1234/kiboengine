"""Busca en este PC modelos que ya estén descargados, sean de KiboEngine o de otros programas. No los copia ni los cambia."""

import json
import os
import re
import stat
import threading
from pathlib import Path

import psutil

from .. import general
from ..core.gguf import layout
from ..run import inspect
from .library import GB, KINDS, MARK, WAN5, consult_local, gguf_card, missing

LEAST = 30 * 2**20  # menos que esto no es un modelo de texto
SKIP = {
    "windows", "$recycle.bin", "system volume information", "recovery", "windowsapps", "winsxs", "node_modules", "site-packages", "__pycache__",
    ".git", "temp", "tmp", "steamapps", "proc", "sys", "dev", "run", "snap",
}  # fmt: skip
# Donde los guardan otros programas. Se miran antes que el resto del disco.
USUAL = (
    ".lmstudio/models", ".cache/lm-studio/models", ".ollama/models", ".cache/huggingface/hub", "AppData/Roaming/Jan/data", "jan", "AppData/Local/nomic.ai/GPT4All",
    ".local/share/nomic.ai/GPT4All", "Downloads", "Descargas",
)  # fmt: skip


def drives():
    """Los discos fijos de este PC. Los de red y los extraíbles solo se miran si se piden."""
    if os.name != "nt":
        return [Path.home()]
    return [Path(p.mountpoint) for p in psutil.disk_partitions(all=False) if "fixed" in p.opts]


def skipped(entry):
    """Enlaces, que darían vueltas, y archivos que solo están en la nube: abrirlos los descargaría."""
    info = entry.stat(follow_symlinks=False)
    marks = getattr(info, "st_file_attributes", 0)
    if entry.is_dir(follow_symlinks=False):
        return getattr(info, "st_reparse_tag", 0) in (getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1), getattr(stat, "IO_REPARSE_TAG_SYMLINK", -1))
    return bool(marks & (0x1000 | 0x40000 | 0x400000))


def ollama(root):
    """Los modelos de Ollama: {archivo: nombre}. Sus archivos no llevan nombre; lo dicen los manifiestos."""
    out = {}
    for m in (root / "manifests").rglob("*"):
        try:
            if not m.is_file():
                continue
            layers = json.loads(m.read_text(encoding="utf-8"))["layers"]
            digest = next(x["digest"] for x in layers if x["mediaType"] == "application/vnd.ollama.image.model")
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            continue
        blob = root / "blobs" / digest.replace(":", "-")
        if re.fullmatch(r"sha256-[0-9a-f]{64}", blob.name) and blob.is_file():
            out.setdefault(blob, f"{m.parent.name}-{m.name}")
    return out


class Finder:
    def __init__(self, library, least=LEAST):
        self.library, self.least, self.lock = library, least, threading.Lock()
        self.running, self.halt, self.place, self.found, self.unfit, self.ended, self.added, self.others = False, threading.Event(), "", {}, 0, False, 0, {}

    def start(self, folder=None):
        with self.lock:
            if self.running:
                raise ValueError("Ya se está buscando")
            if folder and not Path(folder).is_dir():
                raise ValueError(f"No encuentro la carpeta {folder}")
            self.running, self.ended, self.found, self.unfit, self.place, self.added, self.others = True, False, {}, 0, "", 0, {}
            self.halt.clear()
        threading.Thread(target=self.run, args=([Path(folder)] if folder else None,), daemon=True).start()

    def stop(self):
        self.halt.set()

    def run(self, places):
        try:
            seen = set()
            for place in places or [*(Path.home() / u for u in USUAL), *drives()]:
                if place.is_dir():
                    self.walk(place, seen)
        finally:
            self.running, self.ended = False, True

    def walk(self, place, seen):
        """Recorre las carpetas sin prisa. ``seen`` evita mirar dos veces la misma."""
        mine = {os.path.normcase(r) for r in map(str, self.library.roots())}
        have = self.library.known_places()
        pending = [str(place)]
        while pending and not self.halt.is_set():
            here = pending.pop()
            key = os.path.normcase(here)
            if key in seen or key in mine:
                continue
            seen.add(key)
            self.place = here
            try:
                with os.scandir(here) as it:
                    entries = [e for e in it if not skipped(e)]
            except OSError:
                continue
            names = {e.name for e in entries}
            if {"manifests", "blobs"} <= names:
                for blob, name in ollama(Path(here)).items():
                    self.offer(blob, have, name)
                continue
            if self.sound(Path(here), names, have) or self.folder(Path(here), names, have):
                continue
            if self.foreign(Path(here), names) or "model_index.json" in names:
                continue
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name.lower() not in SKIP:
                            pending.append(e.path)
                    elif e.name.lower().endswith(".gguf"):
                        part = re.search(r"-(\d{5})-of-\d{5}\.gguf$", e.name)
                        if not re.search(r"mmproj|imatrix", e.name, re.IGNORECASE) and (not part or part[1] == "00001") and os.stat(e.path).st_size >= self.least:
                            self.offer(Path(e.path), have)
                except OSError:
                    continue

    def folder(self, path, names, have):
        """Un modelo con sus pesos y su configuración juntos. Verdadero si lo es y no hay que mirar dentro."""
        weights = [n for n in names if n.endswith((".safetensors", ".gguf"))]
        if "config.json" not in names or not weights or MARK in names:
            return False
        try:
            plan = inspect(path)
        except (ValueError, OSError, KeyError, TypeError):
            return False
        if plan["mode"] not in ("enjambre", "universal", "lector", "oido") or missing(path) or path.name == WAN5:
            return False
        size = sum((path / n).stat().st_size for n in weights)
        if size < self.least or os.path.normcase(path.resolve()) in have:
            return size >= self.least
        repo = re.fullmatch(r"models--.+?--(.+)", path.parent.parent.name) if path.parent.name == "snapshots" else None  # caché de Hugging Face
        card = gguf_card(repo[1] if repo else path.name, dict(word=plan.get("per_token_gb", 0) * GB, token_bytes=0, experts=0, arch=plan.get("arch", "")), size / GB)
        self.add({**card, **plan, "kind": KINDS[plan["mode"]], "advice": "", "folder": str(path.resolve())})
        return True

    def sound(self, path, names, have):
        """Un modelo de audio en ONNX. Verdadero si lo es y no hay que mirar dentro."""
        nets = [n for n in names if n.lower().endswith((".onnx", ".ort"))]
        if not nets or "config.json" in names or MARK in names:
            return False
        try:
            plan = inspect(path)
            if sum((path / n).stat().st_size for n in nets) < min(self.least, 10 * 2**20):
                return False
        except (ValueError, OSError, KeyError, TypeError, EOFError):
            return False
        if os.path.normcase(path.resolve()) not in have:
            card = gguf_card(path.name, dict(word=0, token_bytes=0, experts=0, arch=""), plan["total_gb"])
            self.add({**card, **plan, "gb": plan["total_gb"], "kind": "audio", "advice": "", "folder": str(path.resolve())})
        return True

    def foreign(self, path, names):
        """Apunta un modelo que KiboEngine no sabe abrir desde ahí, para decirlo en vez de callarlo."""
        weights = [n for n in names if n.endswith((".safetensors", ".pth", ".ckpt", ".bin", ".pt"))]
        if "model_index.json" not in names and not (weights and names & {"config.json", "config.yaml"}):
            return False
        try:
            big = "model_index.json" in names or sum((path / n).stat().st_size for n in weights) >= self.least
        except OSError:
            return False
        if big:
            repo = re.fullmatch(r"models--.+?--(.+)", path.parent.parent.name) if path.parent.name == "snapshots" else None
            self.others.setdefault(repo[1] if repo else path.name, str(path))
        return big

    def offer(self, path, have, name=None):
        if os.path.normcase(path.resolve()) in have:
            return
        try:
            if name:
                data, sizes = layout(path)
                card = {**gguf_card(name, general.study(None, data, sizes), path.stat().st_size / GB), "local": os.path.abspath(path)}
            else:
                card = consult_local(path)
        except (ValueError, OSError, KeyError, TypeError, OverflowError, MemoryError):
            self.unfit += 1  # incompleto, de imagen, de búsqueda…
            return
        self.add(card, bool(name))

    def add(self, card, ollama=False):
        path = card.get("local") or card["folder"]
        if any((c.get("local") or c["folder"]) == path for c in self.found.values()):
            return
        base, i = card["id"], 2
        while card["id"] in self.found or self.library.path(card["id"]).exists():
            card["id"], i = f"{base}-{i}", i + 1
        self.found[card["id"]] = {**card, "license": "", "note": "De Ollama" if ollama else path}

    def take(self, names):
        """Añade a la biblioteca los elegidos."""
        for name in names:
            if name not in self.found:
                raise ValueError("Ese modelo ya no está en la lista. Busca otra vez")
            self.library.link(self.found[name])
            self.found.pop(name)
            self.added += 1

    def view(self):
        return dict(running=self.running, ended=self.ended, place=self.place if self.running else "", count=len(self.found), added=self.added, others=sorted(self.others), unfit=self.unfit)
