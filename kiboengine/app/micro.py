"""Apartado experimental: KiboMicro continúa una frase con un modelo gigante y menos de 200 KB de RAM en el motor."""

import os
import re
import subprocess
import threading
import time
from pathlib import Path

import psutil

from ..core.native import ARM
from .jobs import HIDDEN

PROGRAM = Path(__file__).parents[1] / ("_micro.exe" if os.name == "nt" else "_micro")
CONTEXT, LONGEST, MOST = 512, 60, 40  # posiciones de memoria, tokens de la frase y tokens que se añaden


class Micro:
    def __init__(self, app):
        self.app, self.lock = app, threading.Lock()
        self.thread = self.process = None
        self.halt, self.error = False, None
        self.clear("", "", 0)

    def clear(self, model, text, count):
        self.model, self.text, self.count, self.said = model, text, count, ""
        self.read = self.total = self.made = self.engine_kb = self.peak_kb = 0
        self.gb, self.times, self.begin = 0.0, [], None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def view(self):
        times = self.times
        return dict(
            running=self.running, error=self.error, model=self.model, text=self.text, said=self.said,
            read=self.read, total=self.total, made=self.made, count=self.count,
            engine_kb=self.engine_kb, peak_kb=self.peak_kb, gb=round(self.gb, 2),
            seconds=round(sum(times) / len(times), 1) if times else None,
        )

    def start(self, name, text, count):
        text = text.strip()
        if not text or not isinstance(count, int) or not 1 <= count <= MOST:
            raise ValueError("Escribe el principio de una frase")
        with self.lock:
            if self.running or self.app.busy():
                raise ValueError("Espera a que termine el trabajo en curso")
            folder, _ = self.app.library.ready(name, "enjambre")
            if ARM:
                raise ValueError("KiboMicro aún no trae su programa para procesadores ARM. Se puede compilar desde la carpeta micro")
            if not PROGRAM.exists():
                raise ValueError("Falta el programa de KiboMicro")
            self.app.unload()  # los dos leerían del mismo disco a la vez
            self.halt, self.error = False, None
            self.clear(name, text, count)
            self.thread = threading.Thread(target=self.follow, args=(folder,), daemon=True)
            self.thread.start()

    def stop(self):
        self.halt = True
        if process := self.process:
            process.kill()

    def follow(self, folder):
        try:
            self.work(folder)
        except Exception as exc:  # noqa: BLE001 - se explica en la ventana
            if not self.halt:
                self.error = str(exc)
        finally:
            self.process = None

    def work(self, folder):
        from ..micro_index import build
        from ..dialog import load_tokenizer

        place = self.app.home / "kibomicro"
        place.mkdir(parents=True, exist_ok=True)
        index, memory = place / f"{folder.name}.kibo", place / f"{folder.name}.memoria"
        build(folder, index, CONTEXT)
        tok = load_tokenizer(folder)
        ids = tok.encode(self.text, add_special_tokens=False).ids
        if len(ids) > LONGEST:
            raise ValueError("La frase es demasiado larga. Prueba con una más corta")
        self.total = len(ids)
        command = [str(PROGRAM), str(index), str(memory), str(self.count), "0", *map(str, ids)]
        pipes = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        self.process = process = subprocess.Popen(command, **pipes, **HIDDEN)
        if self.halt:
            process.kill()
        try:
            psutil.Process(process.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        except psutil.Error:
            pass
        notes = []
        listener = threading.Thread(target=self.listen, args=(process, notes), daemon=True)
        listener.start()
        said = []
        for line in process.stdout:
            said.append(int(line.split()[0]))
            self.made = len(said)
            whole = tok.decode(said)
            if not whole.endswith("\ufffd"):  # un carácter puede ocupar varios tokens
                self.said = whole
        code = process.wait()
        listener.join()
        memory.unlink(missing_ok=True)
        if code and not self.halt:
            raise ValueError(notes[-1] if notes else "KiboMicro se cerró sin terminar")

    def listen(self, process, notes):
        for line in process.stderr:
            if m := re.match(r"posicion (\d+): ([\d.]+) s, ([\d.]+) GB", line):
                self.read = min(int(m[1]) + 1, self.total)
                self.times.append(float(m[2]))
                self.gb = float(m[3])
                self.watch(process)
            elif m := re.match(r"RAM del motor: ([\d.]+) KB", line):
                self.engine_kb = round(float(m[1]))
            elif m := re.search(r"proceso.*: (\d+) KB", line):
                if os.name == "nt":  # en Linux esa cifra incluye la del proceso que lo lanzó
                    self.peak_kb = int(m[1])
            else:
                notes.append(line.strip())

    def watch(self, process):
        """RAM del proceso entero mientras trabaja, medida desde fuera."""
        try:
            use = psutil.Process(process.pid).memory_info()
            self.peak_kb = max(self.peak_kb, getattr(use, "peak_wset", use.rss) // 1024)
        except psutil.Error:
            pass
