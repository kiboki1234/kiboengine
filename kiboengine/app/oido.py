"""Voz a texto y texto a voz para la aplicación: un proceso aparte, que se abre al usarlo y se cierra si nadie lo usa."""

import base64
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from .jobs import finish, python

IDLE = 10 * 60
LONGEST = 4 * 3600  # segundos de audio
BYTES = 32000  # por segundo: 16 bits, un canal, 16 kHz


class Ear:
    def __init__(self, home, log):
        self.folder, self.log = Path(home) / ".voz", log
        self.process = self.root = None
        self.busy, self.last, self.lines = threading.Lock(), 0, None

    def open(self, root):
        if self.process and self.process.poll() is None and self.root == root:
            return
        self.close()
        self.process, self.root, self.lines = python("kiboengine.app.oido", root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8"), root, queue.Queue()

        def listen(process, lines):
            for line in process.stdout:
                lines.put(json.loads(line))
            process.wait()
            lines.put(dict(error="El modelo de voz se cerró de forma inesperada. Puede faltar memoria"))

        threading.Thread(target=listen, args=(self.process, self.lines), daemon=True).start()

    def close(self):
        process, self.process = self.process, None
        finish(process)

    def tick(self):
        if self.process and time.time() - self.last > IDLE and self.busy.acquire(blocking=False):
            try:
                self.close()
            finally:
                self.busy.release()

    def save(self, source, size):
        """Guarda lo que llega de la ventana, sin tenerlo entero en la memoria."""
        if not 0 < size <= LONGEST * BYTES or size % 2:
            raise ValueError("El audio está vacío" if size <= 0 else "El audio dura más de 4 horas. Divídelo en partes")
        self.folder.mkdir(exist_ok=True)
        path = self.folder / f"{time.time_ns()}.pcm"
        try:
            with path.open("wb") as f:
                while size > 0:
                    part = source.read(min(size, 2**20))
                    if not part:
                        raise ValueError("El audio llegó incompleto")
                    f.write(part)
                    size -= len(part)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

    def hear(self, root, path, language):
        """Lo que va entendiendo."""
        return self.ask(root, dict(audio=str(path), language=language), "Ya se está pasando otro audio a texto", path)

    def say(self, root, order):
        """El sonido de un texto, frase a frase. ``order``: text, voice, speed, language y, si hace falta, sample (un archivo)."""
        return self.ask(root, order, "Ya se está leyendo otro texto", *([Path(order["sample"])] if order.get("sample") else []))

    def ask(self, root, order, taken, *litter):
        """Lo que va respondiendo el modelo. Si quien pregunta se va, se detiene."""
        if not self.busy.acquire(blocking=False):
            for path in litter:
                path.unlink(missing_ok=True)
            raise ValueError(taken)
        ended = False
        try:
            self.open(root)
            self.process.stdin.write(json.dumps(order) + "\n")
            self.process.stdin.flush()
            while not ended:
                try:
                    data = self.lines.get(timeout=1)
                except queue.Empty:
                    data = dict(waiting=True)
                ended = "end" in data or "error" in data
                yield data
        finally:
            if not ended:
                self.close()
            for path in litter:
                path.unlink(missing_ok=True)
            self.last = time.time()
            self.busy.release()


def main():
    import numpy as np
    import psutil

    from .. import sonido
    from ..voz import RATE

    def tell(**data):
        print(json.dumps(data, ensure_ascii=True), flush=True)

    try:  # que dictar no frene lo demás
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 5)
    except (OSError, psutil.Error):
        pass
    model = None
    for line in sys.stdin:
        ask = json.loads(line)
        try:
            if model is None:
                tell(note="Abriendo el modelo. La primera vez tarda más")
                note = lambda t: tell(note=t)  # noqa: E731
                model = sonido.Speaker(sys.argv[1], tell=note) if "text" in ask else sonido.listener(sys.argv[1], tell=note)
                if "text" not in ask:
                    model.silence()
            if "text" in ask:
                t, long = time.perf_counter(), 0
                sample = (np.fromfile(ask["sample"], "<i2").astype(np.float32) / 32768, RATE) if ask.get("sample") else None
                for sound, done in model.say(ask["text"], ask.get("voice"), ask.get("speed") or 1.0, ask.get("language"), sample):
                    long += len(sound) / model.rate
                    tell(sound=base64.b64encode(sonido.integers(sound).tobytes()).decode(), rate=model.rate, done=done)
                if not long:
                    raise ValueError("El modelo no dijo nada con ese texto")
                tell(end=dict(seconds=time.perf_counter() - t, total=long))
                continue
            audio = np.fromfile(ask["audio"], "<i2").astype(np.float32) / 32768
            t = time.perf_counter()
            tell(total=len(audio) / RATE)
            language = ask["language"]
            for language, done, parts in model.hear(audio, ask["language"]):
                tell(done=done, language=language, parts=parts)
            tell(end=dict(seconds=time.perf_counter() - t, total=len(audio) / RATE, language=language))
        except Exception as exc:  # noqa: BLE001 - la ventana tiene que saberlo
            tell(error=str(exc) or type(exc).__name__)


if __name__ == "__main__":
    main()
