"""Mantiene sola la copia en un segundo disco: cuándo trabajar, cuándo apartarse y qué contar en la ventana.

Trabaja en un proceso aparte que se puede cortar en cualquier momento sin estropear la copia.
"""

import json
import subprocess
import threading
import time

import psutil

from ..core import disks, twin
from .jobs import finish, python

FIRST = 20  # segundos tras abrir la aplicación
AGAIN = 6 * 3600  # entre repasos
CALM = 15  # tras soltar un modelo o interrumpirse


class Twins:
    def __init__(self, app):
        self.app, self.lock = app, threading.RLock()
        self.process, self.models, self.progress = None, {}, None
        self.due = time.time() + FIRST

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def allowed(self):
        """Solo con el equipo tranquilo, enchufado y sin ningún modelo usando los discos."""
        app, battery = self.app, getattr(psutil, "sensors_battery", lambda: None)()
        return twin.settings().get("auto", True) and app.chat is None and not app.busy() and (battery is None or battery.power_plugged is not False)

    def tick(self):
        with self.lock:
            if self.running:
                if not self.allowed():
                    self.stop()
            elif time.time() >= self.due and self.allowed():
                self.due = time.time() + AGAIN
                self.process = python("kiboengine.core.twin", "--auto", self.app.library.models, stdout=subprocess.PIPE, stderr=self.app.log, text=True, encoding="utf-8")
                threading.Thread(target=self.listen, args=(self.process,), daemon=True).start()

    def listen(self, process):
        for line in process.stdout:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if "avance" in data:
                self.progress = data["avance"]
            else:
                self.models[data["modelo"]] = {k: data.get(k) for k in ("estado", "texto", "bytes", "carpeta", "ahorro")}
        process.wait()
        self.progress = None

    def stop(self):
        """Se aparta enseguida. Lo ya copiado sirve y el resto continúa más tarde."""
        with self.lock:
            if self.running:
                finish(self.process, 4)
                self.due = time.time() + CALM
                self.progress = None
                for place in disks.others(self.app.library.models):
                    (place / "prueba.tmp").unlink(missing_ok=True)

    def soon(self):
        """Se soltó un modelo: puede haber aprendido algo nuevo."""
        self.due = min(self.due, time.time() + CALM)

    def set(self, on):
        self.stop()
        twin.adjust(auto=bool(on))
        if on:
            self.due = time.time()
        else:
            for name, *_ in twin.copies():
                twin.remove(name)
            self.models.clear()

    def forget(self, folder):
        """Se va a borrar un modelo: su copia ya no sirve."""
        self.stop()
        twin.remove(twin.key(folder))
        self.models.pop(folder.name, None)

    def view(self):
        return dict(auto=twin.settings().get("auto", True), running=self.running, progress=self.progress, models=self.models)
