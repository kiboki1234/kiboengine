"""La primera vez que se abre: mide el equipo, elige los ajustes y recomienda modelos. También si cambia la RAM, la tarjeta o el disco."""

import threading
import time
import traceback

import psutil

from .. import tuning


class First:
    def __init__(self, app):
        self.app, self.lock, self.halt = app, threading.Lock(), False
        self.running, self.part, self.text, self.error, self.begun = False, 0.0, "", None, 0.0
        self.look()

    def pc(self):
        return tuning.machine(self.app.gpu or {}, self.app.library.models)

    def look(self):
        """Si falta medir este equipo, y si es porque cambió."""
        data, now = tuning.saved(), tuning.signature(self.pc())
        before = data.get("medido") or {}
        self.notes = before.get("avisos") or [] if before.get("equipo") == now else []
        self.needed = self.app.machine.fixed["avx2"] and before.get("equipo") != now and data.get("saltado") != now
        self.changed = bool(self.needed and before)

    def view(self):
        plugged = True
        if "bateria" in self.notes:
            battery = getattr(psutil, "sensors_battery", lambda: None)()
            plugged = battery is None or battery.power_plugged is not False
        return dict(
            needed=self.needed, changed=self.changed, running=self.running, part=round(self.part, 3), text=self.text, error=self.error,
            notes=self.notes, repeat=bool(self.notes) and plugged and not self.running,
        )  # fmt: skip

    def start(self):
        if self.app.busy():
            raise ValueError("Espera a que termine el trabajo en curso: la medida saldría mal")
        with self.lock:
            if self.running:
                return
            self.running, self.halt, self.part, self.text, self.error, self.begun = True, False, 0.0, "Empezando", None, time.time()
        threading.Thread(target=self.work, daemon=True).start()

    def stop(self):
        self.halt = True

    def skip(self):
        """No medir ahora. No se vuelve a preguntar en este equipo; se puede medir desde «Mi PC»."""
        self.stop()
        data = tuning.saved()
        data["saltado"] = tuning.signature(self.pc())
        tuning.keep(data)
        self.look()

    def say(self, text, part=0.0):
        if self.halt or self.app.closed.is_set():
            raise tuning.Halted
        self.text, self.part = text, max(self.part, part)

    def work(self):
        try:
            self.app.twins.stop()
            self.app.unload()
            pc = self.pc()
            out = tuning.measure(self.app.library.models, pc, self.say)
            if table := out.get("disco"):
                self.app.machine.keep(tuning.between(table, tuning.automatic(pc)["lecturas"]))
        except tuning.Halted:
            pass
        except Exception as exc:  # noqa: BLE001 - la aplicación funciona igual sin medir
            traceback.print_exc(file=self.app.log)
            self.error = f"No se pudo medir este equipo: {exc}. Puedes usar KiboEngine igual, con ajustes prudentes."
        finally:
            self.look()
            self.running = False
