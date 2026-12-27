"""Convivencia: el motor cede el equipo a las demás aplicaciones.

Dos capas. Al planificar, ``share`` limita la fracción de núcleos, RAM libre y
VRAM libre que puede pedir el motor. Durante la generación, ``Governor`` baja
la prioridad del proceso y reparte pausas entre operaciones según la carga de
las otras aplicaciones, la memoria libre y si hay alguien usando el equipo.

Las pausas no cambian ningún cálculo. Los hilos se fijan al inicio porque otro
número de hilos puede cambiar el orden de las sumas FP32.
"""

import os
import time
from dataclasses import dataclass

import psutil
import torch

from .resources import MIB, CachePressure


@dataclass(frozen=True)
class Mode:
    share: float  # fracción de núcleos, RAM libre y VRAM libre
    active: float  # fracción de tiempo trabajando mientras se usa el equipo
    floor: float  # mínimo con el equipo ocupado por otras tareas


MODES = {
    "silencioso": Mode(0.25, 0.35, 0.10),
    "equilibrado": Mode(0.50, 0.90, 0.50),
    "maximo": None,  # comportamiento anterior, sin límites de convivencia
}
DEFAULT = "equilibrado"
IDLE_SECONDS = 300
TICK = 0.5
MIN_WORK = 0.05
MAX_PAUSE = 5.0


def settle():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


def idle_seconds():
    """Segundos sin teclado ni ratón. 0 si no se puede saber o hay pantalla completa."""
    if os.name != "nt":
        return 0.0
    import ctypes as ct

    class LastInput(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("tick", ct.c_uint32)]

    try:
        state = ct.c_int()
        # 2, 3 y 4: aplicación a pantalla completa, juego o presentación
        if ct.windll.shell32.SHQueryUserNotificationState(ct.byref(state)) == 0 and state.value in (
            2,
            3,
            4,
        ):
            return 0.0
        info = LastInput(ct.sizeof(LastInput), 0)
        if not ct.windll.user32.GetLastInputInfo(ct.byref(info)):
            return 0.0
        return ((ct.windll.kernel32.GetTickCount() - info.tick) & 0xFFFFFFFF) / 1000
    except (AttributeError, OSError):
        return 0.0


class Load:
    """CPU usada por los demás procesos entre dos muestras, de 0 a 1."""

    def __init__(self):
        self.proc = psutil.Process()
        self.last = self.read()

    def read(self):
        t = psutil.cpu_times()
        idle = t.idle + getattr(t, "iowait", 0.0)
        # En Linux guest ya está incluido en user.
        total = sum(t) - getattr(t, "guest", 0.0) - getattr(t, "guest_nice", 0.0)
        own = self.proc.cpu_times()
        return total, total - idle, own.user + own.system

    def others(self):
        now = self.read()
        total, busy, own = (b - a for a, b in zip(self.last, now, strict=True))
        self.last = now
        return min(1.0, max(0.0, (busy - own) / total)) if total > 0 else 0.0


def target(mode, others, idle, low_memory):
    """Fracción de tiempo de trabajo deseada."""
    # Con poca RAM no se acelera. Bajar al mínimo solo alargaría la ocupación de memoria.
    if idle >= IDLE_SECONDS and others < 0.30 and not low_memory:
        return 1.0
    room = min(1.0, max(0.0, (0.90 - others) / 0.40))
    return mode.floor + (mode.active - mode.floor) * room


class Governor:
    def __init__(
        self,
        mode,
        reserve,
        *,
        clock=time.perf_counter,
        sleep=time.sleep,
        others=None,
        idle=idle_seconds,
        available=lambda: psutil.virtual_memory().available,
        settle=settle,
    ):
        self.name = mode
        self.mode = MODES[mode]
        self.reserve = reserve
        self.clock, self.sleep, self.idle, self.available = clock, sleep, idle, available
        self.settle = settle
        self.others = others or Load().others
        self.duty = self.mode.active
        self.mark = self.checked = clock()
        self.worked = self.paused = 0.0
        self.low_memory_ticks = self.ticks = 0
        self.min_duty = self.max_duty = self.duty
        self.saved = {}
        self.hard_limit = float("inf")

    def update(self, now):
        self.checked = now
        low = self.available() < self.reserve
        goal = target(self.mode, self.others(), self.idle(), low)
        # Ceder enseguida y recuperar poco a poco evita oscilaciones.
        self.duty = goal if goal < self.duty else round(min(goal, self.duty + 0.10), 3)
        self.ticks += 1
        self.low_memory_ticks += low
        self.min_duty = min(self.min_duty, self.duty)
        self.max_duty = max(self.max_duty, self.duty)

    def begin(self):
        """Olvida la espera entre solicitudes para no cobrarla como trabajo."""
        self.mark = self.clock()

    def step(self):
        """Llamar entre operaciones, desde el hilo que genera."""
        now = self.clock()
        work = now - self.mark
        if now - self.checked >= TICK:
            self.update(now)
        if self.duty >= 1:
            self.worked += work
            self.mark = now
            return
        if work < MIN_WORK:
            return  # Acumular evita sincronizar la GPU en cada operación pequeña.
        # Sin esperar a la GPU, seguiría ocupada con lo encolado durante la pausa.
        self.settle()
        start = now = self.clock()
        work = now - self.mark
        self.worked += work
        # En tramos cortos, para recuperar el ritmo si el equipo queda libre.
        while (owed := min(MAX_PAUSE, work * (1 / self.duty - 1)) - (now - start)) > 0.001:
            self.sleep(min(TICK, owed))
            now = self.clock()
            if now - self.checked >= TICK:
                self.update(now)
        self.paused += now - start
        self.mark = now

    def __enter__(self):
        proc = psutil.Process()
        quiet = self.name == "silencioso"
        if os.name == "nt":
            cpu = psutil.IDLE_PRIORITY_CLASS if quiet else psutil.BELOW_NORMAL_PRIORITY_CLASS
            io = (psutil.IOPRIO_VERYLOW if quiet else psutil.IOPRIO_LOW,)
        else:
            cpu = max(proc.nice(), 19 if quiet else 10)
            io = (psutil.IOPRIO_CLASS_IDLE,) if quiet else (psutil.IOPRIO_CLASS_BE, 7)
        for field, call, value in (("nice", proc.nice, (cpu,)), ("ionice", proc.ionice, io)):
            try:
                before = call()
                call(*value)
                self.saved[field] = before
            except (psutil.Error, OSError, ValueError, AttributeError):
                pass  # Sin permiso o sin soporte: quedan las pausas y los presupuestos.
        self.mark = self.checked = self.clock()
        return self

    def __exit__(self, *exc):
        proc = psutil.Process()
        for field, value in self.saved.items():
            try:
                if field == "ionice" and isinstance(value, tuple):
                    proc.ionice(*value)
                else:
                    getattr(proc, field)(value)
            except (psutil.Error, OSError, ValueError):
                pass
        self.saved.clear()

    def report(self):
        return dict(
            mode=self.name,
            paused_s=round(self.paused, 3),
            worked_s=round(self.worked, 3),
            min_duty=round(self.min_duty, 3),
            max_duty=round(self.max_duty, 3),
            samples=self.ticks,
            low_memory_samples=self.low_memory_ticks,
            reserve_mib=self.reserve // MIB,
        )


def hard_limit(ram_limit):
    """Superar el presupuesto cortés suelta caché. Solo aborta el tope del modo maximo."""
    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    return max(ram_limit, min(int(vm.total * 0.85), rss + vm.available - 512 * MIB))


def memory_reserve():
    """RAM que se intenta dejar libre: 8 % del total, sin exigir más de lo que ya había."""
    vm = psutil.virtual_memory()
    return int(max(512 * MIB, min(vm.total * 0.08, vm.available * 0.4)))


class coexist:
    """Activa el gobernador mientras dura el bloque. ``maximo`` no hace nada.

    Con un motor de texto conecta también la vigilancia de RAM. Sin motor, quien
    llama reparte el gobernador, como hace el vídeo entre sus etapas.
    """

    def __init__(self, engine, mode):
        self.engine = engine
        self.governor = Governor(mode, memory_reserve()) if MODES[mode] else None

    def __enter__(self):
        if self.governor:
            self.governor.__enter__()
            if self.engine is not None:
                self.governor.hard_limit = hard_limit(self.engine.ram_limit)
                self.engine.governor = self.governor
                self.engine.pressure = CachePressure(
                    self.engine.store, self.engine.ram_limit, self.governor.reserve
                )
        return self.governor

    def __exit__(self, *exc):
        if self.engine is not None:
            self.engine.governor = None
        if self.governor:
            self.governor.__exit__(*exc)


def add_coexistence(parser):
    parser.add_argument(
        "--convivencia",
        choices=list(MODES),
        default=DEFAULT,
        help="Cuánto cede el motor a las demás aplicaciones. maximo usa todo lo disponible",
    )
