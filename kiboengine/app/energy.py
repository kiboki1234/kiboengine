"""Cuánta electricidad gasta un trabajo, con los sensores que ya trae el equipo y sin permisos de administrador.

- Tarjeta NVIDIA: nvidia-smi.
- Procesador: los contadores «Energy Meter» de Windows, si el equipo los publica.
- Equipo entero: la descarga de la batería, solo con el cargador desconectado. Es la única cifra completa:
  incluye pantalla, memoria, disco y pérdidas.

Lo que un equipo no publica queda como desconocido. Nunca se rellena con la potencia de catálogo.
"""

import ctypes
import os
import subprocess
import threading
import time

HIDDEN = dict(creationflags=0x08000000) if os.name == "nt" else {}
UNKNOWN_RATE = -0x80000000


class Battery(ctypes.Structure):
    """SYSTEM_BATTERY_STATE. Rate en mW, negativo al descargar."""

    _fields_ = [(n, ctypes.c_ubyte) for n in ("plugged", "present", "charging", "discharging")]
    _fields_ += [("spare", ctypes.c_ubyte * 4), ("full", ctypes.c_ulong), ("left", ctypes.c_ulong), ("rate", ctypes.c_long)]
    _fields_ += [("time", ctypes.c_ulong), ("alert1", ctypes.c_ulong), ("alert2", ctypes.c_ulong)]


def battery():
    """(enchufado, vatios de descarga o None). (None, None) si no hay batería."""
    if os.name != "nt":
        return None, None
    state = Battery()
    if ctypes.windll.powrprof.CallNtPowerInformation(5, None, 0, ctypes.byref(state), ctypes.sizeof(state)) or not state.present:
        return None, None
    rate = state.rate
    return bool(state.plugged), -rate / 1000 if state.discharging and rate != UNKNOWN_RATE and rate < 0 else None


def processor_plan():
    """Lo que el plan de energía de Windows permite al procesador con cargador. Solo lee."""
    if os.name != "nt":
        return None

    def guid(text):
        out = (ctypes.c_ubyte * 16)()
        ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p("{" + text + "}"), out)
        return out

    api, scheme = ctypes.windll.powrprof, ctypes.c_void_p()
    if api.PowerGetActiveScheme(None, ctypes.byref(scheme)):
        return None
    found = {}
    try:
        for name, setting in dict(limit="bc5038f7-23e0-4960-96da-33abaf5935ec", boost="be337238-0d82-4146-a960-4f3749d470c7", mhz="75b0ae3f-bce0-45a7-8c89-c9611c25e100").items():
            value = ctypes.c_ulong()
            group, item = guid("54533251-82be-4824-96c1-47b60b740d00"), guid(setting)
            if not api.PowerReadACValueIndex(None, scheme, group, item, ctypes.byref(value)):
                found[name] = value.value
    finally:
        ctypes.windll.kernel32.LocalFree(scheme)
    return found


class Counters:
    """Contadores de rendimiento de Windows, sin PowerShell."""

    WANTED = dict(meter=r"\Energy Meter(*)\Power", boost=r"\Processor Information(*)\% Processor Performance", base=r"\Processor Information(*)\Processor Frequency")

    class Item(ctypes.Structure):
        _fields_ = [("name", ctypes.c_wchar_p), ("status", ctypes.c_ulong), ("value", ctypes.c_double)]

    def __init__(self):
        self.pdh, self.query, self.found = ctypes.windll.pdh, ctypes.c_void_p(), {}
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)):
            raise OSError("Sin contadores de rendimiento")
        for name, path in self.WANTED.items():
            handle = ctypes.c_void_p()
            if not self.pdh.PdhAddEnglishCounterW(self.query, ctypes.c_wchar_p(path), None, ctypes.byref(handle)):
                self.found[name] = handle
        self.pdh.PdhCollectQueryData(self.query)

    def read(self):
        self.pdh.PdhCollectQueryData(self.query)
        out = {}
        for name, handle in self.found.items():
            size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
            self.pdh.PdhGetFormattedCounterArrayW(handle, 0x200, ctypes.byref(size), ctypes.byref(count), None)
            if not size.value:
                continue
            room = ctypes.create_string_buffer(size.value)
            if self.pdh.PdhGetFormattedCounterArrayW(handle, 0x200, ctypes.byref(size), ctypes.byref(count), room):
                continue
            items = ctypes.cast(room, ctypes.POINTER(self.Item))
            out[name] = {items[i].name: items[i].value for i in range(count.value) if items[i].status in (0, 1)}
        return out

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


def package(meter):
    """Vatios del procesador entero. Los contadores van en mW y repiten el mismo consumo por zonas."""
    whole = [v for k, v in meter.items() if k.upper().endswith("PKG")]
    return sum(whole) / 1000 if whole and sum(whole) > 0 else None


class Meter:
    """Toma muestras cada medio segundo hasta ``close``. Cada una: instante y vatios de cada sensor."""

    def __init__(self, every=0.5):
        self.every, self.samples, self.over = every, [], threading.Event()
        self.gpu, self.sensors, self.smi = None, {}, None
        try:
            query = ["nvidia-smi", "--id=0", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits", f"--loop-ms={int(every * 1000)}"]
            self.smi = subprocess.Popen(query, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, **HIDDEN)
            threading.Thread(target=self.listen, daemon=True).start()
        except OSError:
            pass
        self.thread = threading.Thread(target=self.follow, daemon=True)
        self.thread.start()

    def listen(self):
        for line in self.smi.stdout:
            try:
                self.gpu = tuple(float(x) for x in line.split(","))
            except ValueError:
                self.gpu = None  # la tarjeta no publica su consumo

    def follow(self):
        counters = None
        try:
            counters = Counters() if os.name == "nt" else None
        except (OSError, AttributeError):
            pass
        while not self.over.wait(self.every):
            plugged, whole = battery()
            found = counters.read() if counters else {}
            self.sensors.update(found.get("meter", {}))
            boost, base = found.get("boost", {}), found.get("base", {})
            total = next((boost[k] for k in ("_Total", "0,_Total") if k in boost), None)
            base = next((base[k] for k in ("0,0", "_Total", "0,_Total") if base.get(k)), None)
            self.samples.append(dict(
                t=time.perf_counter(), plugged=plugged, system=whole, gpu=self.gpu and self.gpu[0], gpu_mhz=self.gpu and self.gpu[1],
                cpu=package(found.get("meter", {})), ghz=total * base / 1e5 if total and base else None,
            ))  # fmt: skip
        if counters:
            counters.close()

    def close(self):
        self.over.set()
        self.thread.join(5)
        if self.smi:
            self.smi.kill()
            try:
                self.smi.wait(5)
            except subprocess.TimeoutExpired:
                pass  # Windows a veces tarda en cerrarlo: lo ya medido vale igual

    def mean(self, begin, end):
        return average(self.samples, begin, end)


def average(samples, begin, end):
    """Media de cada sensor entre dos instantes. Exige que haya medido casi todo el tramo."""
    part = [s for s in samples if begin <= s["t"] <= end]
    out = {}
    for name in ("system", "cpu", "gpu", "ghz", "gpu_mhz"):
        known = [s[name] for s in part if s[name] is not None]
        out[name] = round(sum(known) / len(known), 2) if len(known) >= 3 and len(known) >= 0.8 * len(part) else None
    out["plugged"] = part[-1]["plugged"] if part else None
    return out
