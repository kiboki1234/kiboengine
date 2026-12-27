"""Optional Windows PDH GPU counters, filtered to this process."""

import ctypes as ct
import os


class _Value(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]


class _Item(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("counter", _Value)]


class GPUCounters:
    def __init__(self):
        self.query = ct.c_void_p()
        self.counters = {}
        self.prefix = f"pid_{os.getpid()}_"
        if os.name != "nt":
            return
        self.pdh = ct.WinDLL("pdh.dll")
        if self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            return
        for kind in ("Shared", "Dedicated"):
            counter = ct.c_void_p()
            path = rf"\GPU Process Memory(*)\{kind} Usage"
            if not self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(counter)):
                self.counters[kind.lower() + "_gpu_peak"] = counter

    def sample(self):
        if not self.counters or self.pdh.PdhCollectQueryData(self.query):
            return
        for name, counter in self.counters.items():
            size, count = ct.c_uint32(), ct.c_uint32()
            args = (counter, 0x400, ct.byref(size), ct.byref(count))
            self.pdh.PdhGetFormattedCounterArrayW(*args, None)
            if not 0 < size.value <= 16 * 2**20:
                continue
            data = ct.create_string_buffer(size.value)
            if self.pdh.PdhGetFormattedCounterArrayW(*args, data):
                continue
            if count.value * ct.sizeof(_Item) > len(data):
                continue
            entries = (_Item * count.value).from_buffer(data)
            amounts = [
                row.counter.value
                for row in entries
                if row.name and row.name.startswith(self.prefix) and row.counter.status in (0, 1)
            ]
            if amounts:
                yield name, sum(amounts)

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = ct.c_void_p()
            self.counters.clear()
