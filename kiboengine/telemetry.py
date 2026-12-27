"""Process counters and system-wide samples. None means unavailable."""

import ctypes
import os
import shutil
import subprocess
import threading
import time

import psutil
import torch

from .wddm import GPUCounters


def system_cache(vm):
    if os.name != "nt":
        return getattr(vm, "cached", None)
    from ctypes import wintypes

    class Performance(ctypes.Structure):
        _fields_ = (
            [("cb", wintypes.DWORD)]
            + [
                (name, ctypes.c_size_t)
                for name in "commit limit peak total free cache kernel paged nonpaged page_size".split()
            ]
            + [(name, wintypes.DWORD) for name in ("handles", "processes", "threads")]
        )

    info = Performance()
    if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
        return info.cache * info.page_size


def disk_bytes():
    try:
        io = psutil.disk_io_counters()
        return io.read_bytes if io else None
    except (OSError, RuntimeError):
        return None


class Monitor:
    def __init__(self, cuda=False):
        self.process = psutil.Process()
        self.cuda = cuda
        self.stop = threading.Event()
        self.samples = {}
        self.swap_enabled = True
        self.smi = None
        self.gpu_mem = GPUCounters() if cuda else None

    def peak(self, key, value):
        if value is not None:
            self.samples[key] = max(value, self.samples.get(key, 0))

    def sample(self):
        mem = self.process.memory_info()
        vm = psutil.virtual_memory()
        self.peak("rss_peak", mem.rss)
        self.peak("vms_peak", mem.vms)
        self.peak("system_used_peak", vm.total - vm.available)
        self.peak("system_cache_peak", system_cache(vm))
        self.peak("process_private_peak", getattr(mem, "private", None))
        if self.gpu_mem:
            for key, value in self.gpu_mem.sample():
                self.peak(key, value)
        if self.swap_enabled:
            try:
                self.peak("system_swap_peak", psutil.swap_memory().used)
            except (RuntimeError, OSError):
                self.swap_enabled = False

    def loop(self):
        while not self.stop.wait(0.05):
            self.sample()

    def gpu_loop(self):
        previous = None
        for line in self.smi.stdout:
            try:
                used, util, power = (float(v) for v in line.strip().split(","))
                self.peak("board_memory_peak", int(used * 2**20))
                self.peak("gpu_util_peak_percent", util)
                self.peak("board_watts_peak", power)
                now = time.monotonic()
                if previous is not None:
                    t, w = previous
                    self.samples["board_joules_sampled"] = (
                        self.samples.get("board_joules_sampled", 0) + (now - t) * (w + power) / 2
                    )
                    self.samples["board_sample_seconds"] = (
                        self.samples.get("board_sample_seconds", 0) + now - t
                    )
                previous = now, power
            except ValueError:
                continue

    def __enter__(self):
        self.worker = threading.Thread(target=self.loop, daemon=True)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
            if shutil.which("nvidia-smi"):
                self.smi = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "250",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.gpu = threading.Thread(target=self.gpu_loop, daemon=True)
                self.gpu.start()
        self.sample()
        self.before = disk_bytes()
        self.faults = getattr(self.process.memory_info(), "num_page_faults", None)
        self.process.cpu_percent()
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()
        self.samples["cpu_process_percent"] = self.process.cpu_percent()
        after = disk_bytes()
        if self.before is not None and after is not None:
            self.samples["system_disk_read_bytes"] = after - self.before
        if self.faults is not None:
            self.samples["page_faults"] = self.process.memory_info().num_page_faults - self.faults
        self.sample()
        if self.gpu_mem:
            self.gpu_mem.close()
        if self.smi:
            self.smi.terminate()
            self.smi.wait()
            self.gpu.join()
            self.smi.stdout.close()
        if self.cuda:
            self.samples.update(
                cuda_allocated_peak=torch.cuda.max_memory_allocated(),
                cuda_reserved_peak=torch.cuda.max_memory_reserved(),
            )
        for key in (
            "shared_gpu_peak",
            "system_swap_peak",
            "physical_ssd_bytes_per_token",
            "system_disk_read_bytes",
            "energy_joules",
            "total_pcie_bytes",
        ):
            self.samples.setdefault(key, None)
