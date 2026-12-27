"""Local resource snapshot and conservative process budgets. All sizes in MiB."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import psutil
import torch

MIB = 2**20


class CachePressure:
    """Shed optional CPU cache if competing applications consume the startup reserve."""

    def __init__(self, store, limit, reserve=512 * MIB):
        self.store = store
        self.limit = limit
        self.reserve = reserve
        self.next_check = 0.0

    def check(self, rss):
        if not self.store.cached:
            return
        now = monotonic()
        if now < self.next_check and rss + 64 * MIB < self.limit:
            return
        self.next_check = now + 1.0
        shortfall = max(self.reserve - psutil.virtual_memory().available, rss + 64 * MIB - self.limit)
        if shortfall > 0:
            self.store.shrink(self.store.cached - max(64 * MIB, shortfall))


@dataclass(frozen=True)
class Resources:
    cores: int
    ram_total: int
    ram_free: int
    rss: int
    vram_total: int
    vram_free: int
    disk_free: int
    gpu: str | None = None
    share: float = 1.0  # fracción que el motor puede pedir (ver courtesy.py)

    @property
    def threads(self):
        return max(1, min(16, self.cores - 1, int(self.cores * self.share)))

    @property
    def ram(self):
        # RSS is already charged against available memory. Reserve space for other software.
        reserve = max(512, min(2048, self.ram_free // 6))
        usable = min(self.ram_free - reserve, int(self.ram_free * self.share))
        return max(0, min(self.ram_total * 85 // 100, self.rss + usable))

    @property
    def vram(self):
        return min(self.vram_free * 4 // 5, int(self.vram_free * self.share))

    def budgets(self, args, *, video=False):
        ram = min(args.ram_mib or self.ram, self.ram)
        vram = min(args.vram_mib or self.vram, self.vram)
        if args.low_memory:
            ram = min(ram, 5376 if video else 4608)
            vram = min(vram, 1480)
        return ram, vram


def add_memory_mode(parser):
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Limit RAM estimates to 5376 MiB for video or 4608 MiB for text and CUDA to 1480 MiB",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Preview placement and budgets without inference"
    )


def detect(path=None, device="auto"):
    proc = psutil.Process()
    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    try:
        cores = min(cores, len(proc.cpu_affinity()))
    except (AttributeError, psutil.Error, OSError):
        pass
    free = total = 0
    name = None
    if device != "cpu":
        try:
            if torch.cuda.is_available():
                index = torch.device(device).index if device.startswith("cuda") else None
                free, total = torch.cuda.mem_get_info(index)
                name = torch.cuda.get_device_name(index)
        except (RuntimeError, OSError, AssertionError):
            if device.startswith("cuda"):
                raise
            free = total = 0
    dest = Path(path or ".").resolve()
    while not dest.exists() and dest.parent != dest:
        dest = dest.parent
    disk = shutil.disk_usage(dest).free
    vm = psutil.virtual_memory()
    return Resources(
        max(1, cores),
        vm.total // MIB,
        vm.available // MIB,
        proc.memory_info().rss // MIB,
        total // MIB,
        free // MIB,
        disk // MIB,
        name,
    )
