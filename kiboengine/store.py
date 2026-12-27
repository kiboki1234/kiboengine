"""Bounded, row-addressable SafeTensors reader with a byte-budgeted scan-resistant cache."""

import json
import math
import mmap
import struct
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

DTYPES = {"F16": (torch.float16, 2), "BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4)}
DTYPES |= {"I64": (torch.int64, 8)}  # escalas de adaptadores


@dataclass(frozen=True)
class TensorInfo:
    path: Path
    offset: int
    shape: tuple
    dtype: str
    nbytes: int


class Store:
    reuse = None

    @property
    def cached(self):
        return self._cached + (self.reuse.used if self.reuse else 0)

    def __init__(self, root, cache_bytes=0, policy="fixed"):
        if sys.byteorder != "little":
            raise ValueError("Little-endian host required")
        self.root = Path(root)
        single = self.root.is_file()
        if single:
            self.root = self.root.parent
        self.mapped = False
        self.info = {}
        self.files = {}
        self.policy = policy
        self.freq = Counter()
        self.cache = OrderedDict()
        self.cache_bytes = int(cache_bytes)
        self.shared_only = False
        self.released_bytes = 0
        self._cached = 0
        if self.cache_bytes < 0:
            raise ValueError("Negative cache")
        self.read_bytes = self.hit_bytes = self.requests = 0
        index = self.root / "model.safetensors.index.json"
        if not single and not index.exists() and not (self.root / "model.safetensors").exists():
            index = self.root / "diffusion_pytorch_model.safetensors.index.json"
        mapping = (
            json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not single and index.exists()
            else None
        )
        names = (
            sorted(set(mapping.values()))
            if mapping is not None
            else [Path(root).name if single else "model.safetensors"]
        )
        for name in names:
            p = (self.root / name).resolve()
            if not p.is_relative_to(self.root.resolve()):
                raise ValueError("Invalid shard path")
            with p.open("rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                if not 0 < hlen <= 100_000_000 or hlen > p.stat().st_size - 8:
                    raise ValueError("Invalid header")
                header = json.loads(f.read(hlen))
            spans = sorted(obj["data_offsets"] for key, obj in header.items() if key != "__metadata__")
            cursor = 0
            for left, right in spans:
                if left != cursor or right <= left:
                    raise ValueError("Overlapping or noncontiguous tensor data")
                cursor = right
            if cursor != p.stat().st_size - 8 - hlen:
                raise ValueError("Invalid data region length")
            for key, obj in header.items():
                if key == "__metadata__" or (mapping is not None and mapping.get(key) != name):
                    continue
                dtype = obj["dtype"]
                shape = tuple(obj["shape"]) or (1,)
                a, b = obj["data_offsets"]
                if dtype not in DTYPES:
                    raise ValueError(f"Unsupported dtype: {key} {dtype}")
                if (
                    any(not isinstance(i, int) or i <= 0 for i in shape)
                    or not shape
                    or not 0 <= a <= b <= p.stat().st_size - 8 - hlen
                    or b - a != math.prod(shape) * DTYPES[dtype][1]
                ):
                    raise ValueError(f"Invalid tensor {key}")
                if key in self.info:
                    raise ValueError(f"Duplicate tensor {key}")
                self.info[key] = TensorInfo(p, 8 + hlen + a, shape, dtype, b - a)
        if mapping is not None and set(mapping) != set(self.info):
            raise ValueError("Incomplete shard index")

    def close(self):
        for f in self.files.values():
            f.close()
        self.files.clear()
        self.cache.clear()
        self._cached = 0
        if self.reuse:
            self.reuse.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def lookup(self, ck, n):
        if self.reuse and ".experts." in ck[0]:
            value = self.reuse.lookup(ck, n)
            if value is not None:
                self.hit_bytes += n
            return value
        if self.policy == "adaptive":
            if len(self.freq) >= 65536 and ck not in self.freq:
                self.freq.clear()
            self.freq[ck] += 1
        if ck in self.cache:
            self.hit_bytes += n
            self.cache.move_to_end(ck)
            return self.cache[ck]
        return None

    def admit(self, ck, out, n):
        if getattr(self, "shared_only", False) and ".experts." in ck[0]:
            if self.reuse:
                self.reuse.admit(ck, out, n)
            return
        limit = self.cache_bytes - (self.reuse.limit if self.reuse else 0)
        if n > limit:
            return
        if self.policy == "adaptive":
            while self.cache and self._cached + n > limit:
                victim = next(iter(self.cache))
                if self.freq[ck] <= self.freq[victim]:
                    return
                v = self.cache.pop(victim)
                self._cached -= v.numel() * v.element_size()
        if self._cached + n <= limit:
            self.cache[ck] = out
            self._cached += n

    def moved_to_gpu(self, slot):
        # A packed block may serve several different tiles. Keep that cache independent.
        if not hasattr(self, "blocks"):
            value = self.cache.pop(slot, None)
            if value is not None:
                self._cached -= value.numel() * value.element_size()

    def shrink(self, target):
        """Evict only reusable blocks, between projections after the prefetch has joined."""
        self.cache_bytes = min(self.cache_bytes, max(0, target))
        before = self.cached
        if self.reuse and self.reuse.limit:
            self.reuse.release()
        while self.cached > self.cache_bytes and self.cache:
            _, value = self.cache.popitem(last=False)
            self._cached -= value.numel() * value.element_size()
        self.released_bytes = getattr(self, "released_bytes", 0) + before - self.cached

    def rows(self, key, start=0, end=None):
        t = self.info[key]
        end = t.shape[0] if end is None else end
        if not 0 <= start < end <= t.shape[0]:
            raise ValueError("Invalid rows")
        stride = math.prod(t.shape[1:]) * DTYPES[t.dtype][1]
        n = (end - start) * stride
        ck = (key, start, end)
        self.requests += 1
        cached = self.lookup(ck, n)
        if cached is not None:
            return cached
        if t.path not in self.files:
            self.files[t.path] = t.path.open("rb", buffering=0)
        f = self.files[t.path]
        offset = t.offset + start * stride
        if self.mapped and n >= 2**16:
            delta = offset % mmap.ALLOCATIONGRANULARITY
            # Only this tile is mapped. torch owns the view until the last tensor is released.
            region = mmap.mmap(f.fileno(), n + delta, access=mmap.ACCESS_COPY, offset=offset - delta)
            out = torch.frombuffer(region, dtype=DTYPES[t.dtype][0], offset=delta).view(
                end - start, *t.shape[1:]
            )
            self.read_bytes += n
            self.admit(ck, out, n)
            return out
        f.seek(offset)
        out = torch.empty((end - start, *t.shape[1:]), dtype=DTYPES[t.dtype][0])
        view = memoryview(out.view(torch.uint8).numpy()).cast("B")
        pos = 0
        while pos < n:
            got = f.readinto(view[pos:])
            if not got:
                raise IOError("Truncated tensor")
            pos += got
        self.read_bytes += n
        # Fixed admission avoids evicting all cached blocks on every sequential scan.
        self.admit(ck, out, n)
        return out
