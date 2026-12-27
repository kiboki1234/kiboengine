"""Cold-start Wan inference. All predictive blocks live only for one diffusion pass."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import psutil
import torch

from .._predict import transform
from ..resources import MIB
from ..store import DTYPES, Store
from .pack_wan import BLOCK


class BlockCache:
    """Small immutable CPU cache. A miss streams the original bytes directly."""

    def __init__(self, limit):
        self.limit = limit
        self.blocks = {}
        self.size = self.hits = self.raw = 0
        self.work = bytearray(BLOCK)

    def remember(self, key, raw):
        if key in self.blocks or len(raw) > self.limit - self.size:
            return
        parts = []
        for pos in range(0, len(raw), BLOCK):
            src = raw[pos : pos + BLOCK]
            n, crc = transform(src, self.work, 4, True)
            parts.append((bytes(memoryview(self.work)[:n]), crc))
            self.size += n
        self.raw += len(raw)
        self.blocks[key] = parts

    def restore(self, key, dst):
        if key not in self.blocks:
            return False
        pos = 0
        for data, crc in self.blocks[key]:
            target = dst[pos : pos + BLOCK]
            if transform(data, target, 4, False) != (len(target), crc):
                raise IOError("Corrupted online prediction")
            pos += len(target)
        if pos != len(dst):
            raise IOError("Incomplete online prediction")
        self.hits += pos
        return True


class OnlineStore(Store):
    """Learn the actual weight order once. Read ahead only inside the same step."""

    def __init__(self, source, ram_bytes):
        super().__init__(source)
        largest = max(t.nbytes for t in self.info.values())
        if largest > 216 * MIB or any(t.dtype != "F32" for t in self.info.values()):
            raise ValueError("Expected the Wan 2.2 TI2V FP32 transformer")
        # Reserve headroom for context, driver and text projections. Free all
        # pageable buffers before the high-memory CPU decoder starts.
        free = min(ram_bytes - psutil.Process().memory_info().rss, psutil.virtual_memory().available)
        budget = min(1344 * MIB, free - 896 * MIB)
        if budget < largest + 4 * BLOCK:
            raise MemoryError("Insufficient headroom for online prediction")
        self.staging_bytes = 4 * BLOCK
        count = min(3, (budget - self.staging_bytes) // largest)
        self.pool_bytes = count * largest
        self.codec = BlockCache(budget - self.pool_bytes - self.staging_bytes)
        self.buffers = [memoryview(bytearray(largest)) for _ in range(count)]
        self.slots = [torch.empty(BLOCK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.events = [torch.cuda.Event(blocking=True) for _ in self.slots]
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.order = []
        self.learning = True
        self.serial = self.prefetched = self.context_bytes = self.context_hits = 0

    def close(self):
        self.pool.shutdown(wait=True)
        for event in self.events:
            event.synchronize()
        self.buffers.clear()
        self.slots.clear()
        self.codec.blocks.clear()
        super().close()

    def stats(self):
        return dict(
            online_prediction=True,
            online_packed_bytes=self.codec.size,
            online_raw_bytes=self.codec.raw,
            online_hit_bytes=self.codec.hits,
            prefetch_bytes=self.pool_bytes,
            prefetched_tensors=self.prefetched,
            context_cache_bytes=self.context_bytes,
            context_cache_hits=self.context_hits,
            package_bytes_written=0,
        )

    def fill(self, key, buffer):
        info = self.info[key]
        dst = buffer[: info.nbytes]
        if self.codec.restore(key, dst):
            return dst
        if info.path not in self.files:
            self.files[info.path] = info.path.open("rb", buffering=0)
        fp = self.files[info.path]
        fp.seek(info.offset)
        pos = 0
        while pos < len(dst):
            n = fp.readinto(dst[pos:])
            if not n:
                raise IOError("Truncated transformer tensor")
            self.read_bytes += n
            pos += n
        if self.learning and self.order and key == self.order[-1]:
            self.codec.remember(key, dst)
        return dst

    def submit(self, buffer):
        key = next(self.upcoming, None)
        if key is not None:
            self.pending.append((key, buffer, self.pool.submit(self.fill, key, buffer)))

    def start_step(self):
        if not self.learning:
            self.upcoming = iter(self.order)
            for buf in self.buffers:
                self.submit(buf)

    def end_step(self):
        if self.pending:
            raise RuntimeError("Wan weight traversal ended early")
        self.learning = False

    def to_cuda(self, key, device):
        if self.learning:
            # All cross-attention key/value matrices will be replaced by
            # their exact, invariant outputs on subsequent timesteps.
            if ".attn2.to_k." not in key and ".attn2.to_v." not in key:
                self.order.append(key)
            data = self.fill(key, self.buffers[0])
        else:
            if not self.pending or self.pending[0][0] != key:
                raise RuntimeError(f"Wan weight traversal changed at {key}")
            _, buffer, future = self.pending.popleft()
            data = future.result()
            self.prefetched += 1
        info = self.info[key]
        result = torch.empty(info.shape, device=device, dtype=DTYPES[info.dtype][0])
        out = result.view(torch.uint8).flatten()
        for pos in range(0, len(data), BLOCK):
            j = self.serial % 2
            self.serial += 1
            src = data[pos : pos + BLOCK]
            slot = self.slots[j][: len(src)]
            self.events[j].synchronize()
            memoryview(slot.numpy())[:] = src
            out[pos : pos + len(src)].copy_(slot, non_blocking=True)
            self.events[j].record(torch.cuda.current_stream(device))
        if not self.learning:
            self.submit(buffer)
        return result


class FixedTextProjection(torch.nn.Module):
    """One K or V for the fixed prompt of a single Wan denoise call."""

    def __init__(self, layer, counters):
        super().__init__()
        self.layer = layer
        self.counters = counters
        self.rows = None

    def forward(self, x):
        if torch.is_grad_enabled() or x.ndim != 3 or x.dtype != torch.float32:
            raise ValueError("Expected fixed FP32 text in inference mode")
        if self.rows is None:
            result = self.layer(x)
            raw = result.detach().cpu().contiguous()
            self.shape = raw.shape
            # Padding rows are usually identical. Compare bits including signed
            # zero and retain a literal row even for a completely constant input.
            self.rows = []
            for item in raw:
                bits = item.view(torch.int32).numpy()
                different = np.flatnonzero((bits != bits[-1]).any(axis=1))
                n = int(different[-1]) + 2 if len(different) else 1
                self.rows.append(item[:n].clone())
                self.counters.context_bytes += self.rows[-1].nbytes
            return result
        if x.shape[:2] != self.shape[:2]:
            raise ValueError("Changed text batch during Wan diffusion")
        host = torch.empty(self.shape, dtype=torch.float32)
        for target, rows in zip(host, self.rows, strict=True):
            target.numpy()[: len(rows)] = rows.numpy()
            target.numpy()[len(rows) :] = rows[-1].numpy()
        self.counters.context_hits += 1
        return host.to(x.device)


@contextmanager
def fixed_text(model, store):
    """Install after parameter binding and discard before any new prompt."""
    changed = []
    try:
        for block in model.blocks:
            for name in ("to_k", "to_v"):
                original = getattr(block.attn2, name)
                changed.append((block.attn2, name, original))
                setattr(block.attn2, name, FixedTextProjection(original, store))
        yield
    finally:
        for attn, name, original in changed:
            setattr(attn, name, original)
