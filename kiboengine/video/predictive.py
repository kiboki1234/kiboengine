"""Bounded, double-buffered reader for local Wan predictive packs."""

import hashlib
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from .._predict import transform
from ..packed import PackedStore
from ..store import DTYPES
from .pack_wan import BLOCK, STAGES


class PredictiveStore(PackedStore):
    format_version = 2

    def __init__(self, root, stage, folder):
        if stage not in STAGES:
            raise ValueError("Unknown component")
        meta = json.loads((root / "predict.json").read_text(encoding="utf8"))
        if (
            meta["format"] != "wan-predict-v2"
            or hashlib.sha256((folder / "config.json").read_bytes()).hexdigest()
            != meta["configs"][stage]
        ):
            raise ValueError("Wan configuration differs from predictive pack")
        index = (root / stage / "kibo.index.json").read_bytes()
        report = meta["stages"][stage]
        if hashlib.sha256(index).hexdigest() != report["index_sha256"]:
            raise ValueError("Index checksum mismatch")
        sources = json.loads(index)["sources"]
        for name, stamp in sources.items():
            if (folder / name).name != name:
                raise ValueError("Unexpected shard name")
            path = folder / name
            if path.exists() and [path.stat().st_size, path.stat().st_mtime_ns] != stamp:
                raise ValueError("Original weights changed since packing")
        super().__init__(root / stage)
        if self.max_block > BLOCK or any(t.dtype not in ("BF16", "F32") for t in self.info.values()):
            raise ValueError("Unsupported predictive layout")
        self.staging_bytes = 4 * self.max_block
        self.buffers = [bytearray(self.max_block) for _ in range(2)]
        self.slots = []
        self.events = []
        self.position = 0
        self.serial = 0
        self.decode_s = 0.0
        self.pack_hash = report["raw_sha256"]
        self.file = (self.root / "weights.kibo").open("rb", buffering=0)
        self.files[self.root] = self.file
        self.pool = ThreadPoolExecutor(max_workers=1)

    def close(self):
        self.pool.shutdown(wait=True)
        for event in self.events:
            event.synchronize()
        self.slots.clear()
        self.buffers.clear()
        super().close()

    def stats(self):
        return dict(
            predictive=True,
            source_sha256=self.pack_hash,
            weight_requested_bytes=self.logical_bytes,
            decoded_blocks=self.requests,
            decode_crc_s=self.decode_s,
            staging_bytes=(len(self.slots) + 2) * self.max_block,
            read_timer_includes_transfer_submission=bool(self.slots),
        )

    def read(self, record, index):
        if self.position != record["offset"]:
            self.position = self.file.seek(record["offset"])
        buf = memoryview(self.buffers[index])[: record["size"]]
        pos = 0
        while pos < len(buf):
            count = self.file.readinto(buf[pos:])
            if not count:
                raise IOError("Truncated predictive file")
            self.position += count
            pos += count
            self.read_bytes += count
        return buf

    def decode(self, data, record, target, width):
        start = perf_counter()
        size, crc = transform(data, target, width, False)
        if crc != record["crc"] or size != len(target):
            raise IOError("Predictive block checksum mismatch")
        self.requests += 1
        self.decode_s += perf_counter() - start

    def rows(self, key, start=0, end=None):
        info = self.info[key]
        end = info.shape[0] if end is None else end
        if not 0 <= start < end <= info.shape[0]:
            raise ValueError("Invalid rows")
        stride = info.nbytes // info.shape[0]
        width = DTYPES[info.dtype][1]
        result = torch.empty((end - start, *info.shape[1:]), dtype=DTYPES[info.dtype][0])
        self.logical_bytes += (end - start) * stride
        out = memoryview(result.view(torch.uint8).numpy()).cast("B")
        first = bisect_right(self.starts[key], start) - 1
        for i in range(first, len(self.blocks[key])):
            b = self.blocks[key][i]
            a, z = b["start"], b["end"]
            if a >= end:
                break
            data = self.read(b, 0)
            lo, hi = max(a, start), min(z, end)
            dst = out[(lo - start) * stride : (hi - start) * stride]
            if (lo, hi) == (a, z):
                self.decode(data, b, dst, width)
            else:
                tmp = memoryview(bytearray((z - a) * stride))
                self.decode(data, b, tmp, width)
                dst[:] = tmp[(lo - a) * stride : (hi - a) * stride]
        return result

    def to_cuda(self, key, device):
        # The current CUDA stream orders these copies before the layer. An event
        # per slot prevents the CPU from overwriting an outstanding transfer.
        info = self.info[key]
        dtype, width = DTYPES[info.dtype]
        if not self.slots:
            self.slots = [
                torch.empty(self.max_block, dtype=torch.uint8, pin_memory=True) for _ in range(2)
            ]
            self.events = [torch.cuda.Event(blocking=True) for _ in self.slots]
        result = torch.empty(info.shape, dtype=dtype, device=device)
        out = result.view(torch.uint8).flatten()
        self.logical_bytes += info.nbytes
        stride = info.nbytes // info.shape[0]
        records = self.blocks[key]
        future = None
        for i, b in enumerate(records):
            data = self.read(b, 0) if future is None else future.result()
            if i + 1 < len(records):
                future = self.pool.submit(self.read, records[i + 1], (i + 1) % 2)
            j = self.serial % 2
            self.serial += 1
            start, end = stride * b["start"], stride * b["end"]
            slot = self.slots[j][: end - start]
            self.events[j].synchronize()
            self.decode(data, b, memoryview(slot.numpy()), width)
            out[start:end].copy_(slot, non_blocking=True)
            self.events[j].record(torch.cuda.current_stream(device))
        return result
