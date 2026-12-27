"""Lossless indexed blocks; byte-plane shuffle + zlib, SHA-256 per block."""

import hashlib
import json
import math
import shutil
from bisect import bisect_right
from pathlib import Path

import torch

from .codecs import decode, encode
from .store import DTYPES, Store, TensorInfo


def pack(source, destination, block_mib=4, method="auto"):
    source = Path(source).resolve()
    dest = Path(destination).resolve()
    if dest == source or dest.is_relative_to(source):
        raise ValueError("Destination must be separate from source")
    budget = int(block_mib * 2**20)
    if budget < 1 or budget > 64 * 2**20:
        raise ValueError("Block budget must be >0 and <=64 MiB")
    dest.mkdir(parents=True, exist_ok=False)
    try:
        manifest = {"version": 1, "tensors": {}}
        with Store(source) as s, (dest / "weights.kibo").open("wb") as f:
            if shutil.disk_usage(dest).free < sum(t.nbytes for t in s.info.values()) + 2**26:
                raise OSError("Insufficient free space for worst case packed file")
            for key, t in s.info.items():
                stride = math.prod(t.shape[1:]) * DTYPES[t.dtype][1]
                if stride > budget:
                    raise ValueError(f"Block cannot hold a row: {key}")
                per = budget // stride
                blocks = []
                for a in range(0, t.shape[0], per):
                    b = min(t.shape[0], a + per)
                    raw = s.rows(key, a, b).view(torch.uint8).numpy().tobytes()
                    codec, data = encode(raw, DTYPES[t.dtype][1], method, t.dtype)
                    blocks.append(
                        dict(
                            start=a,
                            end=b,
                            offset=f.tell(),
                            size=len(data),
                            codec=codec,
                            sha256=hashlib.sha256(raw).hexdigest(),
                        )
                    )
                    f.write(data)
                manifest["tensors"][key] = dict(shape=t.shape, dtype=t.dtype, blocks=blocks)
        for p in source.iterdir():
            if (
                p.is_file()
                and p.suffix in (".json", ".model", ".txt", ".tiktoken", ".jinja")
                and p.name not in ("model.safetensors.index.json", "kibo.index.json")
            ):
                shutil.copy2(p, dest / p.name)
        (dest / "kibo.index.json").write_text(json.dumps(manifest), encoding="utf-8")
        return {
            "original_bytes": sum(
                math.prod(t["shape"]) * DTYPES[t["dtype"]][1] for t in manifest["tensors"].values()
            ),
            "packed_bytes": (dest / "weights.kibo").stat().st_size,
            "index_bytes": (dest / "kibo.index.json").stat().st_size,
        }
    except BaseException:
        shutil.rmtree(dest)
        raise


class PackedStore(Store):
    format_version = 1

    def __init__(self, root, cache_bytes=0, policy="fixed"):
        from collections import Counter, OrderedDict

        self.root = Path(root)
        self.info = {}
        self.blocks = {}
        self.files = {}
        self.cache = OrderedDict()
        self._cached = 0
        self.cache_bytes = int(cache_bytes)
        self.policy = policy
        self.freq = Counter()
        if self.cache_bytes < 0:
            raise ValueError("Negative cache")
        self.read_bytes = self.hit_bytes = self.requests = 0
        self.logical_bytes = 0
        path = self.root / "weights.kibo"
        length = path.stat().st_size
        manifest = json.loads((self.root / "kibo.index.json").read_text(encoding="utf-8"))
        if manifest["version"] != self.format_version:
            raise ValueError("Unsupported packed version")
        self.starts = {}
        self.max_block = 0
        for key, t in manifest["tensors"].items():
            shape = tuple(t["shape"])
            dtype = t["dtype"]
            size = DTYPES[dtype][1]
            stride = math.prod(shape[1:]) * size
            pos = 0
            if not shape or any(not isinstance(i, int) or i <= 0 for i in shape):
                raise ValueError("Invalid shape")
            for b in t["blocks"]:
                if (
                    b["start"] != pos
                    or not pos < b["end"] <= shape[0]
                    or not 0 <= b["offset"] < b["offset"] + b["size"] <= length
                    or (b["end"] - pos) * stride > 64 * 2**20
                    or b["size"] > (b["end"] - pos) * stride
                ):
                    raise ValueError("Invalid block")
                self.max_block = max(self.max_block, (b["end"] - pos) * stride)
                pos = b["end"]
            if pos != shape[0]:
                raise ValueError("Incomplete blocks")
            self.starts[key] = [b["start"] for b in t["blocks"]]
            self.info[key] = TensorInfo(path, 0, shape, dtype, math.prod(shape) * size)
            self.blocks[key] = t["blocks"]

    def rows(self, key, start=0, end=None):
        t = self.info[key]
        end = t.shape[0] if end is None else end
        if not 0 <= start < end <= t.shape[0]:
            raise ValueError("Invalid rows")
        stride = math.prod(t.shape[1:]) * DTYPES[t.dtype][1]
        out = torch.empty((end - start, *t.shape[1:]), dtype=DTYPES[t.dtype][0])
        self.logical_bytes += (end - start) * stride
        first = bisect_right(self.starts[key], start) - 1
        for index in range(first, len(self.blocks[key])):
            b = self.blocks[key][index]
            if b["start"] >= end:
                break
            a = max(start, b["start"])
            z = min(end, b["end"])
            if a >= z:
                continue
            ck = (key, b["start"], b["end"])
            n = (b["end"] - b["start"]) * stride
            self.requests += 1
            block = self.lookup(ck, n)
            if block is None:
                if t.path not in self.files:
                    self.files[t.path] = t.path.open("rb", buffering=0)
                f = self.files[t.path]
                f.seek(b["offset"])
                data = f.read(b["size"])
                self.read_bytes += len(data)
                raw = decode(data, b["codec"], n, DTYPES[t.dtype][1])
                if hashlib.sha256(raw).hexdigest() != b["sha256"]:
                    raise IOError("Block checksum mismatch")
                block = torch.frombuffer(bytearray(raw), dtype=DTYPES[t.dtype][0]).reshape(
                    (b["end"] - b["start"], *t.shape[1:])
                )
                self.admit(ck, block, n)
            out[a - start : z - start].copy_(block[a - b["start"] : z - b["start"]])
        return out


def open_store(root, cache_bytes=0, policy="fixed"):
    return (
        PackedStore(root, cache_bytes, policy)
        if (Path(root) / "kibo.index.json").exists()
        else Store(root, cache_bytes, policy)
    )
