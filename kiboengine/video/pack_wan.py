"""Build a separate lossless weight set for the Wan video loader."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from time import perf_counter

import psutil
import torch

from .._predict import transform
from ..store import DTYPES, Store

BLOCK = 4 * 1024**2
STAGES = ("text_encoder", "transformer", "vae")


def order(name):
    # Write modules in numeric order so that the next layer tends to be nearby.
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name))


def pack_stage(source, dest):
    start = perf_counter()
    dest.mkdir()
    manifest = {"version": 2, "tensors": {}}
    digest = hashlib.sha256()
    packed = hashlib.sha256()
    raw_bytes = blocks = literal = 0
    process = psutil.Process()
    rss = 0
    with Store(source) as reader, (dest / "weights.kibo").open("xb") as fp:
        for name in sorted(reader.info, key=order):
            t = reader.info[name]
            word = DTYPES[t.dtype][1]
            if t.dtype not in ("BF16", "F32"):
                raise ValueError(f"Unsupported weight dtype {t.dtype}")
            stride = t.nbytes // t.shape[0]
            budget = 128 * 1024 if name == "shared.weight" else BLOCK
            if stride > budget:
                raise ValueError(f"Row exceeds block size: {name}")
            step = budget // stride
            records = []
            for i in range(0, t.shape[0], step):
                j = min(i + step, t.shape[0])
                raw = memoryview(reader.rows(name, i, j).view(torch.uint8).numpy()).cast("B")
                out = bytearray(len(raw))
                size, crc = transform(raw, out, word, True)
                data = memoryview(out)[:size]
                check = bytearray(len(raw))
                if transform(data, check, word, False) != (len(raw), crc) or check != raw:
                    raise ValueError(f"Prediction changed {name} rows {i}..{j}")
                digest.update(raw)
                packed.update(data)
                records.append(dict(start=i, end=j, offset=fp.tell(), size=size, crc=crc))
                fp.write(data)
                blocks += 1
                literal += size == len(raw)
                raw_bytes += len(raw)
                if blocks % 128 == 1:
                    rss = max(rss, process.memory_info().rss)
                if raw_bytes // (2**30) > (raw_bytes - len(raw)) // (2**30):
                    print(
                        dest.name,
                        round(raw_bytes / 1e9, 2),
                        "GB",
                        round(fp.tell() / raw_bytes, 5),
                        round(perf_counter() - start, 2),
                        "s",
                        flush=True,
                    )
            manifest["tensors"][name] = dict(dtype=t.dtype, shape=t.shape, blocks=records)
        manifest["sources"] = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in reader.files}
        total = fp.tell()
    manifest["raw_sha256"] = digest.hexdigest()
    manifest["packed_sha256"] = packed.hexdigest()
    index = dest / "kibo.index.json"
    index.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf8")
    return dict(
        tensors=len(manifest["tensors"]),
        blocks=blocks,
        raw_blocks=literal,
        original_bytes=raw_bytes,
        packed_bytes=total,
        index_bytes=index.stat().st_size,
        raw_sha256=digest.hexdigest(),
        packed_sha256=packed.hexdigest(),
        index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        all_blocks_equal=True,
        elapsed_s=perf_counter() - start,
        sampled_rss=rss,
    )


def pack_model(model, root):
    t = perf_counter()
    if root.resolve().is_relative_to(model.resolve()):
        raise ValueError("Keep the predictive pack outside the model directory")
    sources = {name: model / name for name in STAGES}
    sources["vae"] /= "diffusion_pytorch_model.safetensors"
    total = 0
    for path in sources.values():
        with Store(path) as s:
            total += sum(x.nbytes for x in s.info.values())
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root.parent).free < total + 2**30:
        raise OSError("Insufficient free space for the separate weight set")
    root.mkdir(exist_ok=False)
    report = dict(format="wan-predict-v2", stages={}, configs={})
    for name, path in sources.items():
        report["configs"][name] = hashlib.sha256(
            (model / name / "config.json").read_bytes()
        ).hexdigest()
        report["stages"][name] = pack_stage(path, root / name)
        print(report["stages"][name], flush=True)
    report.update(
        elapsed_s=perf_counter() - t,
        raw_bytes=total,
        packed_with_indexes=sum(
            r["packed_bytes"] + r["index_bytes"] for r in report["stages"].values()
        ),
    )
    (root / "predict.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Wan2.2-TI2V-5B-Diffusers"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pack_model(args.model, args.output)
