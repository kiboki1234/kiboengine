"""Audit a finished local Wan run and optionally compare a resumed run."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import imageio.v2 as imageio
import numpy as np


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()


def inspect_run(root):
    data = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    if data["status"] != "complete":
        raise ValueError(f"Incomplete run {root}")
    options = data["options"]
    start = data.get("resumed_after_step", 0)
    iterations = data["iterations"]
    if [row["step"] for row in iterations] != list(range(start + 1, options["steps"] + 1)):
        raise ValueError("Missing iteration")
    raw = inspect_clip(root, options, data["video"])
    if options.get("extra_prompt"):
        second = inspect_clip(root / "second", options, data["second_video"])
        raw.update({"second/" + k: v for k, v in second.items()})
    stages = [data.get("text_encoder", {}), data.get("transformer", {})]
    stages.extend(data.get("decoders", [data.get("vae", {})]))
    stages.extend(row.get("attempt") or {} for row in data.get("retries", []))
    for name in ("context.safetensors", "latents.safetensors"):
        if (root / name).is_file():
            raw[name] = {"sha256": digest(root / name)}
    return dict(
        path=root.as_posix(),
        resumed_after_step=start,
        iterations=len(iterations),
        mean_step_s=mean(it["elapsed_s"] for it in iterations) if iterations else None,
        model_file_reads_bytes=sum(stage.get("file_read_bytes", 0) for stage in stages),
        files=raw,
    )


def inspect_clip(root, options, video):
    raw = {}
    for fps, name in ((24, "wan.mp4"), (6, "wan-6fps.mp4")):
        with imageio.get_reader(root / name) as reader:
            if abs(reader.get_meta_data()["fps"] - fps) > 0.001:
                raise ValueError(f"Unexpected FPS in {name}")
            frames = []
            for f in reader:
                if f.shape != (options["height"], options["width"], 3):
                    raise ValueError(f"Unexpected frame size in {name}")
                frames.append(hashlib.sha256(f).hexdigest())
        if len(frames) != options["frames"]:
            raise ValueError("Frame count mismatch")
        raw[name] = {
            "sha256": digest(root / name),
            "frames": len(frames),
            "distinct_decoded": len(set(frames)),
            "fps": fps,
        }
    if raw["wan.mp4"]["sha256"] != video["sha256"]:
        raise ValueError("MP4 hash mismatch")
    if options.get("lossless") and "master" not in video:
        raise ValueError("Missing lossless master")
    if "master" in video:
        master = root / "wan-rgb.mkv"
        rgb = hashlib.sha256()
        count = 0
        distinct = set()
        absolute_error = 0
        with imageio.get_reader(master) as reader, imageio.get_reader(root / "wan.mp4") as preview:
            if abs(reader.get_meta_data()["fps"] - 24) > 0.001:
                raise ValueError("Invalid master FPS")
            for frame, copy in zip(reader, preview, strict=True):
                if frame.shape != copy.shape or frame.dtype != np.uint8:
                    raise ValueError("Invalid RGB master geometry")
                if count in (0, options["frames"] // 2, options["frames"] - 1):
                    if not np.array_equal(frame, imageio.imread(root / f"frame-{count:03d}.png")):
                        raise ValueError("PNG differs from RGB master")
                distinct.add(hashlib.sha256(frame).digest())
                absolute_error += int(
                    np.abs(np.asarray(frame, dtype=np.int16) - np.asarray(copy)).sum()
                )
                rgb.update(frame)
                count += 1
        if (
            count != options["frames"]
            or len(distinct) != video["unique_frames"]
            or rgb.hexdigest() != video["master"]["rgb_sha256"]
            or digest(master) != video["master"]["sha256"]
        ):
            raise ValueError("Invalid RGB master")
        raw[master.name] = dict(video["master"], distinct_decoded=len(distinct))
        raw["wan.mp4"]["mean_absolute_rgb_error"] = absolute_error / (
            count * options["height"] * options["width"] * 3
        )
    for n in sorted({0, options["frames"] // 2, options["frames"] - 1}):
        name = f"frame-{n:03d}.png"
        frame = imageio.imread(root / name)
        if frame.dtype != np.uint8 or frame.shape != (options["height"], options["width"], 3):
            raise ValueError(f"Invalid preview {name}")
        raw[name] = {"sha256": digest(root / name)}
    return raw


def compare_rgb(first, second):
    """Measure decoded RGB differences separately from the strict identity check."""
    samples = changed = peak = absolute_error = 0
    with imageio.get_reader(first) as left, imageio.get_reader(second) as right:
        for a, b in zip(left, right, strict=True):
            if a.shape != b.shape:
                raise ValueError("Incompatible RGB frame sizes")
            delta = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b))
            samples += delta.size
            changed += int(np.count_nonzero(delta))
            peak = max(peak, int(delta.max()))
            absolute_error += int(delta.sum())
    return dict(
        samples=samples,
        changed=changed,
        max_absolute_error=peak,
        mean_absolute_error=absolute_error / samples,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare", type=Path)
    a = parser.parse_args()
    first = inspect_run(a.run)
    report = {"full": first}
    if a.compare:
        second = inspect_run(a.compare)
        report["other"] = second
        # Matroska identifiers can differ between identical RGB sequences.
        report["same_sha256"] = {
            name: item["sha256"] == second["files"][name]["sha256"]
            for name, item in first["files"].items()
            if name in second["files"] and "rgb_sha256" not in item
        }
        for name, item in first["files"].items():
            if "rgb_sha256" in item and name in second["files"]:
                report.setdefault("rgb_difference", {})[name] = compare_rgb(
                    a.run / name, a.compare / name
                )
                report["same_sha256"][name + " (RGB)"] = (
                    item["rgb_sha256"] == second["files"][name]["rgb_sha256"]
                )
    print(json.dumps(report, indent=2))
    if not all(report.get("same_sha256", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
