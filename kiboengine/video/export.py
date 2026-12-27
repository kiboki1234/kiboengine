"""Export native frames, encode the clip and verify its decoded geometry."""

import hashlib

import imageio.v2 as imageio
import numpy as np


def lossless_master(frames, root, fps=24):
    """Check every decoded RGB sample, independently of the browser-friendly copies."""
    target = root / "wan-rgb.mkv"
    imageio.mimwrite(
        target,
        frames,
        fps=fps,
        codec="ffv1",
        pixelformat="bgr0",
        quality=None,
        macro_block_size=1,
        output_params=["-level", "3", "-threads", "2"],
    )
    rgb = hashlib.sha256()
    count = 0
    with imageio.get_reader(target) as reader:
        if abs(reader.get_meta_data()["fps"] - fps) > 0.001:
            raise ValueError("Invalid master FPS")
        for i, f in enumerate(reader):
            if i >= len(frames) or not np.array_equal(frames[i], f):
                raise ValueError(f"RGB mismatch in lossless frame {i}")
            count += 1
            rgb.update(f)
    if count != len(frames):
        raise ValueError("Incomplete lossless master")
    with target.open("rb") as source:
        sha = hashlib.sha256()
        for block in iter(lambda: source.read(2**20), b""):
            sha.update(block)
    return dict(frames=count, codec="ffv1", rgb_sha256=rgb.hexdigest(), sha256=sha.hexdigest())


def export(frames, root, lossless=False, fps=24):
    frames = np.ascontiguousarray(frames)
    n, h, w, _ = frames.shape
    target = root / "wan.mp4"
    imageio.mimwrite(
        target,
        frames,
        fps=fps,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    with imageio.get_reader(target) as reader:
        meta = reader.get_meta_data()
        decoded = sum(1 for _ in reader)
    if decoded != n or tuple(meta["size"]) != (w, h) or abs(meta["fps"] - fps) > 0.001:
        raise ValueError("Export verification failed")
    imageio.mimwrite(
        root / "wan-6fps.mp4",
        frames,
        fps=6,
        codec="libx264",
        quality=9,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    for j in sorted({0, n // 2, n - 1}):
        imageio.imwrite(root / f"frame-{j:03d}.png", frames[j])
    result = dict(
        frames=n,
        width=w,
        height=h,
        fps=fps,
        seconds=n / fps,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        unique_frames=len({hashlib.sha256(f).digest() for f in frames}),
        rgb_std=float(frames.std()),
        mean_absolute_frame_delta=sum(
            float(np.abs(x.astype(np.int16) - y).mean()) for x, y in zip(frames, frames[1:])
        )
        / (n - 1)
        if n > 1
        else None,
    )
    if lossless:
        result["master"] = lossless_master(frames, root, fps)
    return result
