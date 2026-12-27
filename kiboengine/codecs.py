"""Independent lossless blocks. BF16 sign and fraction share one literal byte."""

import zlib

import numpy as np
import zstandard as zstd


def encode(raw, itemsize, method="auto", dtype=None):
    if method not in ("raw", "auto", "zlib", "zstd", "exponent"):
        raise ValueError("Unsupported compression")
    best = ("raw", raw)
    if method == "raw":
        return best
    shuffled = b"".join(raw[i::itemsize] for i in range(itemsize))

    def consider(name, data):
        nonlocal best
        if len(data) < len(best[1]):
            best = name, data

    if method == "zlib":
        consider("zlib-shuffle", zlib.compress(shuffled, 3))
    if method in ("auto", "zstd"):
        consider("zstd-shuffle", zstd.ZstdCompressor(level=1).compress(shuffled))
    if method in ("auto", "exponent") and dtype == "BF16":
        words = np.frombuffer(raw, dtype="<u2")
        mantissa_sign = ((words & 127) | ((words >> 8) & 128)).astype("u1")
        exponent = (words >> 7).astype("u1")
        consider(
            "bf16-exponent", mantissa_sign.tobytes() + zstd.ZstdCompressor(level=1).compress(exponent)
        )
    return best


def _expand(data, n):
    try:
        if (
            zstd.frame_content_size(data) != n
            or zstd.get_frame_parameters(data).window_size > 64 * 2**20
        ):
            raise ValueError("Invalid Zstandard frame")
        return zstd.ZstdDecompressor().decompress(data, max_output_size=n, allow_extra_data=False)
    except zstd.ZstdError as exc:
        raise ValueError("Corrupt Zstandard block") from exc


def decode(data, codec, n, itemsize):
    if n <= 0 or n > 64 * 2**20 or n % itemsize:
        raise ValueError("Invalid unpacked size")
    if codec == "raw":
        if len(data) != n:
            raise ValueError("Invalid raw size")
        return data
    if codec == "bf16-exponent":
        if itemsize != 2:
            raise ValueError("Expected two-byte words")
        half = n // 2
        ex = np.frombuffer(_expand(data[half:], half), dtype="u1").astype("<u2")
        sm = np.frombuffer(data[:half], dtype="u1").astype("<u2")
        return ((ex << 7) | (sm & 127) | ((sm & 128) << 8)).tobytes()
    if codec == "zlib-shuffle":
        d = zlib.decompressobj()
        shuffled = d.decompress(data, n + 1)
        if len(shuffled) != n or not d.eof or d.unused_data or d.unconsumed_tail:
            raise ValueError("Invalid compressed size")
    elif codec == "zstd-shuffle":
        shuffled = _expand(data, n)
    else:
        raise ValueError("Unknown codec")
    raw = bytearray(n)
    plane = n // itemsize
    for i in range(itemsize):
        raw[i::itemsize] = shuffled[i * plane : (i + 1) * plane]
    return raw
