"""Independent FP32 history blocks. The small record directory lives with its VAE slot."""

import torch

from .._predict import transform
from .pack_wan import BLOCK


class PackedHistory:
    def __init__(self):
        self.work = memoryview(bytearray(BLOCK))
        self.encoded = 0
        self.literal = 0
        self.read_bytes = 0
        self.raw_bytes = 0

    def write(self, path, tensor):
        if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
            raise ValueError("Expected CPU FP32 VAE history")
        raw = memoryview(tensor.contiguous().numpy()).cast("B")
        records = []
        with path.open("wb") as fp:
            for pos in range(0, len(raw), BLOCK):
                source = raw[pos : pos + BLOCK]
                size, crc = transform(source, self.work, 4, True)
                records.append((size, crc))
                fp.write(self.work[:size])
                self.encoded += 1
                self.literal += int(size == len(source))
            self.raw_bytes += len(raw)
            return records, fp.tell()

    def read(self, path, shape, records):
        tensor = torch.empty(shape, dtype=torch.float32)
        out = memoryview(tensor.numpy()).cast("B")
        pos = 0
        with path.open("rb") as fp:
            for size, crc in records:
                target = out[pos : pos + BLOCK]
                data = self.work[:size]
                if len(data) != size or fp.readinto(data) != size:
                    raise IOError("Truncated VAE history")
                if transform(data, target, 4, False) != (len(target), crc):
                    raise IOError("Invalid VAE history checksum")
                self.read_bytes += size
                pos += len(target)
            if pos != len(out) or fp.read(1):
                raise IOError("Incorrect VAE history length")
        return tensor

    def metrics(self):
        return dict(
            history_raw_bytes=self.raw_bytes,
            history_read_bytes=self.read_bytes,
            history_blocks=self.encoded,
            history_literal_blocks=self.literal,
        )
