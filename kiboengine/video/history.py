"""Move CPU Wan VAE temporal history to spare CUDA memory without changing dtype."""

import torch


class History:
    """Indexable state shared by successive decoder chunks (Diffusers 0.37.1)."""

    def __init__(self, limit_mib):
        self.limit = limit_mib * 2**20
        self.used = self.peak = self.misses = 0
        self.values = None

    def bind(self, module, inputs, kwargs):
        if self.values is None or kwargs.get("first_chunk"):
            self.values = kwargs["feat_cache"]
            self.used = 0
        kwargs["feat_cache"] = self
        return inputs, kwargs

    def __getitem__(self, index):
        value = self.values[index]
        return value.cpu() if isinstance(value, torch.Tensor) else value

    def __setitem__(self, index, value):
        previous = self.values[index]
        if isinstance(previous, torch.Tensor) and previous.is_cuda:
            self.used -= previous.nbytes
        self.values[index] = None
        del previous
        if isinstance(value, torch.Tensor) and self.used + value.nbytes <= self.limit:
            try:
                value = value.contiguous().to("cuda")
                self.used += value.nbytes
                self.peak = max(self.peak, self.used)
            except torch.cuda.OutOfMemoryError:
                self.misses += 1
        self.values[index] = value
