"""Materialize checkpoint tensors when an operation needs them. Never load a full state_dict."""

import os
from contextlib import contextmanager
from time import perf_counter

import psutil
import torch
from torch import nn

from ..store import Store


class Weights:
    governor = None  # pausas entre lecturas, ver courtesy.py

    def __init__(self, store: Store, device, ram_bytes: int, resident_bytes=0, aliases=None):
        self.store = store
        self.aliases = aliases or {}
        self.device = torch.device(device)
        self.ram_bytes = ram_bytes
        self.resident_bytes = resident_bytes
        self.resident = {}
        self.process = psutil.Process(os.getpid())
        self.bytes_resident = self.hits = self.transferred = 0
        self.read_seconds = 0.0
        self.shared = None
        self.shared_peak = 0
        self.shared_hits = 0

    @contextmanager
    def share_projections(self, limit):
        """Retain a single attention module only while its guidance branches run."""
        if self.shared is not None:
            raise RuntimeError("Overlapping weight scopes")
        self.shared = {}
        self.shared_size = 0
        self.shared_limit = limit
        try:
            yield
        finally:
            self.shared = None

    def guard(self, extra=0):
        if self.process.memory_info().rss + extra > self.ram_bytes:
            raise MemoryError("RAM budget exceeded before reading the next weight")

    def embeddings(self, ids):
        # UMT5 input embeddings alone occupy ~2.1 GB. Read only the rows the tokenizer requested.
        vocab, dim = self.store.info["shared.weight"].shape
        values, order = torch.unique(ids.cpu().reshape(-1), sorted=True, return_inverse=True)
        if not values.numel() or values[0] < 0 or values[-1] >= vocab:
            raise ValueError("Token outside UMT5 vocabulary")
        self.guard(4 * ids.numel() * dim)
        rows = torch.cat([self.store.rows("shared.weight", i, i + 1) for i in values.tolist()])
        selected = rows[order].reshape(*ids.shape, dim)
        if self.device.type == "cuda":
            self.transferred += selected.numel() * selected.element_size()
        return selected.to(self.device).float()

    def load(self, name):
        info = self.store.info[name]
        if self.governor:
            self.governor.step()
        if name in self.resident:
            self.hits += info.nbytes
            return self.resident[name]
        if self.shared is not None and name in self.shared:
            self.shared_hits += info.nbytes
            return self.shared[name]
        streaming = self.device.type == "cuda" and hasattr(self.store, "to_cuda")
        self.guard(info.nbytes if not streaming else self.store.staging_bytes)
        t = perf_counter()
        tensor = self.store.to_cuda(name, self.device) if streaming else self.store.rows(name)
        self.read_seconds += perf_counter() - t
        if self.device.type == "cuda":
            self.transferred += info.nbytes
        param = nn.Parameter(tensor.to(self.device).float(), requires_grad=False)
        cost = param.numel() * 4
        if self.bytes_resident + cost <= self.resident_bytes:
            self.resident[name] = param
            self.bytes_resident += cost
        elif self.shared is not None and self.shared_size + cost <= self.shared_limit:
            self.shared[name] = param
            self.shared_size += cost
            self.shared_peak = max(self.shared_peak, self.shared_size)
        return param

    def metrics(self):
        return dict(
            **(self.store.stats() if hasattr(self.store, "stats") else {}),
            weight_bytes=sum(w.nbytes for w in self.store.info.values()),
            dtypes=sorted({w.dtype for w in self.store.info.values()}),
            tensors=len(self.store.info),
            file_read_bytes=self.store.read_bytes,
            weight_h2d_bytes=self.transferred,
            cache_hit_bytes=self.hits,
            shared_projection_hit_bytes=self.shared_hits,
            shared_projection_peak_bytes=self.shared_peak,
            resident_bytes=self.bytes_resident,
            weight_read_s=self.read_seconds,
        )

    def validate(self, model, skip):
        params = dict(model.named_parameters(remove_duplicate=False))
        missing = set(params) - self.store.info.keys() - skip - self.aliases.keys()
        extra = self.store.info.keys() - params.keys() - skip
        if missing or extra:
            raise ValueError(
                f"Checkpoint keys differ: missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}"
            )
        for name, p in params.items():
            if (
                name not in skip
                and tuple(p.shape) != self.store.info[self.aliases.get(name, name)].shape
            ):
                raise ValueError(f"Bad shape for {name}")

    @contextmanager
    def bind(self, model, skip=frozenset()):
        self.validate(model, skip)
        if hasattr(self.store, "expect"):
            order = [n for n, _ in model.named_parameters(remove_duplicate=False) if n not in skip]
            self.store.expect(self.aliases.get(n, n) for n in order)
        handles = []
        try:
            for prefix, module in model.named_modules():
                for name, buf in module.named_buffers(recurse=False):
                    if buf.is_meta:
                        raise ValueError(f"Missing generated buffer {prefix}.{name}")
                    module.register_buffer(
                        name,
                        buf.to(self.device),
                        persistent=name not in module._non_persistent_buffers_set,
                    )
                params = {}
                for local, param in module.named_parameters(recurse=False):
                    key = f"{prefix}.{local}" if prefix else local
                    if key not in skip:
                        if not param.is_meta:
                            raise ValueError("Expected an empty model on meta device")
                        params[local] = (self.aliases.get(key, key), param)
                if not params:
                    continue

                def materialize(mod, inputs, params=params):
                    for local, (key, _) in params.items():
                        setattr(mod, local, self.load(key))

                def release(mod, inputs, output, params=params):
                    for local, (_, empty) in params.items():
                        setattr(mod, local, empty)

                handles.append(module.register_forward_pre_hook(materialize))
                handles.append(module.register_forward_hook(release, always_call=True))
            yield model
        finally:
            for h in handles:
                h.remove()
            self.resident.clear()
