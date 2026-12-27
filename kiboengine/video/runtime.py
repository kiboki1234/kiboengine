"""Retry a failed CUDA stage without changing the generated content settings."""

import gc

import torch

from ..resources import detect


def run_stage(name, engine, operation):
    info = engine.metrics
    plan = info["plan"]
    while True:
        try:
            result = operation()
            info.setdefault("devices", {})[name] = engine.device.type
            return result
        except torch.cuda.OutOfMemoryError as exc:
            if engine.device.type != "cuda":
                raise
            if name == "transformer" and plan["automatic_cache"] and engine.cache:
                engine.cache = 0
                action = "drop_cache"
            elif name == "vae" or plan["automatic_device"]:
                engine.device = torch.device("cpu")
                engine.cache = 0
                action = "cpu"
            else:
                raise
            event = dict(stage=name, action=action, error=str(exc), attempt=info.pop(name, None))
            if name == "transformer":
                event["iterations"] = info.pop("iterations", [])
            info.setdefault("retries", []).append(event)
            print(f"CUDA sin memoria en {name}. Reintento: {action}", flush=True)
        # Release references from the exception traceback before retrying.
        gc.collect()
        torch.cuda.empty_cache()
        if action == "cpu":
            need = plan["estimated_mib"]
            required = need["decode_cpu"] if name == "vae" else 2048 + need["diffusion"]
            if min(engine.ram // 2**20, detect(device="cpu").ram) < required:
                raise MemoryError(
                    f"Sin RAM para reintentar {name} en CPU. Conserva la carpeta para reanudar"
                )
