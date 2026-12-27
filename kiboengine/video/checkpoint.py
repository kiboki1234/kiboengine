"""Keep the last completed UniPC iteration even after a process interruption."""

import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def checkpoint(root, latents, scheduler):
    tensors = {"latents": latents, "last_sample": scheduler.last_sample}
    for name in ("model_outputs", "timestep_list"):
        for i, value in enumerate(getattr(scheduler, name)):
            if value is not None:
                tensors[f"{name}.{i}"] = value
    state = {
        name: str(getattr(scheduler, name)) for name in ("step_index", "lower_order_nums", "this_order")
    }
    temp = root / "progress.safetensors.part"
    save_file({k: v.cpu().contiguous().clone() for k, v in tensors.items()}, str(temp), metadata=state)
    temp.replace(root / "progress.safetensors")


def restore(root, scheduler, shape, metrics):
    previous = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    if previous["source_index_sha256"] != metrics["source_index_sha256"]:
        raise ValueError("Wan model index changed")
    if previous["options"].get("flow_shift", 5.0) != scheduler.config.flow_shift:
        raise ValueError("Resume option differs: flow_shift")
    for key in (
        "model",
        "prompt",
        "negative",
        "steps",
        "width",
        "height",
        "frames",
        "guidance",
        "seed",
    ):
        if str(previous["options"][key]) != str(metrics["options"][key]):
            raise ValueError(f"Resume option differs: {key}")
    device = scheduler.timesteps.device
    with safe_open(str(root / "progress.safetensors"), framework="pt") as state:
        meta = state.metadata()
        step = int(meta["step_index"])
        total = len(scheduler.timesteps)
        if not 1 <= step <= total:
            raise ValueError("Checkpoint step outside schedule")

        def latent(name):
            if tuple(state.get_slice(name).get_shape()) != tuple(shape):
                raise ValueError(f"Unexpected shape in {name}")
            value = state.get_tensor(name)
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint tensor {name}")
            return value.to(device)

        # UniPC 0.37.1 uses a rolling history of predictions and the previous sample.
        order = scheduler.config.solver_order
        history = min(step, order)
        if int(meta["lower_order_nums"]) != history or not 1 <= int(meta["this_order"]) <= history:
            raise ValueError("Invalid UniPC order")
        scheduler._step_index = step
        scheduler.lower_order_nums = history
        scheduler.this_order = int(meta["this_order"])
        scheduler.last_sample = latent("last_sample")
        for i in range(order - history, order):
            t = scheduler.timesteps[step - order + i]
            if state.get_tensor(f"timestep_list.{i}").item() != t.item():
                raise ValueError("Checkpoint schedule changed")
            scheduler.timestep_list[i] = t
            scheduler.model_outputs[i] = latent(f"model_outputs.{i}")
        metrics["resumed_after_step"] = step
        return latent("latents")
