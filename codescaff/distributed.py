"""Single-node torchrun support shared by the teacher and student trainers."""

import os
from contextlib import contextmanager
from typing import Callable, TypeVar

import torch
import torch.distributed as dist

T = TypeVar("T")


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = torch.device(device)
    if selected.type == "cuda" and "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        if selected.index is not None and selected.index != local_rank:
            raise ValueError("Use --device cuda with torchrun so each worker owns its local GPU.")
        selected = torch.device("cuda", local_rank)
    return selected


@contextmanager
def training_group(device: str = "auto"):
    """Bind the local device before allocating models or creating a Warp context."""
    selected = resolve_device(device)
    if selected.type == "cuda":
        if selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(selected)
    owned = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if owned:
        dist.init_process_group("nccl" if selected.type == "cuda" else "gloo")
    try:
        yield selected
    finally:
        if owned:
            dist.destroy_process_group()


def on_primary(fn: Callable[..., T], *args, **kwargs) -> T:
    """Share small demo datasets and evaluation decisions from the rendering worker."""
    if world_size() == 1:
        return fn(*args, **kwargs)
    result = [fn(*args, **kwargs) if rank() == 0 else None]
    dist.broadcast_object_list(result, src=0)
    return result[0]
