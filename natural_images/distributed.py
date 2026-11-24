"""Process-group setup for torchrun launches, with a single-process fallback."""

import os

import torch
import torch.distributed as dist


def setup(device):
    """Return the local device, rank and world size, joining NCCL when torchrun set WORLD_SIZE."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return torch.device(device), 0, 1
    if torch.device(device).type != "cuda":
        raise ValueError("Multi-process runs require CUDA.")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    return torch.device("cuda", local), dist.get_rank(), world


def all_sum(tensor):
    """Sum a tensor over all processes in place and return it."""
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def barrier():
    if dist.is_initialized():
        dist.barrier()


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()
