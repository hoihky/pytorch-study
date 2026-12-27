"""Device selection helpers."""

from __future__ import annotations


def get_device(prefer_cuda: bool = True):
    """Return a torch.device, falling back to CPU when CUDA is unavailable."""
    import torch

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
