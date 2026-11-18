"""The one place that decides where tensors live: always the CPU.

The GPU is reserved for Veritas training, so tinygpt refuses any other device instead of
quietly picking one. Every other module gets its device from here.
"""

from __future__ import annotations

import torch

CPU = torch.device("cpu")


def cpu_device(requested: str | None = None) -> torch.device:
    if requested not in (None, "", "cpu"):
        raise ValueError(
            f"tinygpt runs on the CPU only (asked for {requested!r}); the GPU is reserved for "
            "Veritas training."
        )
    return CPU


def set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))
