"""The one place that decides where tensors live: the CPU unless you opt in to the Mac's GPU.

`--device cpu` (the default) or `--device mps` (Apple's Metal GPU, opt-in, for long runs now
that Veritas no longer needs the GPU). Nothing ever picks the GPU by itself: no "auto", and
an unavailable GPU is an error, not a quiet fall back to the CPU. Every other module gets its
device from here, so this is the only file that names a GPU backend.
"""

from __future__ import annotations

import torch

CPU = torch.device("cpu")
CHOICES = ("cpu", "mps")


def cpu_device(requested: str | None = None) -> torch.device:
    """The CPU, for loading and sampling. Asking for anything else here is an error."""
    if requested not in (None, "", "cpu"):
        raise ValueError(f"this step runs on the CPU only (asked for {requested!r})")
    return CPU


def pick_device(requested: str | None = None) -> torch.device:
    """Training device: the CPU by default; the Mac GPU only when asked for by name."""
    name = (requested or "cpu").strip().lower()
    if name == "cpu":
        return CPU
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("--device mps was asked for, but this Mac's GPU (MPS) isn't "
                             "available to PyTorch. Use --device cpu.")  # fmt: skip
        return torch.device("mps")
    raise ValueError(f"unknown device {requested!r}; choose one of {', '.join(CHOICES)}")


def set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))
