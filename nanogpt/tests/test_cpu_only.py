"""Devices: the CPU by default; the Mac GPU only when asked for by name, never picked silently."""

import re
from pathlib import Path

import pytest
import torch

from tinygpt.device import CPU, cpu_device, pick_device

SRC = Path(__file__).resolve().parents[1] / "tinygpt"
GPU_WORDS = re.compile(r"\b(?:mps|cuda|metal)\b|\.to\(\s*[\"']|\.cuda\(")


def test_cpu_device_is_the_only_option_for_loading_and_sampling():
    assert cpu_device() == torch.device("cpu") == cpu_device("cpu")
    for other in ["mps", "cuda", "cuda:0", "auto", "metal"]:
        with pytest.raises(ValueError, match="CPU only"):
            cpu_device(other)


def test_training_defaults_to_the_cpu_and_never_picks_a_gpu_itself():
    assert pick_device() == pick_device("") == pick_device("cpu") == CPU
    for other in ["auto", "cuda", "cuda:0", "gpu", "metal"]:
        with pytest.raises(ValueError, match="unknown device"):
            pick_device(other)


def test_gpu_opt_in_errors_instead_of_falling_back_when_unavailable(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="isn't available"):
        pick_device("MPS")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Mac GPU here")
def test_gpu_opt_in_returns_the_gpu():
    assert pick_device("mps").type == "mps"


def test_no_module_mentions_a_gpu_backend_outside_device_py():
    for path in SRC.glob("*.py"):
        if path.name == "device.py":
            continue
        text = path.read_text().lower()
        found = GPU_WORDS.findall(text)
        assert not found, f"{path.name} mentions {found}"


@pytest.mark.parametrize("line", ['x = x.to("mps")', "device = 'cuda'", "m.cuda()",
                                  "torch.device('mps')", "use metal"])  # fmt: skip
def test_guard_catches_gpu_code(line):
    assert GPU_WORDS.search(line.lower())


def test_guard_ignores_ordinary_words():
    assert not GPU_WORDS.search("json.dumps(x); lamps; accuracy; metallic")
