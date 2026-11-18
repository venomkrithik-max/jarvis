"""The GPU belongs to Veritas training: tinygpt must run on the CPU only."""

import re
from pathlib import Path

import pytest
import torch

from tinygpt.device import cpu_device

SRC = Path(__file__).resolve().parents[1] / "tinygpt"
GPU_WORDS = re.compile(r"\b(?:mps|cuda|metal)\b|\.to\(\s*[\"']|\.cuda\(")


def test_cpu_device_is_the_only_option():
    assert cpu_device() == torch.device("cpu") == cpu_device("cpu")
    for other in ["mps", "cuda", "cuda:0", "auto", "metal"]:
        with pytest.raises(ValueError, match="CPU only"):
            cpu_device(other)


def test_no_module_mentions_a_gpu_backend_outside_the_guard():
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
