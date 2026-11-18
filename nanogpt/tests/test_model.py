"""The GPT: shapes, causality, sizes, sampling."""

import math

import pytest
import torch

from tinygpt.model import GPT, PRESETS, GPTConfig, config_for


def tiny(**kw):
    return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, **kw))


def test_forward_shapes_and_initial_loss_near_uniform():
    torch.manual_seed(0)
    m = tiny()
    x = torch.randint(0, 50, (3, 16))
    logits, loss = m(x, x)
    assert logits.shape == (3, 16, 50)
    assert abs(loss.item() - math.log(50)) < 0.5
    logits, loss = m(x)
    assert loss is None and logits.shape == (3, 1, 50)  # inference: last position only


def test_attention_is_causal():
    torch.manual_seed(0)
    m = tiny().eval()
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 50  # change only the future
    a, _ = m(x, x)
    b, _ = m(y, y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-6)
    assert not torch.allclose(a[0, 10:], b[0, 10:])


def test_sequence_longer_than_block_is_rejected():
    with pytest.raises(ValueError, match="block_size"):
        tiny()(torch.zeros(1, 17, dtype=torch.long))


def test_output_head_is_tied_to_the_embedding():
    m = tiny()
    assert m.lm_head.weight is m.wte.weight


@pytest.mark.parametrize("preset", ["small", "base"])
def test_real_presets_are_10_to_30_million_parameters(preset):
    m = GPT(config_for(preset, vocab_size=4096))
    n = m.num_params()
    assert 10e6 <= n <= 30e6, f"{preset}: {n / 1e6:.1f}M"


def test_smoke_preset_is_tiny_and_presets_are_known():
    assert GPT(config_for("smoke", vocab_size=300)).num_params() < 1e6
    assert set(PRESETS) == {"smoke", "small", "base"}
    with pytest.raises(ValueError, match="preset"):
        config_for("huge", vocab_size=10)


def test_generate_extends_the_prompt_and_is_seeded():
    m = tiny().eval()
    prompt = torch.tensor([[1, 2, 3]])
    a = m.generate(prompt, 20, top_k=10, generator=torch.Generator().manual_seed(1))
    b = m.generate(prompt, 20, top_k=10, generator=torch.Generator().manual_seed(1))
    assert a.shape == (1, 23) and torch.equal(a, b) and torch.equal(a[:, :3], prompt)
    assert int(a.max()) < 50
