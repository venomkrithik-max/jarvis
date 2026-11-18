"""sample.py: load a checkpoint and generate text."""

import pytest

from tinygpt.prepare import prepare
from tinygpt.sample import load, sample
from tinygpt.smoke import write_corpus
from tinygpt.train import TrainConfig, train


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("s")
    write_corpus(root / "corpus", n_lines=300)
    prepare(root / "corpus", root / "data", vocab_size=300)
    train(TrainConfig(data_dir=root / "data", out_dir=root / "out", preset="smoke",
                      batch_size=8, max_iters=30, eval_interval=30, eval_iters=2,
                      threads=1, log_interval=0))  # fmt: skip
    return root / "out" / "ckpt.pt"


def test_sample_is_text_that_starts_with_the_prompt_and_is_seeded(ckpt):
    a = sample(ckpt, "The ", max_new_tokens=40, seed=3)
    b = sample(ckpt, "The ", max_new_tokens=40, seed=3)
    assert a == b and a.startswith("The ") and len(a) > len("The ")


def test_empty_prompt_starts_from_end_of_text(ckpt):
    assert isinstance(sample(ckpt, "", max_new_tokens=10, seed=1), str)


def test_load_returns_an_eval_model_on_cpu(ckpt):
    model, tok = load(ckpt)
    assert not model.training and next(model.parameters()).device.type == "cpu"
    assert tok.vocab_size == model.config.vocab_size


def test_long_prompt_is_cropped_to_the_block(ckpt):
    assert isinstance(sample(ckpt, "word " * 500, max_new_tokens=5, seed=1), str)
