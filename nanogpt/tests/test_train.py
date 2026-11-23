"""Training loop: loss goes down, checkpoints are atomic, resume continues exactly."""

import json

import pytest
import torch

from tinygpt.prepare import prepare
from tinygpt.smoke import write_corpus
from tinygpt.train import TrainConfig, lr_at, train


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    write_corpus(root / "corpus", n_lines=600)
    prepare(root / "corpus", root / "data", vocab_size=320)
    return root / "data"


def cfg(data_dir, out, **kw):
    base = dict(data_dir=data_dir, out_dir=out, preset="smoke", batch_size=8, max_iters=40,
                lr=3e-3, min_lr=3e-4, warmup_iters=5, eval_interval=20, eval_iters=4,
                seed=7, threads=1, log_interval=0)  # fmt: skip
    return TrainConfig(**{**base, **kw})


def test_loss_goes_down_on_the_smoke_corpus(data_dir, tmp_path):
    hist = train(cfg(data_dir, tmp_path / "out", max_iters=60, eval_interval=30))
    first, last = hist["evals"][0], hist["evals"][-1]
    assert first["iter"] == 0 and last["iter"] == 60
    assert last["val_loss"] < first["val_loss"] - 0.5


def test_checkpoint_has_everything_needed_and_no_temp_file_left(data_dir, tmp_path):
    out = tmp_path / "out"
    train(cfg(data_dir, out, max_iters=10, eval_interval=5))
    ck = torch.load(out / "ckpt.pt", weights_only=False)
    assert ck["iter_num"] == 10
    for key in ("model", "optimizer", "model_args", "config", "tokenizer", "generator_state",
                "best_val_loss"):  # fmt: skip
        assert key in ck, key
    assert not list(out.glob("*.tmp"))
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [e["iter"] for e in log if "val_loss" in e] == [0, 5, 10]


def test_resume_continues_exactly_where_it_stopped(data_dir, tmp_path):
    straight = tmp_path / "straight"
    train(cfg(data_dir, straight, max_iters=12, eval_interval=6, lr_decay_iters=12))
    split = tmp_path / "split"
    train(cfg(data_dir, split, max_iters=6, eval_interval=6, lr_decay_iters=12))
    hist = train(cfg(data_dir, split, max_iters=12, eval_interval=6, lr_decay_iters=12,
                     resume=True))  # fmt: skip
    assert hist["start_iter"] == 6
    a = torch.load(straight / "ckpt.pt", weights_only=False)["model"]
    b = torch.load(split / "ckpt.pt", weights_only=False)["model"]
    for name in a:
        assert torch.equal(a[name], b[name]), name


def test_resume_without_a_checkpoint_is_a_clear_error(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="ckpt.pt"):
        train(cfg(data_dir, tmp_path / "none", resume=True))


def test_learning_rate_warms_up_then_decays():
    c = TrainConfig(data_dir=".", out_dir=".", lr=1e-3, min_lr=1e-4, warmup_iters=10,
                    max_iters=100)  # fmt: skip
    assert lr_at(0, c) < lr_at(9, c) <= 1e-3
    assert lr_at(10, c) == pytest.approx(1e-3)
    assert lr_at(55, c) < lr_at(20, c)
    assert lr_at(100, c) == pytest.approx(1e-4)


def test_everything_stays_on_the_cpu(data_dir, tmp_path):
    hist = train(cfg(data_dir, tmp_path / "out", max_iters=2, eval_interval=2))
    assert hist["device"] == "cpu"
    ck = torch.load(tmp_path / "out" / "ckpt.pt", weights_only=False)
    assert all(t.device.type == "cpu" for t in ck["model"].values())


def test_decay_length_can_differ_from_max_iters():
    c = TrainConfig(data_dir=".", out_dir=".", lr=1e-3, min_lr=1e-4, warmup_iters=0,
                    max_iters=50, lr_decay_iters=100)  # fmt: skip
    assert lr_at(50, c) > 1e-4  # still decaying: the schedule runs to 100
    assert lr_at(100, c) == pytest.approx(1e-4)


def test_command_line_train_resume_and_sample(data_dir, tmp_path, capsys):
    from tinygpt import sample as sample_cli
    from tinygpt import train as train_cli

    out = tmp_path / "cli"
    common = ["--data", str(data_dir), "--out", str(out), "--preset", "smoke", "--batch-size", "4",
              "--eval-interval", "4", "--eval-iters", "2", "--threads", "1", "--log-interval", "0",
              "--lr-decay-iters", "8"]  # fmt: skip
    assert train_cli.main([*common, "--max-iters", "4"]) == 0
    assert train_cli.main([*common, "--max-iters", "8", "--resume"]) == 0
    assert '"final_iter": 8' in capsys.readouterr().out
    assert sample_cli.main(["--ckpt", str(out / "ckpt.pt"), "--prompt", "The ", "--tokens", "5",
                            "--seed", "1"]) == 0  # fmt: skip
    assert capsys.readouterr().out.startswith("The ")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Mac GPU here")
def test_gpu_opt_in_trains_saves_cpu_tensors_and_resumes(data_dir, tmp_path):
    out = tmp_path / "gpu"
    hist = train(cfg(data_dir, out, max_iters=30, eval_interval=15, lr_decay_iters=60,
                     device="mps"))  # fmt: skip
    assert hist["device"] == "mps" and hist["evals"][-1]["val_loss"] < hist["evals"][0]["val_loss"]
    ck = torch.load(out / "ckpt.pt", weights_only=True)
    assert all(t.device.type == "cpu" for t in ck["model"].values())  # samples on the CPU
    more = train(cfg(data_dir, out, max_iters=40, eval_interval=10, lr_decay_iters=60,
                     device="mps", resume=True))  # fmt: skip
    assert more["start_iter"] == 30 and more["final_iter"] == 40
    from tinygpt.sample import sample

    assert sample(out / "ckpt.pt", "the", max_new_tokens=5, seed=1).startswith("the")


def test_device_flag_on_the_command_line(data_dir, tmp_path):
    from tinygpt.train import main

    with pytest.raises(ValueError, match="unknown device"):
        main(["--data", str(data_dir), "--out", str(tmp_path / "o"), "--preset", "smoke",
              "--max-iters", "1", "--device", "auto"])  # fmt: skip
