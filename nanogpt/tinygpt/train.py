"""Training loop: AdamW, warmup + cosine decay, gradient clipping, evals, atomic checkpoints
and exact resume. The CPU by default; the GPU only with --device (see device.py).

    python -m tinygpt.train --data data/notes --out out/notes --preset small \
        --max-iters 2000 --lr-decay-iters 4000
    python -m tinygpt.train --data data/notes --out out/notes --preset small \
        --max-iters 4000 --lr-decay-iters 4000 --resume

out/<name>/ckpt.pt holds the model, optimizer, iteration, config, tokenizer and RNG states,
so `--resume` continues bit-for-bit (same thread count). It's written to a temp file first and
then renamed, so an interrupted save never leaves a broken checkpoint. log.jsonl gets one line
per log/eval. Keep lr_decay_iters fixed across resumes so the schedule doesn't change.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from tinygpt.device import CPU, pick_device, set_threads
from tinygpt.model import GPT, GPTConfig, config_for
from tinygpt.tokenizer import ByteBPE

CKPT = "ckpt.pt"


@dataclass
class TrainConfig:
    data_dir: Path | str
    out_dir: Path | str
    preset: str = "small"
    batch_size: int = 16
    block_size: int | None = None  # default: the preset's
    max_iters: int = 2000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 100
    lr_decay_iters: int | None = None  # default: max_iters
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    dropout: float = 0.0
    eval_interval: int = 200
    eval_iters: int = 20
    log_interval: int = 50  # 0 = quiet
    seed: int = 1337
    threads: int = 4
    device: str = "cpu"  # cpu (default) | the Mac GPU, opt-in by name (see device.py)
    resume: bool = False


def lr_at(it: int, c: TrainConfig) -> float:
    decay = c.lr_decay_iters or c.max_iters
    if it < c.warmup_iters:
        return c.lr * (it + 1) / c.warmup_iters
    if it >= decay:
        return c.min_lr
    ratio = (it - c.warmup_iters) / max(1, decay - c.warmup_iters)
    return c.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (c.lr - c.min_lr)


def _batch(data: np.ndarray, block: int, size: int, gen: torch.Generator):
    ix = torch.randint(len(data) - block - 1, (size,), generator=gen).tolist()
    x = torch.from_numpy(np.stack([data[i : i + block].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1 : i + 1 + block].astype(np.int64) for i in ix]))
    return x, y


def _optimizer(model: GPT, c: TrainConfig) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": c.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]  # fmt: skip
    return torch.optim.AdamW(groups, lr=c.lr, betas=(0.9, 0.95))


def _save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _config_dict(c: TrainConfig) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(c).items()}


def _to_cpu(obj):
    """Checkpoints always hold CPU tensors, so they load anywhere (and sample on the CPU)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(CPU)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def train(c: TrainConfig) -> dict:
    device = pick_device(c.device)
    set_threads(c.threads)
    data_dir, out = Path(c.data_dir), Path(c.out_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    tok = ByteBPE.load(data_dir / "tokenizer.json")
    splits = {s: np.memmap(data_dir / f"{s}.bin", dtype=np.uint16, mode="r")
              for s in ("train", "val")}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, log_path = out / CKPT, out / "log.jsonl"

    if c.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"{ckpt_path} not found: nothing to resume")
        ck = torch.load(ckpt_path, map_location=CPU, weights_only=True)
        model = GPT(GPTConfig(**ck["model_args"]))
        model.load_state_dict(ck["model"])
        model.to(device)
        opt = _optimizer(model, c)
        opt.load_state_dict(ck["optimizer"])
        gen = torch.Generator()
        gen.set_state(ck["generator_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        iter_num, best = ck["iter_num"], ck["best_val_loss"]
    else:
        torch.manual_seed(c.seed)
        model = GPT(config_for(c.preset, meta["vocab_size"], block_size=c.block_size,
                               dropout=c.dropout))  # fmt: skip
        model.to(device)
        opt = _optimizer(model, c)
        gen = torch.Generator().manual_seed(c.seed)
        iter_num, best = 0, float("inf")
        log_path.write_text("")
    block = model.config.block_size
    for s, arr in splits.items():
        if len(arr) <= block + 1:
            raise ValueError(f"{s}.bin has {len(arr)} tokens; need more than block_size+1 "
                             f"({block + 1}). Add text or use a smaller block.")  # fmt: skip

    def log(entry: dict) -> None:
        with log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        if c.log_interval:
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in entry.items()))  # fmt: skip

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        g = torch.Generator().manual_seed(c.seed + 9_999)  # own stream: training is unaffected
        losses = {}
        for s, arr in splits.items():
            vals = [model(*(t.to(device) for t in _batch(arr, block, c.batch_size, g)))[1].item()
                    for _ in range(c.eval_iters)]  # fmt: skip
            losses[f"{s}_loss"] = float(np.mean(vals))
        model.train()
        return losses

    def checkpoint() -> None:
        _save({"model": _to_cpu(model.state_dict()), "optimizer": _to_cpu(opt.state_dict()),
               "model_args": asdict(model.config), "config": _config_dict(c),
               "tokenizer": tok.to_dict(), "iter_num": iter_num, "best_val_loss": best,
               "generator_state": gen.get_state(), "torch_rng_state": torch.get_rng_state()},
              ckpt_path)  # fmt: skip

    evals: list[dict] = []
    start_iter, t0 = iter_num, time.monotonic()
    model.train()
    if not c.resume:
        evals.append({"iter": 0, **evaluate()})
        log(evals[-1])
    while iter_num < c.max_iters:
        lr = lr_at(iter_num, c)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = (t.to(device) for t in _batch(splits["train"], block, c.batch_size, gen))
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if c.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
        opt.step()
        iter_num += 1
        if c.log_interval and iter_num % c.log_interval == 0:
            log({"iter": iter_num, "loss": loss.item(), "lr": lr,
                 "s": round(time.monotonic() - t0, 1)})  # fmt: skip
        if iter_num % c.eval_interval == 0 or iter_num == c.max_iters:
            evals.append({"iter": iter_num, **evaluate()})
            best = min(best, evals[-1]["val_loss"])
            log(evals[-1])
            checkpoint()
    return {"evals": evals, "start_iter": start_iter, "final_iter": iter_num,
            "best_val_loss": best, "device": device.type, "params": model.num_params(),
            "seconds": round(time.monotonic() - t0, 2)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tinygpt.train", description="Train a small GPT.")
    ap.add_argument("--data", required=True, help="folder made by tinygpt.prepare")
    ap.add_argument("--out", required=True, help="checkpoint folder")
    for f in fields(TrainConfig):
        if f.name in ("data_dir", "out_dir", "resume"):
            continue
        kind = {"int | None": int, "float": float, "int": int, "str": str}.get(str(f.type), str)
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=f.default)
    ap.add_argument("--resume", action="store_true", help="continue from out/ckpt.pt")
    a = vars(ap.parse_args(argv))
    c = TrainConfig(data_dir=a.pop("data"), out_dir=a.pop("out"), **a)
    hist = train(c)
    print(json.dumps({k: v for k, v in hist.items() if k != "evals"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
