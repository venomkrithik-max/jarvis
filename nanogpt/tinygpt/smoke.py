"""Smoke run: synthetic corpus -> prepare -> train the `smoke` preset -> sample. CPU only, no
downloads, about a second or two.

    python -m tinygpt.smoke --workdir out/smoke-run --max-iters 300
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tinygpt.prepare import prepare
from tinygpt.sample import sample
from tinygpt.train import TrainConfig, train

_ADJ = ["quick", "lazy", "small", "bright", "quiet", "careful", "curious", "patient"]
_NOUN = ["model", "student", "robot", "cat", "notebook", "compiler", "teacher", "garden"]
_VERB = ["reads", "trains", "writes", "watches", "tests", "builds", "draws", "finds"]


def write_corpus(folder: Path | str, n_lines: int = 2000, seed: int = 0) -> Path:
    """Deterministic, grammatical nonsense: easy to learn, so loss should fall fast."""
    rng = random.Random(seed)
    lines = [f"The {rng.choice(_ADJ)} {rng.choice(_NOUN)} {rng.choice(_VERB)} the "
             f"{rng.choice(_NOUN)}." for _ in range(n_lines)]  # fmt: skip
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "corpus.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_smoke(workdir: Path | str, max_iters: int = 300, threads: int = 2) -> dict:
    workdir = Path(workdir)
    write_corpus(workdir / "corpus", n_lines=1500)
    prepare(workdir / "corpus", workdir / "data", vocab_size=320)
    hist = train(TrainConfig(
        data_dir=workdir / "data", out_dir=workdir / "out", preset="smoke", batch_size=16,
        max_iters=max_iters, lr=3e-3, min_lr=3e-4, warmup_iters=10,
        eval_interval=max(1, max_iters // 4), eval_iters=8, threads=threads, log_interval=0,
    ))  # fmt: skip
    text = sample(workdir / "out" / "ckpt.pt", "The ", max_new_tokens=40, seed=0)
    return {"initial_val_loss": hist["evals"][0]["val_loss"],
            "final_val_loss": hist["evals"][-1]["val_loss"], "iters": hist["final_iter"],
            "params": hist["params"], "device": hist["device"], "seconds": hist["seconds"],
            "sample": text}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tinygpt.smoke", description=__doc__.split("\n")[0])
    ap.add_argument("--workdir", default="out/smoke-run")
    ap.add_argument("--max-iters", type=int, default=300)
    a = ap.parse_args(argv)
    print(json.dumps(run_smoke(a.workdir, a.max_iters), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
