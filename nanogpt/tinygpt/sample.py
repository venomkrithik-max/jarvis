"""Generate text from a checkpoint, on the CPU.

python -m tinygpt.sample --ckpt out/notes/ckpt.pt --prompt "The " --tokens 200 --seed 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tinygpt.device import cpu_device
from tinygpt.model import GPT, GPTConfig
from tinygpt.tokenizer import ByteBPE


def load(ckpt_path: Path | str) -> tuple[GPT, ByteBPE]:
    # weights_only=True: the checkpoint is plain tensors and dicts, never pickled code.
    ck = torch.load(ckpt_path, map_location=cpu_device(), weights_only=True)
    model = GPT(GPTConfig(**ck["model_args"]))
    model.load_state_dict(ck["model"])
    return model.eval(), ByteBPE.from_dict(ck["tokenizer"])


def sample(ckpt_path: Path | str, prompt: str = "", max_new_tokens: int = 200,
           temperature: float = 0.8, top_k: int | None = 50,
           seed: int | None = None) -> str:  # fmt: skip
    model, tok = load(ckpt_path)
    ids = (tok.encode(prompt) or [tok.eot])[-model.config.block_size :]
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    out = model.generate(torch.tensor([ids]), max_new_tokens, temperature, top_k, generator=gen)
    return prompt + tok.decode(out[0, len(ids) :].tolist())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m tinygpt.sample", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    print(sample(a.ckpt, a.prompt, a.tokens, a.temperature, a.top_k, a.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
