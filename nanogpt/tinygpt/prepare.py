"""Dataset prep: a folder of .txt / .md files -> train.bin, val.bin, tokenizer.json, meta.json.

    python -m tinygpt.prepare --input ~/notes --out data/notes --vocab-size 4096

Hidden files and folders (.obsidian, .git, dot-files) are skipped. Each document ends with
<|endoftext|>. A document is one file, or with `--split-on SEP` each piece of a file between
literal SEP strings (TinyStories separates stories with the text "<|endoftext|>"), so the
separator becomes the real end-of-text token instead of being learned as text.
The last `val_fraction` of the tokens is the validation split. Token ids are
stored as uint16. Everything stays on this machine.
"""

from __future__ import annotations

import argparse
import json
from array import array
from pathlib import Path

import numpy as np

from tinygpt.tokenizer import ByteBPE

SUFFIXES = {".txt", ".md"}


def collect(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUFFIXES
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )  # fmt: skip


def prepare(src: Path | str, out: Path | str, vocab_size: int = 4096,
            val_fraction: float = 0.1, split_on: str | None = None,
            tokenizer: Path | str | None = None) -> dict:  # fmt: skip
    """`tokenizer`: reuse an existing tokenizer.json instead of training one (big corpora, and
    checkpoints that should share a vocabulary). Token ids are stored as uint16 as they're made,
    so memory stays near the size of the text, not of a Python list of ints."""
    if not 0 < val_fraction <= 0.5:
        raise ValueError(f"val_fraction must be in (0, 0.5], got {val_fraction}")
    src, out = Path(src).expanduser(), Path(out)
    files = collect(src)
    if not files:
        raise ValueError(f"{src}: no .txt or .md files found")
    texts = [f.read_text(encoding="utf-8", errors="replace") for f in files]
    if split_on:
        texts = [doc.strip() for t in texts for doc in t.split(split_on)]
        texts = [t for t in texts if t]
        if not texts:
            raise ValueError(f"{src}: nothing left after splitting on {split_on!r}")
    tok = ByteBPE.load(tokenizer) if tokenizer else ByteBPE.train("\n\n".join(texts), vocab_size)
    if tok.vocab_size > 65535:
        raise ValueError("vocab_size must fit in uint16")
    ids = array("H")
    for text in texts:
        ids.extend(tok.encode(text))
        ids.append(tok.eot)
    arr = np.frombuffer(ids, dtype=np.uint16)
    n_val = max(1, int(len(arr) * val_fraction))
    out.mkdir(parents=True, exist_ok=True)
    arr[:-n_val].tofile(out / "train.bin")
    arr[-n_val:].tofile(out / "val.bin")
    tok.save(out / "tokenizer.json")
    meta = {"vocab_size": tok.vocab_size, "train_tokens": int(len(arr) - n_val),
            "val_tokens": int(n_val), "files": len(files), "documents": len(texts),
            "dtype": "uint16"}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m tinygpt.prepare", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--input", required=True, help="folder of .txt/.md files")
    ap.add_argument("--out", required=True, help="output folder, e.g. data/notes")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument(
        "--split-on", help='literal document separator inside files, e.g. "<|endoftext|>"'
    )
    ap.add_argument("--tokenizer", help="reuse this tokenizer.json instead of training one")
    args = ap.parse_args(argv)
    meta = prepare(args.input, args.out, args.vocab_size, args.val_fraction, args.split_on,
                   args.tokenizer)  # fmt: skip
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
