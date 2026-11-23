# tinygpt (nanoGPT-style, CPU only)

A small GPT you train from scratch on your own text, on the **CPU only**. The GPU is reserved
for Veritas training, and `tinygpt/device.py` refuses anything but the CPU. A test also fails
if any module mentions a GPU backend.

This is Jarvis plan step 7. Jarvis doesn't use it yet (there is no `NanoGPTProvider`).

## Setup (separate venv)

```bash
cd nanogpt
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt      # torch, numpy, pytest (~800 MB installed)
.venv/bin/python -m pytest -q                  # 43 tests, a few seconds
```

## Smoke run (no downloads, about a second)

```bash
.venv/bin/python -m tinygpt.smoke --workdir out/smoke-run --max-iters 300
```

It writes a synthetic corpus, prepares it, trains the `smoke` preset (~0.1M parameters) and
samples. On an M4, validation loss falls from 5.78 (random guessing) to about 0.6 in roughly
1 s.

## Train on TinyStories (public, 22.5 MB)

`TinyStoriesV2-GPT4-valid.txt` from Hugging Face `roneneldan/TinyStories` (CDLA-Sharing-1.0):
27,630 short stories separated by the literal text `<|endoftext|>`. Kept in
`data/raw/tinystories/` (gitignored).

```bash
.venv/bin/python -m tinygpt.prepare --input data/raw/tinystories --out data/tinystories \
    --vocab-size 4096 --split-on "<|endoftext|>"          # ~40 s: 5.0M train / 0.56M val tokens
.venv/bin/python -m tinygpt.train --data data/tinystories --out out/tinystories --preset small \
    --max-iters 5000 --lr-decay-iters 5000 --threads 4    # ~25 min at ~0.3 s/step
.venv/bin/python -m tinygpt.sample --ckpt out/tinystories/ckpt.pt --prompt "Once upon a time" \
    --tokens 200 --seed 1
```

`--split-on` makes each story its own document ending in the real end-of-text token, so the
separator isn't learned as text.

## Longer run on the Mac GPU (opt-in): 450 MB of TinyStories

Training uses the CPU unless you pass `--device mps` (Apple's GPU). Nothing picks the GPU by
itself, and an unavailable GPU is an error, not a quiet switch. Checkpoints always hold CPU
tensors, so sampling stays on the CPU.

The first 450 MiB of `TinyStoriesV2-GPT4-train.txt` (2.2 GB in full) is fetched with an HTTP
range request, then cut at the last complete story (575,852 stories). It reuses the
tokenizer from the 22.5 MB run, so both checkpoints share one vocabulary:

```bash
curl -L -r 0-471859199 -o data/raw/tinystories-450m/part.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
# (trim to the last "<|endoftext|>", then)
.venv/bin/python -m tinygpt.prepare --input data/raw/tinystories-450m --out data/tinystories-450m \
    --split-on "<|endoftext|>" --tokenizer data/tinystories/tokenizer.json
.venv/bin/python -m tinygpt.train --data data/tinystories-450m --out out/tinystories-450m \
    --preset small --batch-size 32 --max-iters 20000 --lr-decay-iters 20000 --warmup-iters 200 \
    --eval-interval 500 --eval-iters 20 --log-interval 100 --device mps    # add --resume to continue
```

## Train on your own text

```bash
# 1. Folder of .txt/.md -> tokens (byte-level BPE; hidden files and folders skipped)
.venv/bin/python -m tinygpt.prepare --input ~/Documents/notes --out data/notes --vocab-size 4096

# 2. Train (checkpoint + log in out/notes/)
.venv/bin/python -m tinygpt.train --data data/notes --out out/notes --preset small \
    --max-iters 2000 --lr-decay-iters 4000 --threads 4

# 3. Carry on later from the checkpoint (keep --lr-decay-iters the same)
.venv/bin/python -m tinygpt.train --data data/notes --out out/notes --preset small \
    --max-iters 4000 --lr-decay-iters 4000 --threads 4 --resume

# 4. Generate
.venv/bin/python -m tinygpt.sample --ckpt out/notes/ckpt.pt --prompt "The " --tokens 200 --seed 1
```

| Preset | Layers x width | Block | Params (4096 vocab) | CPU speed on M4 (batch 16, 4 threads) |
|---|---|---|---|---|
| `smoke` | 2 x 64 | 64 | ~0.1M | thousands of steps/min |
| `small` | 6 x 384 | 256 | ~12M | ~0.3 s/step |
| `base` | 8 x 512 | 256 | ~27M | slower; measure first |

All the training options are flags on `tinygpt.train`: `--batch-size`, `--lr`, `--min-lr`,
`--warmup-iters`, `--eval-interval`, `--dropout`, `--seed`, `--threads` and the rest.

## How it works

- **`tokenizer.py`:** byte-level BPE in pure Python.
  - Any text round-trips exactly.
  - The last id is `<|endoftext|>`, placed between documents.
  - Training is fine for a few MB of text, not for web-scale data.
- **`prepare.py`:** writes `train.bin` / `val.bin` (uint16), `tokenizer.json` and `meta.json`.
  The last 10% of tokens is the validation split.
- **`model.py`:** pre-norm decoder-only transformer, tied input/output embeddings, causal
  attention (`scaled_dot_product_attention`).
- **`train.py`:**
  - AdamW (weight decay on matrices only), linear warmup then cosine decay, gradient
    clipping.
  - Evals on a separate random stream, so they don't change training.
  - `ckpt.pt` holds the model, optimizer, step, config, tokenizer and RNG states. It's written
    to a temp file and then renamed, so an interrupted save can't corrupt it.
  - `--resume` continues bit-for-bit with the same thread count, and a test checks this.
- **`sample.py`:** loads the checkpoint with `weights_only=True` (tensors and plain data, no
  pickled code), then samples with temperature and top-k.

## Privacy

Prepared data (`data/`) and checkpoints (`out/`) are gitignored and stay on this machine. A
model trained on your notes can reproduce pieces of them, so treat its checkpoints like the
notes themselves.
