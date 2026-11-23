# tinygpt: a small GPT trained from scratch

A nanoGPT-style decoder-only transformer, written from scratch in PyTorch, with its own
byte-level BPE tokenizer, data preparation, training loop (exact resume) and sampler. It's a
learning project beside Jarvis; Jarvis doesn't use it to answer questions.

## Result: TinyStories, 20,000 steps on the M4 GPU

| | |
|---|---|
| Model | `small` preset: 6 layers, 6 heads, width 384, context 256, **12.3M parameters** (12,292,992) |
| Tokenizer | own byte-level BPE, 4,096 tokens (trained on the 22.5 MB TinyStories validation file) |
| Data | first 450 MiB of `TinyStoriesV2-GPT4-train.txt` (CDLA-Sharing-1.0): 575,820 stories, **105.4M train / 11.7M validation tokens** |
| Training | batch 32 x 256 tokens, AdamW, lr 6e-4 -> 6e-5 cosine, 20,000 steps = 164M tokens (about 1.6 epochs) |
| Hardware | MacBook Air M4, `--device mps`; about **3.3 h** of training (two runs: stopped near step 9,400, resumed from the step 9,000 checkpoint) |
| **Final loss** | **train 1.418, validation 1.437** (step 20,000; 20 eval batches each) |
| Checkpoint | 154 MB (model + optimizer state) |

| Step | 0 | 500 | 1,000 | 5,000 | 10,000 | 15,000 | 20,000 |
|---|---|---|---|---|---|---|---|
| Train loss | 8.388 | 2.838 | 2.347 | 1.743 | 1.578 | 1.469 | 1.418 |
| Val loss | 8.388 | 2.837 | 2.351 | 1.751 | 1.582 | 1.484 | 1.437 |

![loss curve](docs/loss-tinystories-450m.png)

(Step 0, loss 8.39, is off the chart's scale.) For comparison, the earlier CPU run (same model,
the 5M-token validation file, 5,000 steps) ended at train 1.73 / val 1.92: it was starting to
overfit. With 20x more data the train/val gap stays at about 0.02.

Five samples (prompt "Once upon a time", seeds 1-5, temperature 0.8, top-k 50) are in
[docs/samples-tinystories-450m.txt](docs/samples-tinystories-450m.txt). Seed 4, unedited:

> Once upon a time, there was a gentle cat named Fluffy. Fluffy lived in a small house with a
> little girl named Lily. They loved to play and have fun together. One day, Lily found a big,
> soft ball on the floor. She wanted to play with it, but she knew it was not hers. [...]

### Honest limits

- **Names and roles drift.** In seed 2, two different girls are both "Sue"; in seed 3, "Amy"
  becomes "Lily" near the end. Stories often contradict themselves (seed 4: Fluffy "didn't
  listen", but Lily is the one who plays with the ball).
- **No stop.** The model writes past the end of a story and starts another, because sampling
  doesn't stop at the end-of-text token.
- **Narrow.** It only knows the simple vocabulary of children's stories (TinyStories is
  GPT-4-written text for young readers). It isn't a general language model.
- **Loss is on its own tokenizer**, so 1.437 isn't comparable with numbers from models that
  use other tokenizers. Evals use 20 random batches, so the last digit is noisy.
- Still improving at step 20,000 (no plateau, no overfitting), so more steps would help.

## Tests

52 tests (`.venv/bin/python -m pytest -q`): tokenizer round trips, model shapes, exact resume,
the opt-in GPU device, a short real GPU run that resumes and samples on the CPU, and more.

## Setup (separate venv)

```bash
cd nanogpt
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt      # torch, numpy, pytest (~800 MB installed)
.venv/bin/python -m pytest -q                  # 52 tests, a few seconds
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
    --max-iters 5000 --lr-decay-iters 5000 --threads 4    # 38.6 min measured (0.46 s/step)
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
range request, then cut at the last complete story (575,820 stories after splitting). It reuses the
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

| Preset | Layers x width | Block | Params (4096 vocab) | Speed on M4 (CPU: batch 16, 4 threads) |
|---|---|---|---|---|
| `smoke` | 2 x 64 | 64 | ~0.1M | thousands of steps/min |
| `small` | 6 x 384 | 256 | 12.3M | 0.46 s/step (measured, 5,000 steps); GPU at batch 32: 0.54-0.62 s/step while sharing the GPU with other work |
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
