# tinygpt (public project code in nanogpt/)

tinygpt is a small nanoGPT-style language model trained from scratch on the CPU.

- Tokenizer: byte-level BPE. `tinygpt.prepare` uses a vocabulary of 4096 tokens by default
  and keeps the last 10% of tokens as the validation split.
- Presets: `smoke` (2 layers x 64 wide, about 0.1M parameters), `small` (6 layers x 384 wide,
  about 12M parameters) and `base` (8 layers x 512 wide, about 27M parameters).
- Training uses AdamW with linear warmup then cosine decay. Checkpoints are written to a temp
  file and renamed, and `--resume` continues bit-for-bit with the same thread count.
- The smoke run takes validation loss from 5.78 to about 0.6 in 300 steps.
