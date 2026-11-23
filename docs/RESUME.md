# Resume bullets: Jarvis

Every number below is measured in this repo (2026-11-23): eval reports in `docs/eval-results/`,
training logs in `nanogpt/out/` (gitignored; the curve and samples are in `nanogpt/docs/`),
test counts from `pytest -q`.

- **Built Jarvis, a privacy-first personal assistant in Python (macOS)** that answers
  questions from a user's own notes with citations, using hybrid retrieval (Chroma +
  MiniLM vector search fused with keyword search) and a router across docs, general,
  personal and explain modes; private notes are answered only by a local 4B model
  (Qwen3.5 4B, 2.74 GB, llama.cpp behind a Keychain API key) and personal actions never call
  a model. Covered by 826 automated tests.

- **Designed an evaluation harness (`jarvis eval`)** comparing Gemini and the local model on
  fixed question sets with citation and "no model call" invariants: the local model scored
  12/12 on notes questions, 12/12 on general questions and 11/12 on a harder multi-step set;
  Gemini scored 12/12 on notes and 10/12 on general (2 not run because of the free-tier
  quota). Added a claim check that rejects answers whose codes, dates or numbers are not in
  the cited note.

- **Implemented a GPT from scratch in PyTorch (tinygpt)**: byte-level BPE tokenizer, data
  pipeline, training loop with exact checkpoint resume, and sampling; trained a 12.3M-parameter
  model on 105M tokens of TinyStories for 20,000 steps on an Apple M4 GPU (about 3.3 h) to a
  validation loss of 1.437 (train 1.418). Covered by 52 tests.
