# Jarvis: Student Ops Copilot

Answers student questions about scholarships, VTU circulars and opportunities, **with citations**,
using a local RAG pipeline (Chroma + CPU embeddings). Provider-agnostic LLM layer; agent, MCP server
and evals are being built step by step (see [STATUS.md](STATUS.md)).

## Setup

Requires Python 3.11+ (uses Homebrew's `python3.11`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # optional; defaults work
```

## Add documents

Download public pages/PDFs **manually** into `data/raw/` (gitignored). Subfolders are fine.
Supported: `.pdf`, `.html`/`.htm`, `.txt`, `.md`. Scanned (image-only) PDFs are skipped with a warning.

Optionally record provenance in `data/raw/manifest.json` so citations show the real URL:

```json
{"files": {"vtu/exam-fee.pdf": {"url": "https://vtu.ac.in/...", "doc_type": "circular",
                                "title": "Exam fee notification", "published": "2026-10-01"}}}
```

Or fetch a single URL politely (checks robots.txt, 3 s per-host delay, writes the manifest entry):

```bash
jarvis fetch "https://vtu.ac.in/<page-or-pdf>" --doc-type circular
```

Check a site's terms before fetching. NSP and SSP are login portals: download those pages by hand.

## Use

```bash
jarvis ingest              # incremental: only new/changed files are re-embedded; deleted files are pruned
jarvis stats               # what is indexed
jarvis ask "What is the last date to pay the exam fee?" --debug
```

## Develop

```bash
pytest                     # fast suite (offline hash embedder)
pytest -m slow             # real MiniLM ONNX model on CPU (~80 MB download on first run)
ruff check . && ruff format --check .
```

## Layout

```
src/jarvis/
  config.py          settings from env/.env
  ingest/            loaders (html/pdf/txt), chunker, manifest, pipeline, robots-aware fetch
  rag/               embeddings (MiniLM ONNX CPU | hash), Chroma store, cited answering
  llm/               provider interface + deterministic FakeProvider
  cli.py             `jarvis` command
tests/               pytest suite + synthetic fixtures (not real documents)
evals/               golden Q&A set + runner (step 4)
data/                raw docs + Chroma index (gitignored)
```
