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
`fetch` refuses non-public targets (loopback, private, link-local/cloud-metadata, CGNAT, multicast),
checks every DNS answer and every redirect hop, and re-checks the connected peer address.

## Use

```bash
jarvis ingest              # incremental: only new/changed files are re-embedded; deleted files are pruned
jarvis stats               # what is indexed
jarvis ask "What is the last date to pay the exam fee?" --debug     # plain RAG, one shot
```

### Agent (step 2)

```bash
cp profile.example.json data/profile.json     # edit: semester, cgpa, income, domicile...
jarvis chat "Am I eligible for the <scheme name>?" --trace
jarvis chat "What deadlines are coming up?"
jarvis chat "Remind me to pay the exam fee on 2026-11-19"   # asks y/N before saving (or --yes)
jarvis due                 # reminders due in the next 7 days + overdue   (--all, --within N, --done ID)
```

The agent runs a bounded tool loop (`JARVIS_MAX_TURNS`, default 8) over four tools:
`search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder`. Before every model call it
injects a live-state block (today's date in IST + whitelisted profile fields). Final answers must
cite sources that were actually retrieved: an uncited answer gets one nudge, then "couldn't verify".

Safety: each tool call is classified `safe` (read-only), `ask` (local write, needs your y/N) or
`block` (unknown tools, anything that sounds like submit/send/pay, delivery-style args). Tools with
external effects cannot even be registered. Jarvis never submits applications or sends anything.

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
  clock.py           injectable clocks (IST)
  profile.py         profile.json loader (whitelisted fields only)
  prompts.py         system prompts + canned replies
  ingest/            loaders (html/pdf/txt), chunker, manifest, pipeline, SSRF-safe fetch
  rag/               embeddings (MiniLM ONNX CPU | hash), Chroma store, citations, cited answering
  llm/               provider interface (tool calling) + scriptable FakeProvider
  tools/             create_tools(): search, eligibility, deadlines, reminders
  agent/             loop (turn cap, live state, citation enforcement) + safety policy
  cli.py             `jarvis` command
tests/               pytest suite + synthetic fixtures (not real documents)
evals/               golden Q&A set + runner (step 4)
data/                raw docs + Chroma index (gitignored)
```
