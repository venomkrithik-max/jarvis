# STATUS

_Last updated: 2026-11-15 (session 1)_

## Plan (MVP, student-benefits mode)

| Step | What | State |
|---|---|---|
| 1 | Ingestion + RAG with citations (local Chroma, CPU embeddings) | **done, awaiting review** |
| 2 | Agent loop: `search_docs`, `check_eligibility` (profile.json), `deadline_tracker`, `set_reminder` | not started |
| 3 | MCP server (Python MCP SDK) exposing the same tools | not started |
| 4 | Evals: 30+ golden Q&A, retrieval hit rate, faithfulness, eligibility correctness, one command | not started |
| 5 | Real LLM providers behind the interface, keys via `.env` | interface + fake only |
| later | FastAPI app, personal-monitoring mode, nanoGPT | out of MVP scope |

## Step 1: what exists

- `jarvis ingest`: walks `data/raw/`, loads HTML (strips nav/scripts, flattens tables to `a | b`),
  PDF (per page, keeps page numbers), TXT/MD; paragraph-aware chunks (800 chars / 120 overlap);
  embeds with all-MiniLM-L6-v2 **ONNX on CPUExecutionProvider** (no torch, no MPS); upserts to
  Chroma at `data/chroma/` (cosine). Incremental by content hash; deleted files pruned; a bad file
  doesn't abort the run. Collection records its embedder and refuses a mismatched one.
- `data/raw/manifest.json` (optional): url/title/doc_type/published per file. Used in citations.
- `jarvis ask`: top-k retrieval, distance cutoff (`JARVIS_MAX_DISTANCE`, default 0.8), numbered-source
  prompt with strict citation rules, returns answer + citations (title, URL, page). Citation numbers
  that don't match a retrieved source are dropped. No relevant chunks means "couldn't find", with no LLM call.
- `jarvis fetch URL`: robots.txt check, 3 s per-host delay, 20 MB cap, PDF/HTML/TXT only, writes manifest.
- `llm/`: `LLMProvider` protocol + `FakeProvider` (deterministic extractive, cites sources).
- Tests: 31 fast (offline hash embedder, synthetic fixtures) + 1 slow (real ONNX model). ruff clean.

## Findings / decisions

- robots.txt (checked 2026-11-15): vtu.ac.in disallows only `/wp-admin/`. scholarships.gov.in,
  ssp.postmatric.karnataka.gov.in and aicte.gov.in have no robots.txt. That isn't permission;
  they are login/portal sites, so download by hand.
- Python: Homebrew 3.11.15 already installed; project venv in `.venv/` (nothing installed system-wide).
- Embedding model cache: `~/.cache/chroma/onnx_models/` (177 MB on disk incl. archive).
- FakeProvider is word-overlap based: retrieval is right, but paraphrased questions
  ("how much money" vs "Rs 20,000") get weak extractive answers. Expected; real LLM fixes this.

## Next session

1. You: drop 10-20 real VTU circulars / scholarship pages into `data/raw/` (+ manifest), run `jarvis ingest`.
2. Review step 1; on OK, start step 2 (agent + tools), with the tool-calling shape added to `LLMProvider`.
3. Tune `JARVIS_MAX_DISTANCE` once step 4's eval set exists.

## Open questions

- Which LLM provider(s) first in step 5?
- GitHub remote: repo is local-only so far; create a private remote when you want (`gh repo create --private`).
