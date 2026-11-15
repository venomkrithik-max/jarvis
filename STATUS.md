# STATUS

_Last updated: 2026-11-15 (session 2)_

## Plan (MVP, student-benefits mode)

| Step | What | State |
|---|---|---|
| 1 | Ingestion + RAG with citations (local Chroma, CPU embeddings) | done (approved) |
| 2 | Agent loop + tools: `search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder` | **done, awaiting review** |
| 3 | MCP server (Python MCP SDK) exposing the same tools | not started |
| 4 | Evals: 30+ golden Q&A, retrieval hit rate, faithfulness, eligibility correctness, one command | not started |
| 5 | Real LLM providers behind the interface, keys via `.env` | interface (with tool calling) + fake only |
| later | FastAPI app, personal-monitoring mode, nanoGPT | out of MVP scope |

## Step 2: what exists

- **LLM interface** (`llm/base.py`): `chat(system, messages, tools) -> LLMResponse(text, tool_calls)`,
  with `ToolSpec` (JSON Schema), `ToolCall`, and `tool` role messages. `FakeProvider` has a scripted
  mode (list of responses or callables, records every call) and an offline heuristic mode that
  routes to tools and answers extractively with citations.
- **Agent** (`agent/loop.py`): hard cap of `JARVIS_MAX_TURNS` model calls (default 8). The live-state
  block (date/time IST from an injectable `Clock` + profile) is rebuilt in the system prompt before
  *every* call and never accumulates in history. One `SourceLedger` per run gives every retrieved
  chunk a stable `[n]` across tool calls. Final-answer check: cited numbers must exist in the ledger;
  if sources were retrieved (or `[n]` markers appear with nothing retrieved) and no valid citation
  is present, nudge once, then return `COULDNT_VERIFY` plus the retrieved sources. The exact
  `NOT_FOUND` reply is accepted without citations. Bad args and tool exceptions go back to the model
  as errors.
- **Tools** (`tools/`, built by `create_tools(store, clock, llm, ...)`):
  - `search_docs`: top-k with distance cutoff and an optional `doc_type` filter.
  - `check_eligibility`: picks the best-matching document, extracts rules (LLM extractor whose output
    is validated: known field, valid op, quote must occur verbatim in the cited chunk; regex
    extractor fills gaps), evaluates the profile with a pure function. Verdict is
    `meets_listed_criteria` / `not_eligible` / `unknown` (never "eligible" with no rules or missing
    profile data), with per-criterion reasons and citations.
  - `deadline_tracker`: date parsing (`20 Nov 2026`, `November 20, 2026`, `20/11/2026` dd/mm), only in
    deadline-ish sentences; days left from the clock; no query scans everything, a topic query
    respects the cutoff.
  - `set_reminder`: atomic JSON store `data/reminders.json`; `jarvis due` (`--all`, `--within`, `--done`).
- **Safety** (`agent/safety.py`): pure `classify(name, effect, args)` returns safe/ask/block. Read-only
  tools are safe, local writes ask (CLI y/N, `--yes`, denied when non-interactive), and these are
  blocked: unknown tools, EXTERNAL effect, names with submit/apply/send/pay/... tokens, and
  delivery-style args (email, phone, webhook, url...). `ToolRegistry` refuses EXTERNAL tools outright.
- **Profile** (`profile.py`): `data/profile.json`, whitelisted + type/range-checked fields only
  (name, IDs and other fields are dropped before they can reach a prompt). `year` is derived from semester.
- **SSRF-hardened `jarvis fetch`**: http(s) only; localhost/.local names refused; IP literals and
  *all* DNS answers must be global (IPv4-mapped/6to4 unwrapped; catches `2130706433`, `0x7f.1`);
  the same check runs on every redirect hop and on robots.txt; the peer IP is re-checked after
  connecting (DNS rebinding); env proxies ignored; streamed 20 MB cap.
- Tests: 190 fast + 1 slow, ruff clean. Written before the implementation and run red first.

## Findings / decisions

- robots.txt (2026-11-15): vtu.ac.in disallows only `/wp-admin/`; NSP/SSP/AICTE have none. They're
  portals, so download by hand.
- Deadline tracker bug caught in the demo: a vague "what's coming up?" query was over the 0.8 cosine
  cutoff for every chunk. Fixed by scanning all chunks when no topic is given; regression test added.
- Peer-IP check verified against a real local server: it works in the response-hook position (the
  socket is closed after the body is read, so it must run there) and fails closed if unreadable.
- Residual SSRF risk: with rebinding, the GET request is sent before the peer check rejects it.
  Body is never read or saved. Acceptable for a personal tool. Pinning the IP in a custom
  transport would close it fully.
- Regex rule extraction is a heuristic baseline (e.g. any "third year" sentence becomes a year
  rule). The validated LLM extractor is the main path once a real provider exists.
- Privacy note for step 5: the profile (whitelisted fields) is sent to the LLM provider in the
  system prompt.
- Python 3.11.15 (Homebrew) in `.venv/`; all CPU (ONNX CPUExecutionProvider), no MPS.

## Next session

1. You: real docs into `data/raw/` + `data/profile.json`, then `jarvis ingest` and try `jarvis chat`.
2. Review step 2; on OK, step 3 (MCP server over the same `create_tools` registry + safety policy).
3. Step 4's eval set should include eligibility cases with known verdicts and deadline questions.

## Open questions

- Which LLM provider(s) first in step 5?
- Should `ask` tools in the MCP server (step 3) rely on the MCP client's confirmation UI, or stay blocked?
- GitHub remote: still local-only; create a private remote when you want.
