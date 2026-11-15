# STATUS

_Last updated: 2026-11-15 (session 3)_

## Plan (MVP, student-benefits mode)

| Step | What | State |
|---|---|---|
| 1 | Ingestion + RAG with citations (local Chroma, CPU embeddings) | done (approved) |
| 2 | Agent loop + tools: `search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder` | done (approved) |
| 3 | MCP server (Python MCP SDK) exposing the same tools | **done, awaiting review** |
| 4 | Evals: 30+ golden Q&A, retrieval hit rate, faithfulness, eligibility correctness, one command | not started |
| 5 | Real LLM providers behind the interface, keys via `.env` | interface (with tool calling) + fake only |
| later | FastAPI app, personal-monitoring mode, nanoGPT | out of MVP scope |

## Step 3: what exists

- Pre-flight (session start): `pytest` 190 passed / 1 slow deselected; `ruff check` and
  `ruff format --check` clean. Nothing needed fixing.
- **`jarvis-mcp`** (`mcp_server.py`, official `mcp` SDK 2.3, low-level `Server`, stdio). A thin
  adapter: listing reads `ToolSpec` (name, description, JSON schema) from `create_tools(...)`;
  calls go through `agent/executor.py`, the same classify/confirm/validate/run pipeline the
  agent uses (extracted from the agent loop this session). Blocking work runs in a worker thread.
- Results: JSON text + identical `structuredContent`, always with `citations`
  `{n, title, url, source, page}`. Tool annotations: read-only/idempotent for READ tools,
  `openWorldHint=false` everywhere.
- Errors: `isError` results with plain messages for unknown tool, invalid arguments, nothing
  relevant (tools now return `found: false` + `message`), tool exceptions, policy refusals.
- Safety: blocked tools are neither listed nor callable. `set_reminder` (ask) needs confirmation:
  `JARVIS_MCP_CONFIRM=elicit` (default) prompts through the client, with form elicitation on
  handshake-era connections or an `InputRequiredResult` round trip on 2026-07-28+ ones. That
  round trip uses an HMAC-signed, 5-minute `request_state` bound to the tool + exact arguments, so
  forged or replayed-with-different-args confirmations are rejected. Args are validated before
  prompting. `client` trusts the client's approval UI; `deny` never runs it.
- No fetch tool over MCP (see decisions).
- Tests: 33 new (in-memory `Client(server)`: listing, each tool, citations incl. PDF page,
  confirmation accept/decline/cancel/unsupported in both protocol modes, forged state, bad input,
  unknown tool, tool failure, no relevant chunks; plus a real `jarvis-mcp` stdio subprocess
  test). Total 223 fast + 1 slow, ruff clean.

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

- MCP SDK 2.3 negotiates the 2026-07-28 protocol by default, where server-to-client requests have
  no back-channel (`NoBackChannelError`). Confirmation therefore has to use `InputRequiredResult`
  there. I prototyped both paths before building on them. Unknown: which protocol Claude Desktop
  negotiates and whether it supports elicitation. If it doesn't, set `JARVIS_MCP_CONFIRM=client`.
- Fetch is not exposed over MCP, even behind a flag: it's an outbound network tool, and the step-2
  policy (EXTERNAL tools unregistrable, `fetch` names blocked) would have to be loosened for it.
  The CLI keeps the SSRF-hardened `jarvis fetch`. Can be added behind a default-off flag if wanted.
- Confirmation keys are per-process: a pending confirmation doesn't survive a server restart.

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
2. Try Jarvis in Claude Desktop with the README snippet (I did not touch your Desktop config).
3. Review step 3; on OK, step 4 (golden set of 30+ Q&A + one-command eval runner). It should include
   eligibility cases with known verdicts, deadline questions, and "not in the docs" questions.

## Open questions

- Which LLM provider(s) first in step 5?
- GitHub remote: still local-only; create a private remote when you want.
