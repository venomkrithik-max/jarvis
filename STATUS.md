# STATUS

_Last updated: 2026-11-15 (session 6: personal assistant and voice)_

## Plan (MVP, student-benefits mode)

| Step | What | State |
|---|---|---|
| 1 | Ingestion + RAG with citations (local Chroma, CPU embeddings) | done (approved) |
| 2 | Agent loop + tools: `search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder` | done (approved) |
| 3 | MCP server (Python MCP SDK) exposing the same tools | done (review fixes applied) |

New direction (see `docs/DESIGN.md`, approved with changes). Jarvis becomes a personal
assistant with student, general and personal modes. Order:

| Next | What | State |
|---|---|---|
| A | Real LLM provider behind `LLMProvider`, keys via `.env` | **done (Gemini), awaiting OK; not yet run against the real API** |
| B | Router (personal needs action phrasing), general mode, fallback rules, mode shown | not started |
| C | Evals runner, mode-aware (incl. router accuracy, general-never-cited, fallback) | golden seed only: `evals/golden.jsonl`, 13 fixture items, uncommitted |
| D | Personal memory (notes and tasks), sensitive-data filter (incl. USN), CLI commands | not started |
| E | Laptop monitoring (`psutil`, read-only, no GPU) and `jarvis daily` | not started |
| later | FastAPI app, nanoGPT | out of scope |

## Review fixes (session 4)

Each fix started with a failing test. Now 254 fast tests pass plus 1 slow; ruff is clean.

1. **Grounding.** If a factual question gets an answer with no tool call (empty ledger, no `[n]`),
   the agent nudges once (`SEARCH_NUDGE`) to use `search_docs`. If the answer still has no
   sources, it's returned prefixed with `NOT_FROM_DOCS_LABEL` ("[Not from your documents] ..."),
   with `stop_reason=ungrounded`. Small talk (greetings, thanks, "what can you do") is exempt via
   `needs_facts()`. So are runs where a tool was called but returned no sources (e.g. a reminder).
2. **Citations.** An `[n]` missing from the ledger is no longer excused by a valid marker
   elsewhere. The agent nudges once, naming the bad markers. If they're still there, it strips
   them, appends a visible "removed citation(s) ... unverified" note, and reports
   `invalid_citations`. If no valid marker remains, the result is still `COULDNT_VERIFY`.
   `jarvis ask` (plain RAG) also strips and flags. The FakeProvider ignores all nudges when
   looking for the question.
3. **Conflicting eligibility rules.** Same field, different rules (e.g. a separate income limit
   per category), and the profile passes one but fails another: each of those reasons becomes
   `unknown` with `conflict: true`, the detail lists every stated rule, and the verdict is
   `unknown`, not `not_eligible`. If the profile passes or fails all of them, the outcome is
   certain and kept. A failure on another field still gives `not_eligible`. Rupee amounts now
   use Indian grouping (Rs 2,50,000).
4. **"India" is not a state.** It's removed from the regex domicile list, so "resident of India"
   adds no rule while "residents of India and domiciled in StateX" still yields StateX.
   LLM-extracted `domicile_state` values that aren't Indian states are dropped.
5. **`jarvis chat` confirmation.** I confirmed `cmd_chat` passes `_cli_confirm`: a y/N prompt on a
   TTY, `--yes` auto-approves, and anything non-interactive is skipped with a hint. New
   `tests/test_cli.py` runs the real CLI on a temp data dir: yes saves, no writes nothing,
   non-tty skips unless `--yes`. The wiring was already correct, so these tests passed on the
   first run.
   **MCP in Claude Desktop: not tested.** Testing needs a Desktop config edit, which is yours to
   make. Desktop 5.11492.5 is installed and its `mcp.log` is empty, so there's no local evidence.
   Public reports conflict: older ones say Desktop doesn't support elicitation; a 2026-08 bug
   report says some Desktop sessions advertise it but never show the prompt. Expected behaviour:
   - `elicit` + no elicitation capability: a clear error naming `JARVIS_MCP_CONFIRM=client`.
   - `elicit` + capability advertised but no prompt shown: on legacy connections the call now
     fails after 120 s ("No answer ...", nothing saved) instead of hanging. A modern connection
     returns `InputRequiredResult`, so the server never waits.
   - `client`: saves immediately, relying on Desktop's own per-tool approval prompt.
   - `deny`: always refuses.
   **Recommendation:** try `elicit` once. If you see no prompt, switch to `client`.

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
  is present, nudge once, then return `COULDNT_VERIFY` plus the retrieved sources (tightened in
  session 4, see above). The exact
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

## Session 5

- Design approved with changes; folded into `docs/DESIGN.md`.
- Private GitHub remote: https://github.com/venomkrithik-max/jarvis.
  - Ignore rules verified: `data/`, `.env`, `.env.*` and `chroma/` are ignored; `.env.example`
    is tracked on purpose.
  - Pattern scan of all 18 commits found no keys, tokens, private keys, home paths or emails.
    No scanner tool was installed, and gitleaks would be a system-wide install (not done).
  - The remote tree has 63 files and no `data/`, env or index files.
  - Commit author is the local `krithik@Krithiks-MacBook-Air.local` (left as is).

## Session 6: personal assistant usable today

Priority changed: build steps 1 to 4 below, each test-first, with tests and ruff run and a
commit after each step. Now 430 fast tests pass (plus 1 slow, 1 live); ruff is clean.
**No `.env` / GEMINI_API_KEY on this machine yet**, so general mode was exercised only through
the fake provider.

1. **Router (step B, minimal)** (`router.py`, `assistant.py`).
   - Rules first. Personal needs action phrasing. Small talk goes to general. Student keywords
     and high-stakes wording go to the documents.
   - An optional LLM classifier, sent the question only, picks student or general for the rest.
     It is only used when the provider isn't fake.
   - Every reply shows `[mode]`. General = one call with no tools, profile or memory, labelled
     `[General answer, not from your documents]`, with [n] markers stripped.
   - Fallback: a high-stakes question that isn't in the documents gets "not in your documents"
     plus the portal and an offer (`/general`). Any other miss gets an automatic labelled
     general answer. An ungrounded high-stakes guess is replaced by the refusal.
   - About 30 router cases, including the tricky ones ("remember how recursion works" is general,
     "remind me what the late fee is" is student).
2. **Memory and tasks (step D)** (`memory.py`, `sensitive.py`, `personal.py`, CLI).
   - Saves need explicit phrasing and a y/N confirm through the shared executor.
   - Sensitive data is refused before asking, and also inside the stores, which covers
     reminders and MCP too.
   - New commands: `jarvis memory list|delete|clear` and `jarvis tasks`.
   - Personal mode never calls the LLM, so memory never reaches Gemini.
   - Personal tools live in their own registry and are never on MCP (test added).
3. **Interactive chat and daily.**
   - `jarvis chat` without a question loops. quit/exit/q or Ctrl-D leaves, and `/general`
     re-asks. Provider errors don't end the session.
   - `jarvis daily` is local and deterministic.
4. **Voice (step V)** (`voice.py`).
   - Push-to-talk, faster-whisper 1.2.1 / CTranslate2 4.9.0 on CPU int8 (no GPU backend on this
     Mac), sounddevice, macOS `say` (text via stdin).
   - Spoken "yes" confirms saves; silence gives the microphone-permission hint.
   - Audio stays in memory only.
   - The model needs `jarvis voice-setup` (asks first). **Not downloaded yet**; waiting for
     your OK.
   - Voice packages are an optional `[voice]` extra, installed into `.venv`: 4 packages, about
     53 MB.

Known limits:
- The offline fake provider answers "last date" questions with the full deadline list (no topic
  search); Gemini doesn't have this problem.
- Chat turns are independent (no history is sent), so personal context never leaks into later
  prompts. Follow-up questions need to be self-contained for now.
- Laptop monitoring is skipped for now, as asked.

## Step A: Gemini provider

- `llm/gemini.py` calls the REST `generateContent` endpoint through httpx (no SDK, no new
  dependency).
  - Tool specs become `functionDeclarations`, with the schema trimmed to Gemini's keys.
  - Replies are parsed into text and tool calls; thought parts are hidden.
  - Raw reply parts are kept in `LLMResponse.raw` / `Message.raw` and replayed verbatim, because
    Gemini 3+ returns 400 when thought signatures are missing.
  - Parallel results are grouped into one turn, and native call ids are echoed back.
- Key: `GEMINI_API_KEY` from env/.env only. It goes in the `x-goog-api-key` header, never in a
  URL, repr or error. Model: `JARVIS_GEMINI_MODEL`, default `gemini-3.5-flash`. Doc snapshots
  disagree on the newest Flash version (3.5–3.8), so it's a setting.
- Errors: one retry on 429/5xx/network. Otherwise a `ProviderError` with a plain message
  (401/403 means check the key, 404 means set the model; also blocked prompts and empty
  candidates). The CLI prints one line and exits 1. `jarvis-mcp` logs the unwrapped reason.
- `jarvis llm-check`: a text call plus a tool-call probe, no tools executed.
- Tests: 21 offline (httpx.MockTransport), including an agent run end to end on mocked Gemini,
  plus 4 CLI tests and 1 MCP test. One `live` test is deselected by default (`pytest -m live`).
  Total: 280 fast tests pass, plus 1 slow and 1 live; ruff is clean.
- **Not verified against the real API yet** (no key on this machine). The first `jarvis llm-check`
  with your key is the real test of the wire format.
- Privacy: with `gemini`, the system prompt (date and whitelisted profile fields), the question
  and the retrieved passages go to Google. README says so and points to Google's terms for
  free-tier data use.

## Next session

1. You: create `~/jarvis/.env` with `JARVIS_LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`, then
   `jarvis llm-check`.
2. Me, on your OK: download the speech model (`jarvis voice-setup`) and run a transcription
   check. Then you try `jarvis voice`.
3. Next steps from the plan: the evals runner (mode-aware), then laptop monitoring.
4. You: real docs into `data/raw/` + `data/profile.json`, then `jarvis ingest`. These are needed
   for the real-file eval items.
5. Try Jarvis in Claude Desktop with the README snippet (I did not touch your Desktop config).
6. Old plan, superseded: step 4 (golden set of 30+ Q&A + one-command eval runner). It should include
   eligibility cases with known verdicts, deadline questions, and "not in the docs" questions.

## Open questions

- Conflicting per-category rules: should eligibility use `category` from the profile to pick
  the right rule? That would need category-aware extraction (LLM path). Today it's `unknown`.

- Which LLM provider(s) first in step 5?
- GitHub remote: private repo created 2026-11-15 after a history secret scan (clean).
