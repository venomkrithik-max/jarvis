# STATUS

_Last updated: 2026-11-23 (session 11: resume-ready; earlier, session 9: private notes stay local, claim check, hybrid search, close-match routing, companion Phase 1, tinygpt on the GPU)_

Jarvis is a personal assistant and second brain over your own files. Design:
[docs/DESIGN.md](docs/DESIGN.md). Privacy: [PRIVACY.md](PRIVACY.md).

## Plan (build order: 7, 3, 4, 5, 6, 8)

| Step | What | State |
|---|---|---|
| 1 | API key in the macOS Keychain (`jarvis key set/status/clear`), PRIVACY.md | **done** |
| 2 | Remove student mode; docs mode over a configurable notes folder | **done** |
| 3 | `jarvis watch`: macOS notification when a reminder is due; morning summary on first chat of the day | **done** |
| 4 | Repeating reminders and snooze | **done** |
| 5 | Session-only chat history for follow-ups (never saved, no personal data) | **done** |
| 6 | Merge duplicate notes; voice speaks only prose | **done** |
| 7 | `nanogpt/`: CPU tokenizer, dataset prep, small GPT, train with checkpoint/resume, sample, smoke run, tests | **done** |
| 8 | `LocalProvider` (`JARVIS_LLM_PROVIDER=local`): local open model for general answers, labelled `[Local model]`; in the evals beside Gemini | **done**: Qwen3.5 4B running, checked for real |

## What exists now

- **Docs mode (second brain):** `jarvis ingest` indexes `JARVIS_NOTES_DIR` (default
  `data/notes`; `.md`, `.txt`, `.html`, `.pdf`; hidden folders skipped) into a local Chroma
  collection `notes`, using MiniLM on the CPU. Answers are cited.
  - The agent loop is capped at 8 turns, enforces citations, and nudges once for an uncited
    answer.
  - A miss gets a labelled general answer (`[docs -> general]`).
- **Router:** personal (action phrasing), then small talk, then docs (references to your
  files), then the LLM classifier (docs/general, real provider only), then general.
  `--mode docs|general|personal`, and `/docs` and `/general` in chat.
- **General mode:** one LLM call with no tools and no personal data, always labelled, never
  cited.
- **Personal mode:** reminders (`jarvis due`), notes and tasks (`jarvis memory`, `jarvis tasks`)
  and `jarvis daily`.
  - Everything is local; the LLM is never called.
  - Saves need explicit phrasing and a y/N confirmation.
  - Sensitive data is refused.
- **Voice:** push-to-talk, faster-whisper on the CPU (int8) and macOS `say`. Audio stays in
  memory. The speech model isn't downloaded yet; `jarvis voice-setup` asks first.
- **Safety:** pure safe/ask/block classifier, external tools unregistrable, every write
  confirmed.
- **MCP:** `jarvis-mcp` exposes `search_docs` and `set_reminder` with citations, and confirms
  writes by elicitation or client approval. Personal tools are never exposed.
- **Provider:** Gemini over REST, or the offline fake (the default). The key is read from the
  Keychain only.
- **Reminders that go off:** `jarvis watch` (macOS notifications), plus a morning summary
  on the first chat of the day. Repeating reminders and snooze.
- **Local model:** Qwen3.5 4B (Q4_K_M) in llama.cpp's `llama-server` on the Metal GPU,
  loopback only. General answers with `JARVIS_GENERAL_PROVIDER=local`.
- **Tests:** 658 fast tests pass (plus 1 slow, 1 live), and ruff is clean. nanogpt has 46
  of its own.

## Session 7 (2026-11-18)

### Step 1: Keychain and PRIVACY.md (commit e11eac3)

- `jarvis key set|status|clear` stores `GEMINI_API_KEY` through `/usr/bin/security`. The secret
  goes on stdin, never in argv, and every save is read back.
- A key in `.env` is ignored with a warning. An exported shell variable overrides the Keychain.
- `llm-check` shows where the key came from.
- Tests never touch the real Keychain. One round trip runs against a throwaway keychain file.
- PRIVACY.md lists every outbound path and everything kept on disk.

### Step 2: student mode removed (branch `remove-student-mode`, merged)

Removed:
- **Source:** `tools/eligibility.py`, `tools/deadlines.py`, `text.py`, `profile.py`,
  `profile.example.json`.
- **Behaviour:** the student router rules, `is_high_stakes`, `portal_hint`, the "check the
  portal" fallback and `OFFER_GENERAL`, the `doc_type` filter and `--doc-type`, and the VTU
  voice vocabulary.
- **Tests:** `test_eligibility.py`, `test_deadlines.py`, the profile tests (the file became
  `test_clock.py`), and the high-stakes and portal tests.

Added:
- Docs mode.
- `JARVIS_NOTES_DIR`, with hidden-folder skipping and per-file ingest output.
- `/docs` in chat.
- `JARVIS_VOICE_VOCAB`.

Kept: RAG, citations, the agent loop, safety, MCP, memory and voice.

### Step 7: nanoGPT (`nanogpt/`, own venv)

- `tinygpt` package:
  - byte-level BPE tokenizer
  - `prepare` (folder -> uint16 train/val bins)
  - GPT with `smoke` (~0.1M), `small` (~12M) and `base` (~27M) presets
  - `train` (AdamW, warmup + cosine, atomic checkpoints, exact `--resume`)
  - `sample`, and `smoke`
- CPU only, enforced in `device.py`. A test also fails if any module mentions a GPU backend.
- Smoke run: validation loss 5.78 -> 0.61 in 300 steps (1.2 s).
- The `small` preset trains at ~0.3 s/step (batch 16 x 256, 4 threads).
- 43 tests, run with `cd nanogpt && .venv/bin/python -m pytest`.

### Step 3: reminders that go off

- `jarvis watch` (and `--once`) sleeps until the next due reminder (60 s cap), then shows a
  macOS notification through `osascript`. The text is passed as an argument, never spliced
  into the script.
- Each reminder is shown once (`notified` is saved in reminders.json). Late reminders say when
  they were due, a failed notification is retried, and a lock file stops a second watcher.
- Morning summary: the first `jarvis chat` or `jarvis voice` of the day prints `jarvis daily`
  first. The day starts at 4 am; `JARVIS_MORNING_SUMMARY=0` turns it off. `data/state.json`
  holds only that date.
- Checked for real: `osascript` accepted a notification and the second run stayed quiet.
  Whether the banner shows depends on macOS notification permission for Script Editor.

### Step 4: repeating reminders and snooze

- `repeat.py` parses repeat phrases to canonical specs (daily, every N days, weekdays,
  weekends, weekly, monthly, day lists, every N minutes with a 5-minute minimum) and finds
  the next occurrence strictly after now. Missed occurrences are skipped; monthly keeps the
  anchor day.
- Reminders gain `repeat` and `anchor`. After firing, a repeating reminder moves to its next
  occurrence. `--done` ticks off one occurrence, and `jarvis due --stop ID` ends a series.
- Snooze: in chat ("snooze 15 minutes", y/N confirmed, `snooze_reminder` tool, personal only)
  or `jarvis snooze`. Without an id it targets the reminder that last went off within 2 hours.
  Only that occurrence moves, and a reminder that hasn't gone off is never moved earlier.
- The `set_reminder` tool has an optional `repeat` (so it's on MCP too).
- Checked for real through the CLI: repeating reminders, the 5-minute minimum, `--done`,
  snooze and `--stop`.

### Step 5: session-only chat history

- `Assistant` keeps the last 6 docs/general exchanges (at most 6,000 characters) in memory
  only: never on disk, gone at exit or on `/new`. One-shot `jarvis chat "…"` starts fresh.
- Personal turns and any turn the sensitive-data filter flags are never kept. `[n]` markers
  are stripped from stored answers.
- Docs calls get docs and general history; general calls get general history only, so nothing
  from your notes reaches a general call.
- Router: a follow-up ("why?", "what about …", "explain that", short questions with
  "it/that") keeps the previous mode. Personal and docs rules still win.
- A test runs a real chat session and checks no file under the data dir contains the
  conversation.

### Step 6: duplicate notes, prose-only speech

- `near_duplicate()`: equal after normalising (case, punctuation, articles), or >= 80% word
  overlap, with the same numbers and the same negation.
  - Saving an exact repeat does nothing and asks nothing ("Already noted").
  - A near-duplicate updates the existing note or open task (newest wording, same id). Notes
    and tasks never merge with each other.
- `jarvis memory dedupe` previews duplicate groups already in the file and merges on y/N
  (oldest id, newest wording).
- Voice `speakable()` drops list lines ("N items are on screen"), URLs, code blocks ("The
  code is on screen"), long inline code, tables and heading marks. Link text is kept.
- Checked for real through the CLI: exact repeat skipped, rewording merged, negation kept
  separate.

### Step 8: local model provider and evals

- `LocalProvider`: llama.cpp `llama-server`, OpenAI-compatible `/v1/chat/completions` over
  httpx.
  - Loopback URLs only, and proxies are ignored. One retry on 5xx and network errors.
  - Clear errors, including "start `llama-server ... -ngl 0`".
  - Text only: tools are refused.
- `JARVIS_GENERAL_PROVIDER=local`: general answers from the local model, labelled
  `[Local model]`. Docs and personal never reach it, and it gets general history only.
- `jarvis eval`: 12 general questions (`evals/general.jsonl`) to each provider through the
  same `general_reply()` path as chat. It scores whole-word hits, the general-mode invariant
  and latency, prints a side-by-side table and writes a JSON report.
- Checked for real: with no server running, the eval shows `ERR` per question,
  `llm-check` explains how to start the server CPU-only, and a LAN URL is refused.
- No model downloaded, nothing installed, no GPU used.

### Real Gemini check (2026-11-22)

`jarvis llm-check` against the real API passed:
- `key_source='Keychain'`: the key is read from the macOS Keychain, not `.env`.
- Text reply ok (3.2 s).
- Tool call ok (8.4 s): Gemini called `search_docs` in the expected format.

This was the first real-API run of the Gemini adapter (only mocks before). `.env` now has
`JARVIS_LLM_PROVIDER=gemini`.

## Session 8 (2026-11-22): Veritas finished

### Local model running
- Hardware: MacBook Air M4, 16 GB RAM, 36 GB free disk. Chosen from three proposals:
  **Qwen3.5 4B Q4_K_M** (2.74 GB, Apache-2.0, `unsloth/Qwen3.5-4B-GGUF`), over Phi-4-mini and
  Qwen3.5 2B. Runtime: `brew install llama.cpp` (1.0.0). GPU allowed now that Veritas is done.
- Model in `data/models/llm/` (gitignored), SHA-256 checked against Hugging Face.
- Start/stop with `jarvis local start|stop|status`: loopback only, Metal GPU (`--cpu` for
  CPU only), with an API key (see below). `.env` has `JARVIS_GENERAL_PROVIDER=local`, so
  general answers come from the local model while docs mode stays on Gemini.
- Qwen3.5 thinks by default: the provider now switches thinking off per request and strips
  any `<think>` text (commit 64e016f).
- `JARVIS_LLM_PROVIDER=local jarvis llm-check`: text reply ok (1.2 s), tool call skipped
  (text-only). A real general chat came back labelled `[Local model]` with no thinking text.
- Speed: ~18 tokens/s generation, ~52 tokens/s prompt, measured while nanoGPT trained on the
  CPU.

### Eval: docs and personal (evals/notes.jsonl)
- Docs questions run only on public eval notes (`evals/notes/`, marked `.public-eval-notes`);
  the eval refuses the personal notes folder, `data/`, symlinks into them, and unmarked
  folders. Checked for real: `--eval-notes data/notes` is refused.
- Results (2026-11-22): **Gemini 12/12, local 12/12** (docs 9/9 each, personal 3/3 stay local
  with zero model calls). Mean latency: Gemini 5.3 s, local 3.3 s. Every docs answer cited the
  right file, and both said "I couldn't find this" for the unanswerable question.
- One local answer was muddled but scored a hit (repeat-min: "allows ... less than 5 minutes,
  but such intervals are refused"). The questions are easy enough that both saturate; harder
  multi-passage questions would separate them.
- General set (evals/general.jsonl): local 12/12; Gemini 12/12 after re-running the 3
  questions that first hit 429 quota errors.

### Local server API key
- `jarvis local start` makes a random key on first use, saves it in the Keychain
  (`JARVIS_LOCAL_API_KEY`) and passes it to llama-server via `LLAMA_API_KEY`: never on the
  command line, printed, or in `.env`/git. LocalProvider sends it as a Bearer header.
- Checked for real: requests with no key or a wrong key get 401; `ps` shows no key; the key
  isn't in `.env`, the pid file or the log; `llm-check` and a general chat work with it.
- Tests no longer load the developer's real `.env`.

### Harder eval (evals/hard.jsonl, 7 docs + 5 general)
- New `expect_all` / `expect_none` checks, and `--delay` to pace free-tier providers.
- Local (Qwen3.5 4B): **11/12** (docs 6/7, general 5/5). The miss is real: on `snooze-3h` it
  answered "Yes, Jarvis will snooze that reminder" and then explained why it won't. It got
  the arithmetic (6+8 layers, 5 min = 300 s), the not-found trap, bat-and-ball and
  strawberry right.
- Gemini: **not measured yet**. The daily free-tier quota ran out (429 on every call, even
  13 s apart). Re-run after it resets (midnight Pacific, about 13:30 IST):
  `jarvis local start && jarvis eval --providers gemini,local --file evals/hard.jsonl --delay 13`

### nanoGPT on TinyStories
- `TinyStoriesV2-GPT4-valid.txt` (22.5 MB, CDLA-Sharing-1.0) in `nanogpt/data/raw/`.
- New `prepare --split-on "<|endoftext|>"` so the literal separator becomes the real
  end-of-text token (commit 5d64d91): 27,630 stories, 5.0M train / 0.56M val tokens, 40 s.
- Training: `small` preset (12.3M parameters), 5,000 steps, CPU, 4 threads: 38.7 min
  (~0.46 s/step, sharing the machine with the model download, llama-server and the evals).
- Validation loss 8.39 -> 3.78 (step 200) -> 2.65 (1,000) -> 2.10 (2,800) -> **1.92** (5,000),
  still falling at the end; train 1.73. The small train/val gap means it was only starting
  to memorise.
- Samples (`--prompt "Once upon a time"`): grammatical simple stories with names, dialogue and
  a moral, but the plot drifts (a character meets someone with her own name, "Lily was rude"
  after "Lily was polite"). Expected for 12M parameters and 5M tokens.

## Session 9 (2026-11-23): private notes stay local

### Fixes
- Reminders: "tonight at 10:30pm" used to be saved for 20:00 (the "tonight" default beat the
  given time) and left "at 8 PM to" in the text; "for tomorrow's tests" moved the date to
  tomorrow. Both fixed. Ctrl-D/Ctrl-C at a y/N prompt now means no instead of a traceback.
- Router: questions about *my* tests, exams, timetable, classes, lectures, quizzes or vivas go
  to docs by rule, so they don't depend on the Gemini classifier.

### `JARVIS_DOCS_PROVIDER=auto` (set in `.env`)
- `src/jarvis/rag/privacy.py`: notes are private unless front matter says `public: true`
  (checked on disk at question time; `private: true` wins; manifest for PDFs/pages; flagged
  sensitive text is private). Jarvis retrieves first; no passage under the cutoff -> "not
  found" with no model call; any private passage -> local model answers from those passages,
  cite-checked (one correction round, made-up [n] stripped, uncited -> "couldn't verify");
  all public -> Gemini agent with a public-only search tool (MCP search too). No silent
  fallback: local server down -> clear error. Private turns are never replayed to Gemini;
  the classifier uses the local model. `jarvis ask` uses the same gate.
- 20 tests in `tests/test_private_docs.py`, including a whole session proving the private
  note's text never appears in any Gemini call (prompts, tool results, history). Mutation
  check: disabling the gate fails 5 of them. 696 tests pass.

### Real run (Qwen3.5 4B on Metal, all notes private, nothing sent to Gemini)

| Question | Route | Result |
|---|---|---|
| When is my Machine Learning-II test? | docs (schedule rule) | Correct: Tue 24 Nov, 11:30-1:00 [1], 6 s |
| What tests do I have on Wednesday? | docs (rule) | Correct: BAD703 9:30, BCS714D 2:30, none 11:30 [2], 8 s |
| How many tests tomorrow, which subjects? | docs (rule) | Correct three subjects with codes; one slip ("scheduled for today"), 11 s |
| What is the code for Big Data Analytics? | general (local classifier) | **Wrong route**: generic answer about languages; no "my", so no rule |
| When is my Operating Systems test? | docs (rule) | Correct: "I couldn't find this", no guess, 4 s |
| Which resume project is my major project, and its course code? (two notes) | docs (classifier) | **Wrong**: `veritas-ai.md` not retrieved (not in top 8), so it invented "BAI703" with a real citation |
| Second try: course code of my Veritas AI major project + its resume bullets | docs (classifier) | Correct across two notes: BAI786 [3] + the three bullets [2] |

### Claim check and hybrid search (re-run 2026-11-23, same questions)
- `rag/claims.py`: codes, dates, times and numbers in a cited answer must appear in the cited
  passages (or the question / today's date); one correction round, then "I'm not sure".
  Local docs path and the Gemini agent. Computed numbers (sums) get "not sure" by design.
- `rag/hybrid.py`: vector + keyword search with rank fusion, at most 2 chunks per note.
- Re-run: ML-II, Wednesday, tomorrow, OS ("not found") all correct with no false "not sure".
  **The two-note question is now right:** "Veritas AI ... course code is BAI786" citing
  `veritas-ai.md` and `placement-and-resume.md`. BDA code still routes to general (no "my";
  close-match routing deferred as asked).

### Roamies ideas, rewritten from scratch (no code copied)
- **Reminder catch-up:** several reminders missed while the Mac slept -> one notification.
- **4 am turnover:** `clock.user_day`; "tomorrow" before 4 am is the day that just started;
  the docs model's live state says so; the morning summary uses the same helper.
- **Plain-language errors:** `jarvis/errors.py`: one line on screen, the full error in
  `data/errors.log` (0600, keys masked); Gemini daily quota vs per-minute limit told apart.
- **Context budget:** `rag/budget.py`: local requests fit half of `JARVIS_LOCAL_CTX` (8192):
  oldest history, then lowest-ranked passages, dropped first; the trace says so.
- 737 tests pass.

### tinygpt on the GPU (running)
- `--device mps` opt-in (CPU stays the default, no "auto", unavailable GPU = error);
  checkpoints hold CPU tensors; `prepare --tokenizer` reuses a tokenizer; uint16 ids.
- Data: first 450 MiB of TinyStoriesV2-GPT4-train (range request), cut to 575,852 stories.
- Run: small preset, batch 32, 20,000 steps, `out/tinystories-450m/`, checkpoint every 500.
  Measured 0.41 s/step on the M4 GPU, so about 2.3 h (my 45-90 min estimate was too low).
  Val loss 8.39 -> 2.84 by step 500. Resume with the same command plus `--resume`.

### Close-match routing
- `rag/subjects.py` learns subject names (Title Case phrases) and codes from the notes; a
  question with one of your codes, or a subject name plus a detail word (code, date, time,
  room...), routes to docs ("close-match"). Only with JARVIS_DOCS_PROVIDER=auto|local. If the
  notes don't answer, a labelled general answer is added.
- Real run: "What is the code for Big Data Analytics?" -> "BCS714D [2]" (local, timetable).
  "What is big data analytics?" stays general.

### Companion Phase 1 (`jarvis companion`)
- Hold Ctrl+Alt to talk from any app, tap Option+Command for a typed box, Esc stops speech.
  Orb bottom-right: idle/listening/thinking/speaking/error, ripples with mic and speech
  levels. Saves confirmed in a dialog. Run from Terminal (no py2app yet).
- Deps (optional `[companion]` extra): pyobjc-framework-Cocoa, pyobjc-framework-Quartz (13.0).
- Permissions for Terminal: **Input Monitoring** (first run; listen-only tap) and
  **Microphone** (first talk). Input Monitoring is not granted yet on this Mac.
- Tested: gestures, orb state, engine (fakes), speech rendering, CLI permission message (22
  tests); a real window smoke run (orb through all states, typed box submit). Not yet tried
  with the real key tap and microphone (needs your Input Monitoring OK).
- 764 tests pass.

### Voice choice and the orb restyle
- `JARVIS_VOICE` (default Daniel) for `jarvis voice` and `jarvis companion`; `jarvis voices`
  lists English voices by quality. On this Mac every voice is Compact, Eloquence or Classic:
  **no Enhanced or Premium voices are installed** (free from Apple, Manage Voices). Proposal
  for a local neural voice (Kokoro or Piper) given; nothing downloaded.
- Orb: glowing sphere with a soft halo, eased state changes (0.28 s), loudness-driven halo and
  ripples (kept inside the panel), `JARVIS_ORB_SIZE=default|small` (120 / 72 pt).
  Rendered offscreen for review; live window run at Small: click-through. 778 tests pass.
- tinygpt: the run was stopped when a session ended at ~step 9,400; resumed from the step
  9,000 checkpoint (val 1.61), detached with nohup so it survives the session.

## Session 10 (2026-11-23): Roamies-inspired features (ideas only, our own code)

1. **Explain mode** (`c3aec14`): "explain ..." / `jarvis explain`: exam-style steps, notes
   first (local, cited, checked), else the local model labelled; never Gemini. Real run: BDA
   timing explained from the timetable [2]; recursion from the local model.
2. **Visual answers** (`49fbaa1`): timeline / chart / to-do drawn with AppKit, a click-through
   panel above the orb, `jarvis show` -> PNG. Previews in docs/images (sample data); a preview
   of the real timetable is only in data/visuals/ (gitignored).
3. **First-run guide** (`1282c1c`): `jarvis guide` / bare `jarvis`. On this Mac: 8 of 8 ready.
4. **Screen explain** (`bc3c6b5`): opt-in, checks for a local vision model first (none loaded
   now: "unavailable", nothing captured), one screenshot, preview + confirm, local only.
- 826 tests pass. Not done: a local vision model (needs a download you approve).

## Session 11 (2026-11-23): resume-ready, no new features

- tinygpt finished: 20,000 steps, train 1.418 / val 1.437, 12.3M params, ~3.3 h on the M4 GPU;
  nanogpt/README.md rewritten with results, curve, samples and limits (`37176ef`).
- `jarvis eval` after the quota reset (reports in docs/eval-results/):
  notes Gemini 12/12, local 12/12; general Gemini 10 of 10 answered (2 not run: free daily quota after
  ~20 requests), local 12/12; hard local 11/12, Gemini not measured (quota).
- README is now one page (architecture diagram, run, private by default, commands, measured
  results); the full guide moved to docs/USAGE.md. docs/RESUME.md has three bullets using
  only measured numbers. 826 + 52 tests pass. llama-server stopped.
- 2026-11-26: Gemini hard set 9 of 9 answered correctly (reports 081050 + 082125); 3 hard and 2
  general questions still not completed (503 overload, timeouts, then the daily quota).

## Known limits

- The offline fake provider has no general knowledge, and without a classifier only explicit
  phrasing routes to docs.
- The test fixtures are synthetic student-style documents (a circular, a scholarship page, an
  internship PDF). They only exercise RAG and citations; replacing them with notes-style
  fixtures is optional cleanup.
- `evals/golden.jsonl` (committed for reference) still has 13 student-mode items; the runner
  uses `evals/general.jsonl` and `evals/notes.jsonl`.
- Gemini errors are cut off before the quota metric name, so per-minute and daily limits
  look the same.
- Gemini's free tier hits 429 quota errors on back-to-back eval runs.
- MCP in Claude Desktop hasn't been tested (it needs your Desktop config).
- The claim check covers codes, dates and numbers, not names or prose: a wrong subject *name*
  with a real citation would still pass.
- "What is the code for Big Data Analytics?" (no "my") is routed to general by the classifier.

## Next session

1. ~~You: `jarvis key set`, `JARVIS_LLM_PROVIDER=gemini` in `.env`, then `jarvis llm-check`.~~
   Done 2026-11-22: passed.
2. You: put notes in `data/notes/` (or set `JARVIS_NOTES_DIR`), then run `jarvis ingest`.
3. You: run `jarvis watch` in a terminal tab; allow Script Editor notifications if none show.
4. ~~Local model.~~ Done 2026-11-22 (Qwen3.5 4B), behind a Keychain API key.
   Next: the Gemini half of `evals/hard.jsonl` once the daily quota resets.
5. ~~Close-match routing.~~ Done 2026-11-23 (subject names and codes from the notes).
5a. You: allow Input Monitoring for Terminal, reopen it, run `jarvis companion`, hold Ctrl+Alt.
5b. tinygpt: sample from `out/tinystories-450m/ckpt.pt` when the run finishes; compare with
   the 22.5 MB run.
6. You: mark notes you're happy to send to Gemini with `public: true` front matter.
7. Optional: docs-mode eval items written against your real notes (replacing the stale
   `evals/golden.jsonl`), and notes-style test fixtures.
