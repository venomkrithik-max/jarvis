# Jarvis design

_Rewritten 2026-11-18 after student mode was removed (plan step 2). Jarvis is a personal
assistant plus a "second brain" over the user's own files, with a small home-trained GPT to come
later._

## Goals and constraints

- **Local first.** The index, notes, reminders, memory and audio stay on the Mac. The only
  routine outbound call is the LLM provider (see PRIVACY.md).
- **CPU by default.** Embeddings (ONNX), speech-to-text (CTranslate2 int8) and nanoGPT run on
  the CPU. The GPU was reserved for Veritas training until 2026-11-22; the local model now
  uses Metal.
- **Answers from your files are cited**, and anything that isn't from them is labelled.
- **Tools can't reach out.** No sending, posting, paying or submitting; every write is confirmed.
- Tests first, ruff clean, one commit per step.

## 1. Modes and router

`route(question) -> Route(mode, reason, stage)`, decided in this order:

1. **Forced:** `--mode docs|general|personal`, or `/docs` / `/general` in chat.
2. **Personal rules:** action phrasing only ("remind me to", "add a task", "note that",
   "what are my tasks", "what did I note about"). A bare keyword isn't enough: "remember how
   recursion works" is general.
3. **Small talk:** goes to general.
4. **Docs rules:** a reference to the user's own files: "in/from/according to my notes",
   "my notes say", "what did I write about", "search my documents for", "do I have notes on".
5. **Follow-up** (within a session): a follow-up opener ("why", "what about", "explain
   that") or a short question leaning on "it/that/them" keeps the previous turn's mode.
6. **LLM classifier** (only with a real provider): it gets the question only and may answer
   `docs` or `general`. Anything invalid or failing falls through.
7. **Default:** general.

"Notes" is ambiguous on purpose. Saved notes (`data/memory.json`) are personal: list or search
them with "show my notes" or "what did I note about". The notes folder is docs: "what do my
notes say about", "in my notes".

| Mode | Tools exposed to the model | Grounding |
|---|---|---|
| docs | `search_docs`, `set_reminder` | Cited: nudges, ungrounded label, invalid-marker stripping |
| general | none | One LLM call. The answer starts with `GENERAL_LABEL`, and `[n]` markers are stripped |
| personal | none (handled in `personal.py`) | Local data, rendered locally; no LLM call |

**Fallback:** when docs mode returns `NOT_FOUND`, the reply says so and adds a labelled general
answer (`[docs -> general]`). An ungrounded docs answer is already labelled and is returned as
is. A general answer is never presented as cited.

The reply always shows its mode. `--trace` shows the router stage and reason.

## 2. Second brain (docs)

- **Folder:** `JARVIS_NOTES_DIR` (default `data/notes`, `~` expanded). It can be an existing
  vault.
- **Ingest:** `.md`, `.txt`, `.html`, `.pdf`, recursive. Anything hidden is skipped (dot-files,
  `.obsidian`, `.trash`, `.git`). Incremental by content hash; deleted files are pruned. The
  Chroma collection is `notes`.
- **Metadata:** title (first Markdown heading, HTML title, or PDF title), source path, page.
  An optional `manifest.json` at the folder root adds a URL and other provenance.
- **Retrieval:** MiniLM embeddings on the CPU, top-k with a distance cutoff
  (`JARVIS_MAX_DISTANCE`).
- **Agent:** bounded loop (`JARVIS_MAX_TURNS`). The live state is the date and time only.
  Tool results are untrusted text, and instructions inside them are ignored.
- **`jarvis fetch URL`:** SSRF-hardened single download into the notes folder, recorded in the
  manifest. CLI only, never a tool.

## 3. Personal memory

- **Reminders:** `data/reminders.json`.
- **Notes and tasks:** `data/memory.json`.
- Saved only on explicit phrasing, and always after a y/N confirmation.
- `find_sensitive()` refuses the whole save (no redacted copies) on every write path: tools,
  CLI and MCP.
- Personal mode never calls the LLM, and personal tools are never exposed over MCP.

## 4. Safety

- **Policy:** a pure `classify(name, effect, args)` returns safe / ask / block. READ is safe,
  LOCAL_WRITE asks.
- **Blocked:** unknown tools, EXTERNAL effects, names with submit/send/pay/... tokens, and
  delivery-style arguments (email, phone, webhook, url).
- `ToolRegistry` refuses EXTERNAL tools outright.
- **Confirmation:** CLI y/N, `--yes`, or a spoken "yes" in voice. Over MCP: elicitation with an
  HMAC-bound `request_state`, client approval, or deny.

## 5. Provider and keys

- `LLMProvider.chat(system, messages, tools)`.
- `FakeProvider` is the default for tests and offline use.
- Gemini over REST (httpx), with one retry on transient errors.
- **Keys:** the macOS Keychain (`jarvis key set|status|clear`), with an exported shell variable
  as an override. A key in `.env` is ignored with a warning. Keys are never logged or put into
  prompts.

## 6. Voice

- Push-to-talk with faster-whisper on the CPU (int8), and macOS `say`.
- Audio is held in memory only.
- `JARVIS_VOICE_VOCAB` is a decoding hint.

## 7. Plan (approved 2026-11-18; build order 7, 3, 4, 5, 6, 8)

1. ~~API key in the macOS Keychain, plus PRIVACY.md.~~ Done.
2. ~~Remove student mode; docs mode over a configurable notes folder.~~ Done.
3. ~~**Reminders that go off:** a `jarvis watch` loop sends a macOS notification when a
   reminder is due, plus a morning summary on the first chat of the day.~~ Done (`watch.py`,
   `morning.py`).
4. ~~**Repeating reminders and snooze:** "every weekday", "snooze 10 minutes".~~ Done
   (`repeat.py`, `snooze.py`).
5. ~~**Session-only chat history for follow-ups:** in memory only, never saved, never
   containing personal-mode data.~~ Done.
   - `Assistant.history`: the last 6 docs/general turns, at most 6,000 characters.
   - Personal turns and sensitive turns are skipped, and markers are stripped.
   - General calls see general turns only. `/new` clears the history.
6. ~~**Merge duplicate notes; voice speaks only prose:** lists, URLs and code are skipped.~~
   Done.
   - Merging: `near_duplicate()` in `memory.py` and `jarvis memory dedupe`.
   - Voice: `speakable()` in `voice.py`.
7. ~~**`nanogpt/`:** CPU-only tokenizer, dataset prep, a small GPT (10-30M params), a training
   loop with checkpoint/resume, `sample.py`, a smoke run and tests.~~ Done: `nanogpt/tinygpt`,
   in its own venv. No `NanoGPTProvider` yet.
8. ~~**Local open-model provider** (added 2026-11-18).~~ Done: `llm/local.py`,
   `JARVIS_GENERAL_PROVIDER`, `evals.py` + `evals/general.jsonl` + `jarvis eval`. Tested
   against fake servers first; model chosen 2026-11-22 (Qwen3.5 4B).
   - `LocalProvider` behind `LLMProvider`, selected with `JARVIS_LLM_PROVIDER=local` and a
     configurable model name. **Runtime: llama.cpp (`llama-server`)**, chosen 2026-11-18 (CPU
     only while Veritas trained; Metal GPU since 2026-11-22). It's reached through its
     OpenAI-compatible `/v1/chat/completions` API, so the code isn't tied to the runtime.
   - **No model download and no GPU use until Veritas training is finished** (finished
     2026-11-22). Until then it was built and tested against a fake local server only.
   - **Text answers first.** Small models are unreliable at tool calling, so Gemini keeps the
     agent (tools, tasks, memory). Config can send general-mode answers to the local model,
     and those replies are labelled `[Local model]`.
   - **On the user's go:** suggest 2-3 current small instruction-tuned open models (about
     1-3B parameters) with size, licence and RAM needs, and ask which one to download.
   - **Evals:** step 8 builds a small eval runner. The local model and Gemini answer the same
     questions so they can be compared.
   - **Privacy:** notes and memory never go to the local model unless the question is clearly
     about them. PRIVACY.md will say that local answers never leave the machine.

## Decisions

- No student profile. The agent's live state carries no personal data.
- A USN is still refused by the sensitive-data filter, because it's a personal ID.
- Personal tools stay off MCP.
- `psutil` is approved for laptop monitoring (not scheduled in the current plan).
- Private GitHub remote.
- Local model runtime for step 8: llama.cpp (chosen 2026-11-18). After Veritas finished
  (2026-11-22): Qwen3.5 4B Q4_K_M (Apache-2.0) on the Metal GPU, chosen over Phi-4-mini and
  Qwen3.5 2B. Thinking is switched off per request and `<think>` text is stripped.
- nanoGPT lives in `nanogpt/` with its own venv (torch 2.15, CPU only), kept out of Jarvis's
  environment (chosen 2026-11-18).

## Open questions

- Evals: docs items run on public eval notes only (`evals/notes/`), never personal notes,
  because the passages go to Gemini too. Both providers saturate the current 9 docs
  questions; harder multi-passage questions are the next step.
