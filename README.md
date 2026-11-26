# Jarvis: a private assistant over your own notes

Jarvis runs on a Mac. It answers questions from **your own notes, with citations**, keeps
reminders, notes and tasks locally, talks by voice, and has a small always-on-top companion
(hold Ctrl+Alt to talk). Private notes are answered by a **local model** (llama.cpp, Qwen3.5
4B); Gemini is used only for general questions and for notes you mark public.

Full guide: [docs/USAGE.md](docs/USAGE.md) · Privacy: [PRIVACY.md](PRIVACY.md) ·
Design: [docs/DESIGN.md](docs/DESIGN.md) · Status: [STATUS.md](STATUS.md) ·
Side project: [nanogpt/](nanogpt/README.md) (a small GPT trained from scratch)

## Architecture

```mermaid
flowchart LR
    Q[Question: chat, voice, companion] --> R{Router<br/>rules, then classifier}
    R -->|remind / note / task| P[Personal mode<br/>local, no LLM]
    R -->|my notes, my tests, subject names| D[Docs mode]
    R -->|explain ...| X[Explain mode<br/>notes first, local model]
    R -->|everything else| G[General mode]
    D --> S[Search on this Mac<br/>Chroma + MiniLM, vector + keyword]
    S -->|nothing close| NF[Not found<br/>no model called]
    S -->|any private passage| L[Local model<br/>llama.cpp, loopback, API key]
    S -->|all passages public| GM[Gemini agent<br/>public-only search tool]
    L --> C[Citation + claim check<br/>codes, dates, numbers must be in the cited note]
    GM --> C
    G --> L2[Local model or Gemini<br/>question only, never notes]
    P --> F[(data/: reminders, tasks,<br/>notes, index)]
```

## Run it

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e '.[dev,voice,companion,kokoro]'
source .venv/bin/activate
jarvis guide                    # what's ready, what's missing, the command that fixes it
jarvis ingest                   # index your notes folder (data/notes by default)
jarvis local start              # local model (llama.cpp) behind a Keychain API key
jarvis chat "When is my Machine Learning-II test?"
jarvis companion                # hold Ctrl+Alt to talk from any app; tap Option+Command to type
jarvis local stop
```

Python 3.11, macOS (Apple silicon). The local model, speech model and Kokoro voice are
downloaded only when you run their setup steps, which show the size and ask first.

## Private by default

- **Notes stay on the Mac** unless a note says `public: true` (`JARVIS_DOCS_PROVIDER=auto`).
  Any private passage means the local model answers; Gemini never sees it.
- **"Not found" is decided before any model call**, and there is **no silent fallback** to
  Gemini when the local model is down.
- **Personal mode never calls a model.** Saving a note, task or reminder asks first; ID
  numbers, card numbers and passwords are refused.
- **Keys live in the macOS Keychain** (never in `.env`, never printed). The local server
  requires its own random key and listens on 127.0.0.1 only.
- **Off by default:** screen explain (one screenshot, only on request, previewed and
  confirmed, local vision model only). There are no tools that open apps, run commands, or
  click or type in other apps.
- No accounts, telemetry or analytics. Details: [PRIVACY.md](PRIVACY.md).

## Commands

| Command | What it does |
|---|---|
| `jarvis guide` | Get-started checklist |
| `jarvis ingest` / `stats` | Index the notes folder / show what is indexed |
| `jarvis chat [question]` | Ask (routes to docs, general, personal or explain); `--trace` shows why |
| `jarvis ask QUESTION` | One cited answer from your notes |
| `jarvis explain TOPIC` | Short exam-style steps: your notes first, then the local model |
| `jarvis voice` / `companion` | Push-to-talk in the terminal / from any app with the orb |
| `jarvis due`, `daily`, `tasks`, `snooze`, `watch` | Reminders and tasks (local; `watch` notifies) |
| `jarvis memory` | List, delete or dedupe saved notes and tasks |
| `jarvis show timeline\|chart\|tasks` | Draw a visual to a PNG |
| `jarvis fetch URL` | Save one web page or PDF into the notes folder |
| `jarvis local start\|stop\|status` | The local model server |
| `jarvis key set\|status\|clear` | The Gemini key in the Keychain |
| `jarvis voices`, `voice-setup` | Spoken voice (macOS or Kokoro) / speech model download |
| `jarvis llm-check`, `eval` | Check a provider / compare providers on fixed questions |
| `jarvis screen-explain` | Opt-in screen explain (asks first) |
| `jarvis-mcp` | MCP server for desktop clients (search over your notes) |

## Results

Measured on a MacBook Air M4 (16 GB), 2026-11-23 (Gemini hard set: 2026-11-26). The raw reports are in [docs/eval-results/](docs/eval-results/).

**`jarvis eval`, Gemini (`gemini-3.5-flash`) vs the local model (Qwen3.5 4B Q4_K_M, 2.74 GB,
llama.cpp on Metal):**

| Question set | Gemini | Local |
|---|---|---|
| Notes: 9 docs questions on public eval notes + 3 personal checks | 12/12 | 12/12 |
| General: 12 general-knowledge questions | 10 of 10 answered correctly; 2 not run (free daily quota) | 12/12 |
| Hard: 7 multi-step docs + 5 reasoning questions | 9 of 9 answered correctly; 3 not run (Gemini 503 overload / timeouts, then the free daily quota) | 11/12 |

- Each set has 12 questions: `notes.jsonl` (15 lines) and `hard.jsonl` (14 lines) also hold
  3 and 2 `#` comment lines, which the loader skips.
- Not yet run on Gemini: 3 hard questions (`seconds-both`, `snooze-3h`, `bat-ball`) and 2
  general ones (`boiling`, `hindi-thanks`). Gemini's free tier returned 503 "high demand"
  errors and timeouts, then ran out of daily quota. Rerun command: `jarvis local start`, then
  `jarvis eval --providers gemini --file evals/hard.jsonl --delay 13` (and the same for
  `evals/general.jsonl`).
- The local model's one miss on the hard set is real: asked whether a reminder that went off
  3 hours ago gets snoozed, it said "yes" before explaining why not.
- Personal checks: routed to personal mode with **zero model calls** for both.
- Latency per answer in these runs: local 0.3-6.3 s; Gemini 1.5-67 s on answered questions (free tier, retries).

**Tests:** 826 (Jarvis) + 52 (tinygpt) passing; `ruff` clean.

**tinygpt** (from-scratch GPT, [details](nanogpt/README.md)): 12.3M parameters, trained 20,000
steps on 105M tokens of TinyStories on the M4 GPU (about 3.3 h); final train loss 1.418,
validation loss 1.437.

## Develop

```bash
pytest -q && ruff check . && ruff format --check .
```
