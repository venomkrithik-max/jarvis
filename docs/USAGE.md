# Jarvis: full usage guide

The one-page overview is the [README](../README.md). This page has every command and setting.

## Overview

Jarvis runs on your Mac. It answers questions from **your own notes and documents, with
citations**, keeps reminders, notes and tasks locally, and can talk by voice. Search runs on a
local index (Chroma + CPU embeddings). The LLM is pluggable: an offline fake for tests, or
Gemini. Progress and plans are in [STATUS.md](../STATUS.md), the design in
[docs/DESIGN.md](DESIGN.md), and what leaves your machine in [PRIVACY.md](../PRIVACY.md).

Jarvis itself runs on the CPU (embeddings, speech-to-text). Only the optional local model
(llama.cpp) uses the GPU, and `-ngl 0` keeps that on the CPU too.

## Get started

```bash
jarvis guide      # (or just `jarvis`) checks the key, local model, notes, voice and companion
```

It lists each step as ready, missing or optional, and names the one command that fixes each
missing step. It only looks: nothing is downloaded, started or asked for, and keys are shown
as "set" or "not set", never their value.

## Setup

Requires Python 3.11+ (uses Homebrew's `python3.11`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # optional; settings only, the defaults work
```

## Your notes folder (second brain)

Put your files in `data/notes/` (gitignored), or point Jarvis at an existing folder such as an
Obsidian vault:

```bash
# in .env
JARVIS_NOTES_DIR=~/Documents/notes
```

- Supported: `.md`, `.txt`, `.html`/`.htm`, `.pdf`. Subfolders are fine. Scanned (image-only)
  PDFs are skipped with a warning.
- Hidden files and folders (`.obsidian`, `.trash`, `.git`, dot-files) are never indexed.
- A Markdown note's first heading becomes its title in citations.

```bash
jarvis ingest              # incremental: only new/changed files are re-embedded; deleted files are pruned
jarvis stats               # what is indexed
jarvis ask "What warmup did I use for the Veritas run?" --debug     # plain RAG, one shot
```

Optional: a `manifest.json` at the root of the notes folder records where a file came from, so
citations can show the real URL:

```json
{"files": {"papers/attention.pdf": {"url": "https://arxiv.org/abs/1706.03762",
                                    "title": "Attention Is All You Need"}}}
```

`jarvis fetch URL` saves one public web page or PDF into the notes folder (under `<host>/`) and
adds the manifest entry. It honours robots.txt, waits 3 s between requests to a host, and
refuses non-public targets (loopback, private, link-local/cloud-metadata, CGNAT, multicast). It
checks every DNS answer and every redirect hop, and re-checks the connected peer address.

## Chat

```bash
jarvis chat                    # interactive; quit (or Ctrl-D) to leave, /help for commands
jarvis chat "what do my notes say about attention heads?" --trace
jarvis chat --mode docs "warmup steps"       # skip the router: docs | general | personal
```

Every reply starts with its mode:

| Mode | When | What happens |
|---|---|---|
| `[personal]` | Action phrasing: "remind me to ...", "add a task ...", "note that ...", "what are my tasks", "what did I note about ..." | Handled on this machine, never sent to the LLM. Saves ask y/N first. |
| `[docs]` | You refer to your files: "in my notes", "what do my notes say", "what did I write about", "search my documents for", or `/docs ...`. Questions about your own tests, exams, timetable or classes ("when is my ML-II test?", "what tests do I have on Wednesday?") go here too. With Gemini, an LLM classifier also picks docs for other questions about your own material. | Cited answer from your notes folder. |
| `[general]` | Everything else ("remember how recursion works" counts as general) | Gemini answer labelled `[General answer, not from your documents]`, never cited. |

- **Nothing in your notes?** The reply says so and adds a labelled general answer, shown as
  `[docs -> general]`. A general answer is never presented as cited.
- **In chat:** `/docs <text>` searches your notes, and `/general <text>` asks for a general
  answer. Either command on its own re-asks your previous question.
- **Follow-ups:** within one `jarvis chat` or `jarvis voice` session, Jarvis remembers the
  last few docs/general exchanges. "Why?", "what about the late fee?" or "explain that"
  continue in the same mode, and `/new` forgets the conversation.
  - The history lives in memory only: never written to disk, gone when you quit. One-shot
    `jarvis chat "…"` calls always start fresh.
  - Personal-mode turns (reminders, notes, tasks) are never kept, and neither is anything the
    sensitive-data filter flags.
  - General answers only see earlier general turns, so nothing from your notes reaches a
    general call.
- **"Notes" has two meanings:** saved notes from "note that ..." (personal mode, stored in
  `data/memory.json`), and your notes folder (docs mode). "Show my notes" lists the saved
  ones; "what do my notes say about X" searches the folder.

### How docs mode answers

- The agent runs a bounded tool loop (`JARVIS_MAX_TURNS`, default 8) with two tools:
  `search_docs` and `set_reminder`.
- Before every model call it adds today's date and time. That's the only live state: no profile
  or personal data.
- A final answer must cite sources that were actually retrieved. An uncited answer gets one
  nudge, then "couldn't verify" with the retrieved sources listed.
- Citation numbers that match nothing are stripped and flagged.

**Safety:** each tool call is classified `safe` (read-only), `ask` (local write, needs your y/N)
or `block` (unknown tools, anything that sounds like submit/send/pay, delivery-style arguments).
Tools with external effects can't even be registered. Jarvis never sends anything anywhere.

## Reminders, notes and tasks

```bash
jarvis chat "remind me to call home tomorrow at 6pm"   # asks y/N before saving (or --yes)
jarvis chat "note that the lab exam is in room 204"
jarvis chat "add a task: finish the DBMS record by friday"
jarvis chat "remind me to stretch every weekday at 9am"   # repeating reminder
jarvis chat "snooze 15 minutes"                          # right after a reminder went off
jarvis due                 # reminders due in the next 7 days + overdue   (--all, --within N)
jarvis due --done ID       # done (a repeating one moves to its next time); --stop ID ends a series
jarvis snooze 10m          # or: 1 hour, until 6pm, tonight, tomorrow; --id ID for a specific one
jarvis daily               # today's tasks, due reminders, one-line summary (local, no LLM)
jarvis tasks               # open tasks (--done ID, --all)
jarvis memory list         # notes and tasks (--kind note|task); memory delete ID; memory clear
jarvis memory dedupe       # merge duplicate notes/tasks already saved (shows them, asks y/N)
```

### Notifications and the morning summary

```bash
jarvis watch               # macOS notification when a reminder is due; Ctrl-C to stop (--once: check and exit)
```

- `jarvis watch` sleeps until the next reminder is due (it checks at least once a minute).
  Each reminder pops up once, and a restarted watcher doesn't repeat it.
- A reminder that came due while nothing was watching shows on the next check, with the time
  it was due. **Several** missed ones (the Mac was asleep) come back as one catch-up
  notification ("5 missed reminders: ...; +2 more"), and the terminal lists each. Only one
  watcher can run at a time.
- Notifications come from macOS's `osascript`. If none appear, allow notifications for
  Script Editor in System Settings > Notifications.
- The first `jarvis chat` or `jarvis voice` of the day starts with the `jarvis daily` summary.
  The day turns over at 4 am. It's local (no LLM); turn it off with
  `JARVIS_MORNING_SUMMARY=0`.
- **4 am turnover:** before 4 am, "tomorrow" in a reminder means the calendar day that has
  just started ("remind me tomorrow at 8" at 00:40 is 8:00 the same morning), and docs answers
  are told the same.
- **Errors** show as one plain line saying what happened and what to do (for Gemini, whether
  the daily quota or the per-minute limit was hit). The full error goes to `data/errors.log`.

- **Repeats:** "daily", "every other day", "every 3 days", "every weekday", "weekends",
  "weekly", "monthly", "every mon, wed and fri", "every 2 hours", "every 30 minutes"
  (5 minutes minimum). A repeating reminder moves to its next time after it goes off, and
  times missed while the Mac slept are skipped, not piled up. With no time given, it starts
  at 9:00, or one interval from now for hourly/minute repeats.
- **Snooze:** with no id, snooze picks the reminder that went off last (within 2 hours).
  Snoozing a repeating reminder moves only that occurrence, and snooze never moves a reminder
  that hasn't gone off to an earlier time. In chat it asks y/N like any other save.
- Notes and tasks live in `data/memory.json`, and are saved only when you ask.
- **Duplicates are merged.**
  - Saving the same note again does nothing ("Already noted").
  - The same note in slightly different words updates the existing one to the newest wording,
    keeping its id.
  - Different numbers ("room 204" vs "room 206") or an added "not" keep them separate.
- Jarvis refuses to save Aadhaar, PAN or USN numbers, card or bank account numbers, IFSC,
  passwords, PINs, OTPs, CVVs, API keys or other long digit runs, and says why.
- Personal mode never calls the LLM, and personal tools are not exposed over MCP.

### Voice

```bash
pip install -e '.[voice]'      # faster-whisper, sounddevice (into .venv)
jarvis voice-setup             # downloads the speech model (base.en, about 145 MB); asks first
jarvis voice                   # Enter = start recording, Enter = stop; say or type "quit"
```

- Speech-to-text runs on the CPU (`device="cpu"`, int8). The GPU is never used.
- Replies are printed and spoken with macOS `say`. Only the prose is spoken: lists ("3 items
  are on screen"), URLs, code and tables are left for the screen.
- Saves are confirmed by voice: "yes" confirms, anything else counts as no.
- Audio stays in memory and is never saved or sent. Only the transcript can reach Gemini, and
  only in docs or general mode.
- Words Whisper mishears (names, project words) can go in `JARVIS_VOICE_VOCAB`, for example
  `Jarvis, Veritas, nanoGPT.`. It's only a decoding hint for the local model.
- Microphone permission: macOS asks the app you run Jarvis from (Terminal, iTerm or VS Code).
  If it reports silence, go to System Settings > Privacy & Security > Microphone, turn that app
  on, and restart it.

### Spoken voice

`JARVIS_VOICE` in `.env` picks the macOS voice for `jarvis voice` and `jarvis companion`
(default **Daniel**, English UK). `jarvis voices` lists the English voices on this Mac, best
quality first (Premium, Enhanced, Compact, Eloquence, Classic). Enhanced and Premium voices
are free downloads from Apple: System Settings > Accessibility > Spoken Content > System voice
> Manage Voices. Use the full name to pick one locale, e.g. `JARVIS_VOICE="Eddy (English
(UK))"`. An unknown name falls back to the macOS default with a warning. All voices run on
this Mac; Jarvis has no cloud voice.

**Switching engines.** `JARVIS_VOICE_ENGINE` picks who speaks:

```bash
pip install -e '.[kokoro]'          # kokoro-onnx (its phonemizer/espeak-ng are GPL-3.0)
jarvis voice-setup --kokoro         # asks first: 120.6 MB from GitHub kokoro-onnx, checksums pinned
# in .env:
#   JARVIS_VOICE_ENGINE=kokoro      # Kokoro-82M neural voice (Apache-2.0 weights), on the CPU
#   JARVIS_KOKORO_VOICE=bm_george   # British male; also bm_daniel, bm_lewis, bf_emma...
#   JARVIS_VOICE_ENGINE=macos       # back to `say` with JARVIS_VOICE (the default)
jarvis voices --compare "Your Machine Learning two test is on Tuesday at eleven thirty."
```

If Kokoro can't run (not installed, files missing or changed, an error mid-sentence), Jarvis
says why once and uses the macOS voice. It never falls back to anything online. Kokoro renders
into memory; no audio file is written.

### Companion (macOS, Phase 1): talk from any app

```bash
pip install -e '.[companion]'   # PyObjC (Cocoa + Quartz), plus the voice packages
jarvis companion                # Ctrl-C in this terminal to quit; --no-speak, --trace
```

- **Hold Ctrl+Alt** (alone) to talk, let go to send. Any other key while holding cancels, so
  your Ctrl+Alt shortcuts still work. **Tap Option+Command** for a small typed box (Enter
  sends, Esc closes). **Esc** stops Jarvis speaking.
- A glowing sphere with a soft halo sits bottom-right, always on top. Clicks pass through it
  and it never takes focus. It eases between states: soft grey when idle, blue while
  listening, a gentle amber pulse while thinking, green while speaking, red briefly on an
  error. While you or Jarvis speak, the halo swells and ripples travel further the louder the
  voice. `JARVIS_ORB_SIZE=small` makes it 72 points instead of 120.
- Replies print in the terminal and are spoken. Saves ask in a dialog (Save / Don't save).
- Same rules as `jarvis chat`: private notes stay on this Mac, nothing is remembered unless
  you confirm it, no silent switch to Gemini. It never clicks or types in other apps.
- **macOS permissions** (for the app you run it from, e.g. Terminal):
  - **Input Monitoring**, on the first `jarvis companion`: macOS adds Terminal to the list;
    turn it on in System Settings > Privacy & Security > Input Monitoring, quit and reopen
    Terminal, run it again. The listener is listen-only: it sees modifier keys and "a key went
    down" (and whether it was Esc), never which character.
  - **Microphone**, the first time you hold Ctrl+Alt (already on if `jarvis voice` worked).

### Explain anything

```bash
jarvis explain recursion
jarvis explain my Big Data Analytics test timing
```

Or say or type "explain ..." in `jarvis chat`, `jarvis voice` or the companion ("explain this"
means the last thing you talked about). Jarvis answers in short exam-style steps: a one-line
summary, 3 to 6 numbered steps, then "Key point:". **Your notes first**, searched on this Mac
and answered by the local model with citations (cite- and claim-checked). If your notes don't
cover it, the local model explains from general knowledge, labelled as such, with no notes
sent. It never uses Gemini; without a local model it says so.

### Visual answers

After an answer, the companion can show a small panel above the orb (clicks pass through it;
it hides after 25 s, on a new question or Esc): a **timeline** when you ask about your
schedule and the answer cites a note with dated slots (like an exam timetable), a **chart**
when the answer or the cited note lists several numbers, and a **to-do list** when you ask
about your tasks. Drawn with Jarvis's own code; the data never leaves the Mac.

```bash
jarvis show timeline improvement-test-timetable.md    # -> data/visuals/timeline.png
jarvis show chart "train loss: 1.73" "val loss: 1.92"
jarvis show tasks
```

| Timeline | Chart | To-do |
|---|---|---|
| ![timeline](images/visual-timeline.png) | ![chart](images/visual-chart.png) | ![to-do](images/visual-list.png) |

(Previews use sample data.) `JARVIS_VISUALS=0` turns the panel off. The orb's states:
![orb states](images/orb-states.png)

### Screen explain (opt-in, off by default)

With `JARVIS_SCREEN_EXPLAIN=1`, tap **Control+Option+Command** in the companion (or run
`jarvis screen-explain`, which waits 3 s so you can switch windows). Jarvis checks that the
**local** model can see images (llama-server started with a vision model and its `--mmproj`
file); if not, it says screen explain is unavailable and captures nothing. Otherwise it takes
**one** screenshot of the main display, shows it to you, and sends it to the local model only
if you press "Send to local model" (Cancel is the default). The file is deleted at once,
nothing is saved, nothing goes to Gemini, and there is no background capture. macOS asks for
Screen Recording permission the first time.

### What's off by default

| Feature | Default | Turn on |
|---|---|---|
| Screen explain (sees your screen) | **off** | `JARVIS_SCREEN_EXPLAIN=1`; still asks before each send |
| Sending private notes to Gemini | **never** with `JARVIS_DOCS_PROVIDER=auto` | mark a note `public: true` |
| Saving notes, tasks, reminders | asks y/N (a dialog in the companion) | each time |
| Opening apps, running commands, clicking or typing in other apps | **not available** | (no such tools) |
| Companion key listener | only while `jarvis companion` runs; listen-only | Input Monitoring permission |
| Visual panel | on (local drawing only) | `JARVIS_VISUALS=0` to hide |
| Kokoro voice | off (macOS voice) | `JARVIS_VOICE_ENGINE=kokoro` |

## LLM provider: Gemini

The default provider is `fake`, an offline heuristic used for tests and CI. To use Google Gemini:

```bash
jarvis key set                 # paste your key from aistudio.google.com (hidden); saved in the macOS Keychain
# in .env:
#   JARVIS_LLM_PROVIDER=gemini
#   JARVIS_GEMINI_MODEL=gemini-3.5-flash   # optional; model names change, override freely
jarvis llm-check               # shows where the key came from, then a text reply + one tool call
```

- The adapter calls the Gemini REST API directly (`llm/gemini.py`, httpx, no SDK).
- **The key lives in the macOS Keychain** (`jarvis key set | status | clear`). It is never read
  from `.env`: a key left there is ignored with a warning. An exported `GEMINI_API_KEY` in your
  shell overrides the Keychain. The key travels in a request header, never the URL, and never
  appears in logs, reprs or error messages.
- Tool schemas are trimmed to what Gemini accepts. Jarvis still validates every argument
  against the full schema itself.
- The model's raw reply parts are sent back unchanged on the next call. This keeps Gemini's
  "thought signatures" intact; newer models reject tool-calling turns without them.
- Transient errors (429/5xx/network) get one retry. Anything else becomes one plain message,
  such as a bad key, an unknown model name or a blocked prompt.

## Local model (llama.cpp)

Jarvis can send general-mode answers to an open model running on your Mac through llama.cpp's
`llama-server`. Docs questions over private notes can go to it too (see
"Private notes stay local" below). Small models are unreliable at tool calling,
so the local provider is text-only.

### Start and stop

```bash
jarvis local start      # llama-server on 127.0.0.1:8080, Metal GPU, API key required
jarvis local start --cpu   # CPU only (-ngl 0)
jarvis local status     # running? key enforced?
jarvis local stop       # stop it when you're done
```

- **API key:** the first `jarvis local start` makes a random key and saves it in the macOS
  Keychain (`JARVIS_LOCAL_API_KEY`, service `jarvis`). llama-server gets it through its
  `LLAMA_API_KEY` environment variable, so it's never on the command line, printed, or in
  `.env` or git. Jarvis reads the same Keychain item for each request. After starting, Jarvis
  checks that a request without the key is refused (401) and stops the server if it isn't.
  This keeps other programs and web pages in your browser from using the server.
- Stop only kills the server Jarvis started (pid in `data/llama-server.pid`). The log is
  `data/llama-server.log`.
- The model is Qwen3.5 4B Q4_K_M (2.74 GB, Apache-2.0) in `data/models/llm/` (gitignored);
  `JARVIS_LOCAL_GGUF` points at another GGUF. Install the runtime with `brew install
  llama.cpp`. Jarvis never downloads models itself.

```bash
# in .env:
#   JARVIS_LLM_PROVIDER=gemini          # docs mode (tools) stays on Gemini
#   JARVIS_GENERAL_PROVIDER=local       # general answers from the local model
#   JARVIS_LOCAL_URL=http://127.0.0.1:8080/v1   # default
#   JARVIS_LOCAL_MODEL=qwen3.5-4b       # informational; the server uses what it loaded
JARVIS_LLM_PROVIDER=local jarvis llm-check   # text check against the local server
```

- Local answers are labelled `[general] [Local model] [General answer, not from your
  documents]`.
- The local model gets the question and earlier general turns only, never notes or memory.
- Thinking models (Qwen3.5) have thinking switched off per request, and any `<think>` text
  that still comes back is removed before the answer is shown.
- **Jarvis refuses a `JARVIS_LOCAL_URL` that isn't on this machine** (localhost, 127.0.0.1 or
  ::1) and ignores proxy settings, so local answers never leave the Mac.
- `JARVIS_LLM_PROVIDER=local` also works for general and personal mode. Docs mode then stops
  with a clear "text-only" error.

### Private notes stay local (`JARVIS_DOCS_PROVIDER=auto`)

```bash
# in .env:
#   JARVIS_DOCS_PROVIDER=auto     # gemini (default, as before) | local | auto
```

With `auto`, Jarvis searches your notes on this Mac **before** any model call and decides who
may read the passages it found:

- **Notes are private by default.** A note is public only with front matter like this (checked
  on disk at question time, so removing it takes effect without re-indexing; `private: true`
  always wins; PDFs and saved pages opt in with `"public": true` in `manifest.json`):

  ```markdown
  ---
  public: true
  ---
  ```
- **Any private passage** (or one the sensitive-data filter flags) means the **local model**
  answers, from exactly those passages, labelled `[docs] [Local model]`. It cites [n] like the
  agent does, and the citations are checked: one correction round, then made-up numbers are
  removed and flagged; an answer with no valid citation isn't stated as fact.
- **Claim check:** every code, date, time and number in a docs answer must appear in the
  passage it cites (the question and today's date count too). If not, Jarvis gets one
  correction round, then says "I'm not sure: my answer mentioned BAI703, but the notes I cited
  don't say that". A number the model *worked out* (a sum) isn't in any note, so it gets "not
  sure" too.
- **Search** is vector plus keyword (a two-word phrase from the question, like "major
  project", finds the note whose title says it), at most two chunks per note, so a question
  that needs two notes sees both.
- **Context budget:** each request to the local model is fitted to half its window
  (`JARVIS_LOCAL_CTX`, default 8192, the same `-c` that `jarvis local start` uses): the oldest
  chat turns go first, then the lowest-ranked passages. `--trace` says what was dropped.
- **Only when every passage is public** may Gemini answer, and its `search_docs` tool then
  returns public passages only (so do MCP clients' searches).
- **"Not found" needs no model:** if no passage is close enough, Jarvis says so itself.
  Private-path answers never add a guessed general answer.
- **No silent fallback:** if the local server isn't running, Jarvis says
  `jarvis local start` and stops. It never sends private notes to Gemini instead.
- Earlier answers built from private notes are never replayed to Gemini as chat history, and
  the router's classifier uses the local model too (when `JARVIS_GENERAL_PROVIDER=local`).
- `--trace` shows the decision, e.g. `Docs: answered by the local model from 5 passages Jarvis
  retrieved (private passages from timetable.md); 1 model call(s), nothing sent to Gemini`.
  `jarvis ask --debug` marks each retrieved passage public or private.
- `JARVIS_DOCS_PROVIDER=local` answers every docs question locally. Docs answers on the local
  path can't set reminders (use personal mode: "remind me ...").

### Compare models (`jarvis eval`)

```bash
jarvis eval --providers gemini,local      # same 12 general questions to each, side by side
```

- The questions are in `evals/general.jsonl`. Each one has expected phrases, matched as
  whole words.
- Answers go through the same general path as chat: no tools, no notes, only the question.
- It prints hit/miss and seconds per question per provider, plus totals. `!` marks an answer
  that broke the general-mode rule (no label, or a citation marker).
- The full report goes to `evals/results/eval-*.json` (gitignored).
- A provider that can't be built (no Gemini key, say) is skipped, and per-question errors
  (server not running) show as `ERR`.

Docs and personal mode:

```bash
jarvis eval --providers gemini,local --file evals/notes.jsonl   # 9 docs + 3 personal
```

- **Docs questions run only on public eval notes** (`evals/notes/`: facts about Jarvis and
  tinygpt), indexed into a temporary index that's deleted afterwards. The eval refuses a folder
  that overlaps your notes folder or `data/`, or that lacks the `.public-eval-notes` marker,
  because the passages go to every provider, Gemini included. Your own notes are never used.
- Each provider gets the same retrieved passages in the prompt (no tools), so the text-only
  local model can answer too. A hit needs the expected fact plus a citation of the expected
  file; the not-found question needs "I couldn't find this". `!` marks an uncited answer or a
  made-up `[n]`.
- **Personal questions are checks, not a comparison:** personal mode never calls a model, so
  `local` means the question routed to personal mode and the provider got zero calls. They run
  on a throwaway data folder with saves refused.

## MCP server

`jarvis-mcp` serves the docs tools over MCP (stdio), using the same code as the agent:
`search_docs` and `set_reminder`. Every result includes `citations` (`n`, `title`, `url`,
`source`, `page`). Bad input, "nothing relevant found" and tool failures come back as MCP errors
with a plain message.

```bash
jarvis ingest              # the server reads the same index
jarvis-mcp                 # speaks MCP on stdin/stdout; logs go to stderr
```

To poke at it by hand, use the MCP Inspector (needs Node.js):
`npx @modelcontextprotocol/inspector /ABSOLUTE/PATH/TO/jarvis/.venv/bin/jarvis-mcp`.

**Confirmation for `set_reminder`.** It's the only MCP tool that writes anything, and only to
`data/reminders.json`. Set `JARVIS_MCP_CONFIRM` in the server's environment:

| value | behaviour |
|---|---|
| `elicit` (default) | Jarvis asks you through the MCP client (elicitation) before saving. Clients that can't show such prompts get a clear error instead; a prompt left unanswered for 120 s counts as "not confirmed". |
| `client` | Rely on the MCP client's own tool-approval prompt. |
| `deny` | `set_reminder` is never run over MCP. |

Search results returned over MCP go to the MCP client and its model provider (see PRIVACY.md).
`jarvis fetch` is deliberately not exposed over MCP.

### Claude Desktop

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (merge it into any
existing `mcpServers`). Replace `/ABSOLUTE/PATH/TO/jarvis` with the output of `pwd` in the
repo, then restart Claude Desktop. Use absolute paths: Desktop doesn't start the server from the
repo folder.

```json
{
  "mcpServers": {
    "jarvis": {
      "command": "/ABSOLUTE/PATH/TO/jarvis/.venv/bin/jarvis-mcp",
      "env": {
        "JARVIS_DATA_DIR": "/ABSOLUTE/PATH/TO/jarvis/data",
        "JARVIS_MCP_CONFIRM": "elicit"
      }
    }
  }
}
```

If `set_reminder` reports that the client can't show confirmation prompts, switch
`JARVIS_MCP_CONFIRM` to `client`. Desktop's own approval prompt then guards the call.

## Develop

```bash
pytest                     # fast suite (offline hash embedder)
pytest -m slow             # real MiniLM ONNX model on CPU (~80 MB download on first run)
pytest -m live             # real Gemini API (key from the Keychain or shell; uses quota)
ruff check . && ruff format --check .
```

## Layout

```
src/jarvis/
  config.py          settings from env/.env (secrets in .env are ignored)
  keychain.py        API key in the macOS Keychain (`jarvis key`)
  clock.py           injectable clocks (IST)
  prompts.py         system prompts + canned replies
  ingest/            loaders (md/txt/html/pdf), chunker, manifest, pipeline, SSRF-safe fetch
  rag/               embeddings (MiniLM ONNX CPU | hash), Chroma store, citations, cited answering
  llm/               provider interface (tool calling), Gemini (REST), local llama.cpp (text), FakeProvider
  evals.py           `jarvis eval`: same general questions to each provider, scored side by side
  tools/             create_tools(): search_docs, set_reminder; memory tools (personal only)
  agent/             loop (turn cap, live state, citation enforcement), shared executor, safety policy
  mcp_server.py      MCP adapter over the docs tools + `jarvis-mcp` stdio entry point
  router.py          docs / general / personal routing (rules, optional LLM classifier)
  assistant.py       routes a question, runs the mode, labels the reply, docs -> general fallback
  personal.py        local reminders/notes/tasks (no LLM); when.py: local date parsing
  repeat.py          repeat rules and next occurrence; snooze.py: snooze times
  memory.py          data/memory.json store; sensitive.py: refuse IDs/cards/passwords
  daily.py           `jarvis daily`; morning.py: first-chat-of-the-day summary
  watch.py           `jarvis watch`: macOS notifications for due reminders
  voice.py           push-to-talk (faster-whisper CPU + say)
  cli.py             `jarvis` command
tests/               pytest suite + synthetic fixture documents (not real data)
evals/general.jsonl  eval questions (results in evals/results/, gitignored)
nanogpt/           tinygpt: small GPT trained on the CPU (own venv; see nanogpt/README.md)
data/                notes (default), Chroma index, reminders, memory, models (all gitignored)
```
