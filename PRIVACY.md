# Privacy

Jarvis is a personal tool that runs on your Mac. It has no server, no account, no analytics and
no telemetry (Chroma's own telemetry is switched off in code). This page lists everything that
can leave the machine, and everything Jarvis keeps on disk.

_Last checked against the code: 2026-11-23 (JARVIS_DOCS_PROVIDER=auto: private notes answered locally). Update this file whenever a change adds or
removes an outbound path._

## What leaves your Mac

### 1. Google Gemini (only when `JARVIS_LLM_PROVIDER=gemini`)

The one routine outbound channel. With the default `fake` provider, nothing is sent anywhere.

**With `JARVIS_DOCS_PROVIDER=auto` (or `local`), passages from private notes never go to
Gemini.** Notes are private unless their front matter says `public: true` (or `manifest.json`
does, for PDFs and saved pages); passages the sensitive-data filter flags count as private too.
Jarvis retrieves passages on this Mac first: any private passage means the local model answers;
Gemini answers only when every passage is public, and its search tool can only return public
passages. If the local model isn't running, Jarvis stops; it never falls back to Gemini. The
table below describes the default `JARVIS_DOCS_PROVIDER=gemini`, and the public-only case of
`auto`.

| What you're doing | What is sent to Google |
|---|---|
| Questions about your notes (docs mode, `jarvis ask`; this includes questions about your own tests, exams, timetable or classes) | Your question; a system prompt with today's date and time (IST); the passages from your notes folder retrieved for the question (text, title, file path, URL, page); tool calls and their results ("reminder saved"); in `jarvis chat`/`voice`, the last few docs and general questions and answers from the same session |
| General questions (`--mode general`, `/general`, or the fallback after a docs miss) | The question, today's date and, in `jarvis chat`/`voice`, the last few *general* questions and answers from the same session. No notes, no memory |
| The router, for a question its rules can't place | The question text only |
| Personal mode (reminders, notes, tasks, `jarvis daily`) | **Nothing.** Personal mode never calls the LLM |
| Voice (`jarvis voice`, `jarvis companion`) | The transcript of what you said, under the same rules as typed text. Audio never leaves the Mac |

- The API key goes in the `x-goog-api-key` request header over HTTPS. It is never put in a URL,
  log, prompt or error message.
- Google's Gemini API terms decide how prompts are used. Free-tier prompts may be used to
  improve Google's products; check the current terms before sending anything you'd mind.
- Only the passages retrieved for a question are sent, never the whole notes folder. Keep
  anything you'd never send out of the notes folder, or leave Jarvis on the `fake` provider.

### Local model (`JARVIS_GENERAL_PROVIDER=local` or `JARVIS_LLM_PROVIDER=local`)

**Nothing leaves your Mac.** The local model runs in llama.cpp's server on this machine:

- Jarvis only accepts a server address on this computer (localhost, 127.0.0.1 or ::1), and
  it ignores proxy settings for that connection.
- `jarvis local start` runs the server with a random API key kept in the Keychain
  (`JARVIS_LOCAL_API_KEY`), passed by environment variable (never on the command line, never
  printed, never in `.env`). Requests without it are refused, so other programs and web pages
  can't use the model.
- It gets the same text a general Gemini call would: the question, today's date and earlier
  general turns from the session. Never notes or memory.
- With `JARVIS_DOCS_PROVIDER=auto|local` it also answers docs questions over private notes:
  it gets the question, today's date, the passages Jarvis retrieved (text, title, file path)
  and earlier docs turns from the session. With `gemini` (the default), docs questions go to
  the main provider. The local provider is text-only and refuses tools.
- `jarvis eval` sends its fixed question set to every provider you name, and only that:
  `evals/general.jsonl`, or `evals/notes.jsonl` with passages from the **public** eval notes
  in `evals/notes/`. It refuses to use your notes folder or anything under `data/` for this,
  because those passages would go to Gemini too. Personal eval questions never reach any
  model.

### Screen explain (off by default)

`JARVIS_SCREEN_EXPLAIN=1` allows it; nothing happens otherwise. Only when you tap
Control+Option+Command in the companion (or run `jarvis screen-explain`), Jarvis first checks
that the **local** model can see images (no vision model: nothing is captured), then takes
**one** screenshot of the main display into a private temp folder, reads it into memory and
deletes the file, shows you that exact image and sends it **only if you confirm**, and only to
the local model on this Mac. It is never sent to Gemini, never saved, never captured in the
background. macOS asks for Screen Recording permission the first time.

### 2. Downloads (one time, or when you run a command)

| When | From | What |
|---|---|---|
| First use of the MiniLM embedder | `chroma-onnx-models.s3.amazonaws.com` | The ~80 MB embedding model, cached in `~/.cache/chroma/onnx_models/` |
| `jarvis voice-setup` (asks first) | Hugging Face (`Systran/faster-whisper-*`) | The speech model, saved in `data/models/` |
| A local model (only when you choose and download one) | Hugging Face (`unsloth/Qwen3.5-4B-GGUF`, chosen 2026-11-22), saved in `data/models/llm/` | Jarvis never downloads models itself |
| `brew install llama.cpp` | Homebrew | The llama.cpp runtime |
| `jarvis voice-setup --kokoro` (asks first) | GitHub (`thewh1teagle/kokoro-onnx`, release `model-files-v1.0`) | The Kokoro voice (120.6 MB), saved in `data/models/kokoro/`, checked against pinned SHA-256s |
| `jarvis fetch URL` (you run it) | The URL you give, plus its `robots.txt` | One page or file, saved in your notes folder under `<host>/`. Private and local addresses are refused |
| `pip install` | PyPI | Packages |

These requests send what any download sends (your IP address, a user agent). No personal data
goes with them.

### 3. MCP clients (only if you connect one)

`jarvis-mcp` talks to a local client (such as Claude Desktop) over stdio. The tool results it
returns (passages from your notes, with citations) go to that client, and from there to the
client's own model provider under that provider's terms. With `JARVIS_DOCS_PROVIDER=auto` or
`local`, its search returns public passages only. Personal tools (memory, tasks,
notes) are not exposed over MCP.

### Things that never leave

- Notes, tasks and reminders (`data/memory.json`, `data/reminders.json`)
- Audio from the microphone (kept in memory for one turn, never written to disk)
- Keys: `jarvis companion`'s listener is listen-only and sees only modifier keys and "a key
  went down" (plus Esc), never characters; nothing about keys is stored
- Jarvis's spoken replies in `jarvis companion`: `say` renders the reply to a WAV in a
  private temp folder, which is read into memory and deleted at once (it holds only the reply
  already on screen)
- Reminder notifications and the morning summary: shown locally by macOS, no LLM involved
- Your notes folder, except the passages retrieved for a question sent to Gemini (or to an
  MCP client). With `JARVIS_DOCS_PROVIDER=auto|local`, only passages from notes marked
  `public: true` can ever be sent
- The search index (`data/chroma/`)
- The API key, except in the request header to Google

No tool can send, post, email or submit anything. Tools marked as external can't be
registered, and names or arguments that look like delivery (email, phone, webhook, URL) are
blocked.

## Your API key

- Stored in the **macOS Keychain** (login keychain, service `jarvis`, account
  `GEMINI_API_KEY`) with `jarvis key set`. It's encrypted and unlocked with your Mac login.
- Saved through `/usr/bin/security` with the key passed on stdin, so it never shows up in a
  process list. Jarvis never prints it, and `jarvis key status` shows only where it came from.
- **Never read from `.env`.** If `GEMINI_API_KEY` has a value in `.env`, Jarvis ignores it and
  warns you to move it. `.env` is for settings only.
- An exported shell variable `GEMINI_API_KEY` overrides the Keychain (useful for a one-off
  `pytest -m live`). It lives only in that shell session.
- Remove it with `jarvis key clear`, or in Keychain Access by searching for "jarvis".

## What Jarvis keeps on disk

Everything is under `data/` in the project folder (gitignored), unless noted.

| Path | Contents |
|---|---|
| `data/notes/` (or `JARVIS_NOTES_DIR`) | Your notes and documents, plus an optional `manifest.json`. Jarvis only writes here when you run `jarvis fetch` |
| `data/chroma/` | The search index built from them (hidden folders such as `.obsidian` are never indexed) |
| `data/reminders.json` | Reminders (and when `jarvis watch` showed each one) |
| `data/state.json` | The date the morning summary was last shown (nothing else) |
| `data/memory.json` | Notes and tasks. Saved only when you ask, after a y/N confirmation; ID numbers, card numbers and passwords are refused |
| `data/models/` | The speech model |
| `evals/results/` | Eval reports from `jarvis eval`: the fixed questions and each provider's answers (docs answers come from the public eval notes only) |
| `~/.cache/chroma/onnx_models/` | The embedding model |
| `.env` | Settings only (no secrets) |
| Keychain | The Gemini API key, and the local server's API key |
| `data/llama-server.pid`, `data/llama-server.log` | The local server's process id and log (no key, no prompts) |
| `data/errors.log` | Full text of errors shown as one line on screen: time, where, kind, the provider's error body (keys masked, no prompts or notes). Readable only by you (0600) |

Conversations are not saved. In `jarvis chat` and `jarvis voice`, the last few docs/general
exchanges are kept in memory for follow-ups and are gone when you quit (or type `/new`).
Personal-mode turns and anything the sensitive-data filter flags are never kept.
Delete saved notes with `jarvis memory delete ID` or `jarvis memory clear`. Remove everything
Jarvis made by deleting `data/` (keep your notes folder if it lives there) and running
`jarvis key clear`.
