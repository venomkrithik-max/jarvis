# Privacy

Jarvis is a personal tool that runs on your Mac. It has no server, no account, no analytics and
no telemetry (Chroma's own telemetry is switched off in code). This page lists everything that
can leave the machine, and everything Jarvis keeps on disk.

_Last checked against the code: 2026-11-18 (step 1). Update this file whenever a change adds or
removes an outbound path._

## What leaves your Mac

### 1. Google Gemini (only when `JARVIS_LLM_PROVIDER=gemini`)

The one routine outbound channel. With the default `fake` provider, nothing is sent anywhere.

| What you're doing | What is sent to Google |
|---|---|
| Document questions (`jarvis chat` in student mode, `jarvis ask`) | Your question; a system prompt with today's date/time (IST) and the whitelisted profile fields (course, branch, semester, CGPA, annual family income, domicile state, category, gender, college); the document passages retrieved for the question; tool calls and their results (search hits, eligibility verdicts, deadline lists, "reminder saved") |
| Eligibility checks | Also the passages of the matched document, for rule extraction |
| General questions (`--mode general`, or the fallback) | The question and today's date only. No profile, no documents, no memory |
| The router, for a question its rules can't place | The question text only |
| Personal mode (reminders, notes, tasks, `jarvis daily`) | **Nothing.** Personal mode never calls the LLM |
| Voice | The transcript of what you said, under the same rules as typed text. Audio never leaves the Mac |

- The API key goes in the `x-goog-api-key` request header over HTTPS. It is never put in a URL,
  log, prompt or error message.
- Google's Gemini API terms decide how prompts are used. Free-tier prompts may be used to
  improve Google's products; check the current terms before sending anything you'd mind.
- Profile fields outside the whitelist (name, IDs, phone, ...) are dropped when the profile is
  loaded and can't reach a prompt.

### 2. Downloads (one time, or when you run a command)

| When | From | What |
|---|---|---|
| First use of the MiniLM embedder | `chroma-onnx-models.s3.amazonaws.com` | The ~80 MB embedding model, cached in `~/.cache/chroma/onnx_models/` |
| `jarvis voice-setup` (asks first) | Hugging Face (`Systran/faster-whisper-*`) | The speech model, saved in `data/models/` |
| `jarvis fetch URL` (you run it) | The URL you give, plus its `robots.txt` | One page or file, saved in `data/raw/`. Private and local addresses are refused |
| `pip install` | PyPI | Packages |

These requests send what any download sends (your IP address, a user agent). No personal data
goes with them.

### 3. MCP clients (only if you connect one)

`jarvis-mcp` talks to a local client (such as Claude Desktop) over stdio. The tool results it
returns (document passages, eligibility verdicts, deadlines) go to that client, and from there
to the client's own model provider under that provider's terms. Personal tools (memory, tasks,
notes) are not exposed over MCP.

### Things that never leave

- Notes, tasks and reminders (`data/memory.json`, `data/reminders.json`)
- Audio from the microphone (kept in memory for one turn, never written to disk)
- Your documents, except the passages retrieved for a question you send to Gemini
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
| `data/raw/` | Documents you added, plus `manifest.json` (where each came from) |
| `data/chroma/` | The search index built from them |
| `data/profile.json` | Your profile (only whitelisted fields are ever used) |
| `data/reminders.json` | Reminders |
| `data/memory.json` | Notes and tasks. Saved only when you ask, after a y/N confirmation; ID numbers, card numbers and passwords are refused |
| `data/models/` | The speech model |
| `~/.cache/chroma/onnx_models/` | The embedding model |
| `.env` | Settings only (no secrets) |
| Keychain | The Gemini API key |

Conversations are not saved: each chat turn stands alone and nothing is written to disk.
Delete notes with `jarvis memory delete ID` or `jarvis memory clear`. Remove everything by
deleting `data/` and running `jarvis key clear`.
