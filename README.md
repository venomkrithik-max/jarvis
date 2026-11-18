# Jarvis: Student Ops Copilot

Answers student questions about scholarships, VTU circulars and opportunities, **with citations**,
using a local RAG pipeline (Chroma + CPU embeddings). Provider-agnostic LLM layer; agent, MCP server
and evals are being built step by step (see [STATUS.md](STATUS.md)).

## Setup

Requires Python 3.11+ (uses Homebrew's `python3.11`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # optional; defaults work
```

## Add documents

Download public pages/PDFs **manually** into `data/raw/` (gitignored). Subfolders are fine.
Supported: `.pdf`, `.html`/`.htm`, `.txt`, `.md`. Scanned (image-only) PDFs are skipped with a warning.

Optionally record provenance in `data/raw/manifest.json` so citations show the real URL:

```json
{"files": {"vtu/exam-fee.pdf": {"url": "https://vtu.ac.in/...", "doc_type": "circular",
                                "title": "Exam fee notification", "published": "2026-10-01"}}}
```

Or fetch a single URL politely (checks robots.txt, 3 s per-host delay, writes the manifest entry):

```bash
jarvis fetch "https://vtu.ac.in/<page-or-pdf>" --doc-type circular
```

Check a site's terms before fetching. NSP and SSP are login portals: download those pages by hand.
`fetch` refuses non-public targets (loopback, private, link-local/cloud-metadata, CGNAT, multicast),
checks every DNS answer and every redirect hop, and re-checks the connected peer address.

## Use

```bash
jarvis ingest              # incremental: only new/changed files are re-embedded; deleted files are pruned
jarvis stats               # what is indexed
jarvis ask "What is the last date to pay the exam fee?" --debug     # plain RAG, one shot
```

### Agent (step 2)

```bash
cp profile.example.json data/profile.json     # edit: semester, cgpa, income, domicile...
jarvis chat "Am I eligible for the <scheme name>?" --trace
jarvis chat "What deadlines are coming up?"
jarvis chat "Remind me to pay the exam fee on 2026-11-19"   # asks y/N before saving (or --yes)
jarvis due                 # reminders due in the next 7 days + overdue   (--all, --within N, --done ID)
```

The agent runs a bounded tool loop (`JARVIS_MAX_TURNS`, default 8) over four tools:
`search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder`. Before every model call it
injects a live-state block (today's date in IST + whitelisted profile fields). Final answers must
cite sources that were actually retrieved: an uncited answer gets one nudge, then "couldn't verify".

Safety: each tool call is classified `safe` (read-only), `ask` (local write, needs your y/N) or
`block` (unknown tools, anything that sounds like submit/send/pay, delivery-style args). Tools with
external effects cannot even be registered. Jarvis never submits applications or sends anything.

## Personal assistant (chat, memory, daily, voice)

```bash
jarvis chat                    # interactive; type quit to leave, /general to re-ask as general
jarvis chat "What is recursion?"            # one-shot also works; --mode student|general|personal
jarvis daily                   # today's tasks, due reminders, one-line summary
jarvis tasks                   # open tasks (--done ID, --all)
jarvis memory list             # notes and tasks (--kind note|task); memory delete ID; memory clear
```

Every reply starts with its mode:

| Mode | When | What happens |
|---|---|---|
| `[personal]` | action phrasing: "remind me to ...", "add a task ...", "note that ...", "what are my tasks", "what did I note about ..." | Handled on this machine, never sent to the LLM. Saves ask y/N first. |
| `[student]` | VTU/scholarship/exam words, or deadline/fee/eligibility/amount wording | Cited answer from `data/raw`, as before. |
| `[general]` | everything else ("remember how recursion works" counts as general) | Gemini answer labelled `[General answer, not from your documents]`, never cited. |

Fallback rules:
- **Deadline, fee, eligibility, amount or date questions** that the documents don't answer get
  "not in your documents" and the official portal. You only get a general answer if you ask for
  one (`/general`).
- **Other misses** get a labelled general answer automatically.

Memory:
- Notes and tasks are stored in `data/memory.json`, and only when you ask.
- Jarvis refuses to save USNs, card or bank numbers, Aadhaar, PAN, IFSC, passwords, PINs, OTPs,
  CVVs or API keys, and says why.
- Personal tools are not exposed over MCP.

### Voice

```bash
pip install -e '.[voice]'      # faster-whisper, sounddevice (into .venv)
jarvis voice-setup             # downloads the speech model (base.en, about 145 MB); asks first
jarvis voice                   # Enter = start recording, Enter = stop; say or type "quit"
```

- Speech-to-text runs on CPU (`device="cpu"`, int8). The GPU is never used.
- Replies are printed and spoken with macOS `say`.
- Saves are confirmed by voice: "yes" confirms, anything else counts as no.
- Audio stays in memory and is never saved or sent. Only the transcript can reach Gemini, and
  only in student or general mode.
- Microphone permission: macOS asks the app you run Jarvis from (Terminal, iTerm or VS Code). If
  it reports silence, go to System Settings > Privacy & Security > Microphone, turn that app on,
  and restart it.

## LLM provider: Gemini

The default provider is `fake`, an offline heuristic used for tests and CI. To use Google Gemini:

```bash
jarvis key set                 # paste your key from aistudio.google.com (hidden); saved in the macOS Keychain
cp .env.example .env           # settings only, gitignored
# in .env:
#   JARVIS_LLM_PROVIDER=gemini
#   JARVIS_GEMINI_MODEL=gemini-3.5-flash   # optional; model names change, override freely
jarvis llm-check               # shows where the key came from, then a text reply + one tool call
jarvis chat "When is the exam fee due?" --trace
```

How it works:
- The adapter calls the Gemini REST API directly (`llm/gemini.py`, httpx, no SDK).
- The key lives in the macOS Keychain (`jarvis key set | status | clear`). It is never read from
  `.env`: a key left there is ignored with a warning. An exported `GEMINI_API_KEY` in your shell
  overrides the Keychain. The key travels in a request header, never the URL, and never appears
  in logs, reprs or error messages.
- Tool schemas are trimmed to what Gemini accepts. Jarvis still validates every argument
  against the full schema itself.
- The model's raw reply parts are sent back unchanged on the next call. This keeps Gemini's
  "thought signatures" intact; newer models reject tool-calling turns without them.
- Transient errors (429/5xx/network) get one retry. Anything else becomes one plain message,
  such as a bad key, an unknown model name or a blocked prompt.

What leaves your machine, and what stays on disk: see [PRIVACY.md](PRIVACY.md).

Live test (uses quota, skipped without a key): `pytest -m live`.

## MCP server (step 3)

`jarvis-mcp` serves the same four tools over MCP (stdio), using the same code as the agent:
`search_docs`, `check_eligibility`, `deadline_tracker`, `set_reminder`. Every result includes
`citations` (`n`, `title`, `url`, `source`, `page`). Bad input, "nothing relevant found" and
tool failures come back as MCP errors with a plain message.

```bash
jarvis ingest              # the server reads the same index
jarvis-mcp                 # speaks MCP on stdin/stdout; logs go to stderr
pytest tests/test_mcp_server.py -v    # in-memory client tests + a stdio subprocess test
```

To poke at it by hand you can use the MCP Inspector (needs Node.js):
`npx @modelcontextprotocol/inspector /ABSOLUTE/PATH/TO/jarvis/.venv/bin/jarvis-mcp`.

**Confirmation for `set_reminder`** (it's the only tool that writes anything, and only to
`data/reminders.json`). Set `JARVIS_MCP_CONFIRM` in the server's environment:

| value | behaviour |
|---|---|
| `elicit` (default) | Jarvis asks you through the MCP client (elicitation) before saving. Clients that can't show such prompts get a clear error instead; a prompt left unanswered for 120 s counts as "not confirmed". |
| `client` | Rely on the MCP client's own tool-approval prompt. |
| `deny` | `set_reminder` is never run over MCP. |

No tool can submit applications, pay or send anything. `jarvis fetch` is deliberately **not**
exposed over MCP; it stays a CLI command.

### Claude Desktop

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (merge it into any
existing `mcpServers`), replace `/ABSOLUTE/PATH/TO/jarvis` with the output of `pwd` in the repo,
then restart Claude Desktop. Use absolute paths: Desktop does not start the server from the repo
folder.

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
  profile.py         profile.json loader (whitelisted fields only)
  prompts.py         system prompts + canned replies
  ingest/            loaders (html/pdf/txt), chunker, manifest, pipeline, SSRF-safe fetch
  rag/               embeddings (MiniLM ONNX CPU | hash), Chroma store, citations, cited answering
  llm/               provider interface (tool calling), Gemini (REST), scriptable FakeProvider
  tools/             create_tools(): search, eligibility, deadlines, reminders
  agent/             loop (turn cap, live state, citation enforcement), shared executor, safety policy
  mcp_server.py      MCP adapter over the same tools + `jarvis-mcp` stdio entry point
  router.py          student / general / personal routing (rules, optional LLM classifier)
  assistant.py       routes a question, runs the mode, labels the reply, fallback rules
  personal.py        local reminders/notes/tasks (no LLM); when.py: local date parsing
  memory.py          data/memory.json store; sensitive.py: refuse IDs/cards/passwords
  daily.py           `jarvis daily`; voice.py: push-to-talk (faster-whisper CPU + say)
  cli.py             `jarvis` command
tests/               pytest suite + synthetic fixtures (not real documents)
evals/               golden Q&A set + runner (step 4)
data/                raw docs + Chroma index (gitignored)
```
