# Jarvis design: three modes

_Approved 2026-11-15 with changes (folded in below). No code written for this yet._

Jarvis grows from a document copilot into a personal assistant with three modes. The existing
pieces stay as they are: the agent loop, `create_tools`, the safety classifier, the shared
executor and the MCP server. This design adds a router, a mode-scoped tool set and two new
local stores.

## 1. Router

`route(question) -> Route(mode, reason)`, decided in two stages:

1. **Deterministic rules first.** These are pure, unit-tested and free.
   - **Personal needs action phrasing, not just a keyword.** Examples: "remind me to/on",
     "add a task", "add to my to-do", "note that", "save a note", "remember that I/my ...",
     "forget note 3", "show my tasks/notes/reminders", "how's my battery/disk",
     "what's using my CPU/memory", "my day". A bare keyword does not route to personal mode:
     "remember how recursion works" and "what is a task scheduler" go to general mode, and
     "note on the exam fee" goes to student mode. Personal wins when its phrasing matches,
     because these are actions on local data.
   - **Student:** scholarship, circular, VTU, AICTE, exam, fee, semester, CGPA, eligib*,
     deadline, internship, or any word from the titles in the index.
2. **LLM classifier for anything left.** It goes through `LLMProvider`, must answer with JSON,
   and is limited to the three labels. If the reply is invalid or the provider fails, the
   question goes to **student** mode (documents first, the safest default).

**Fallback after student-mode `NOT_FOUND`:**
- **Most questions:** Jarvis says the answer isn't in your documents, then **automatically
  adds** a labelled general answer.
- **Deadline, fee, eligibility, amount or date questions** (a pure `is_high_stakes(question)`
  check): no automatic general answer. Jarvis says it's not in your documents, points you to
  the official portal (NSP / SSP / VTU / AICTE, chosen by the question), and only *offers* a
  general answer ("ask again with `--mode general`"). A model's guess at a deadline or amount
  is worse than no answer.

It never quietly swaps one answer for the other. A `--mode` flag
(`student|general|personal`) overrides the router.

**The reply always shows the mode used.** The CLI prints `[student]`, `[general]` or
`[personal]` first. `AgentResult` and the MCP results get `mode` and `route_reason` fields, and
`--trace` shows which router stage decided.

| Mode | Tools exposed to the model | Grounding |
|---|---|---|
| student | search_docs, check_eligibility, deadline_tracker, set_reminder | Cited, as today (nudges, ungrounded label, invalid-marker stripping) |
| general | none | Real LLM only. Every answer starts with `NOT_FROM_DOCS_LABEL`, and any `[n]` markers are stripped |
| personal | reminders, tasks, notes, laptop_status | Local data, rendered locally (see §5) |

Scoping tools per mode means the model can't, for example, write a note while answering a
scholarship question.

## 2. Personal memory

- **Store:** `data/memory.json`, written atomically like the reminder store and gitignored with
  the rest of `data/`. An entry looks like `{id, kind: note|task, text, created, due?, done}`.
  Reminders keep their own store.
- **Saved only when you ask, enforced in code.** The write tools (`save_note`, `add_task`,
  `complete_task`) only run when the question itself contains an explicit request (remember,
  note this, save, add a task). They are `LOCAL_WRITE`, so they also need confirmation. The model
  can never save on its own initiative, because without an explicit request the write tools
  aren't exposed at all.
- **Commands:** `jarvis memory list [--kind task|note]`, `jarvis memory delete ID`,
  `jarvis memory clear` (asks for confirmation) and `jarvis tasks`. Deleting from the CLI is your
  own command, so it runs directly. A delete requested through the agent is `ASK`.
- **No sensitive data.** A pure `find_sensitive(text)` refuses the whole save and says why. It
  never stores a redacted copy. It catches:
  - Aadhaar (12 digits, optionally 4-4-4)
  - PAN (`AAAAA9999A`)
  - Bank account numbers (9–18 digits)
  - IFSC
  - Card numbers (Luhn check)
  - VTU USN
  - Passport and voter ID patterns
  - Phrases like password, passcode, PIN, OTP, CVV, "login is"

  It runs on every write path: tools, CLI and MCP. Each pattern gets tests for both what it
  catches and what it must let through.

## 3. Laptop monitoring

- **Read-only.** `laptop_status` reports battery (percent, charging, time left), disk (free and
  total per mounted volume), CPU load, memory, uptime, and the top 5 processes by CPU and memory.
- **Implementation:** it uses `psutil`, a small CPU-only dependency (asked before adding). It
  never kills processes, changes settings or runs `sudo`. It reports process **names only**,
  because command lines can contain secrets.
- **No GPU use.** It doesn't call MPS, `powermetrics`, Metal or anything that touches the GPU,
  so your training job is untouched. CPU sampling uses a short non-blocking interval.
- **`jarvis daily`:** one local summary combining reminders due today and overdue, open tasks,
  document deadlines in the next 14 days (deadline_tracker), and laptop status, with warnings
  such as disk below 10% or battery health. It's deterministic and needs no LLM.

## 4. Safety

These rules don't change:

- **Nothing leaves this machine through a tool.** No sending, posting or submitting. `EXTERNAL`
  tools still can't be registered, the classifier blocklist stays, and all new tools are `READ`
  or `LOCAL_WRITE`.
- **Every write needs confirmation:** a CLI y/N prompt, or MCP elicitation or client approval.
  The CLI's own delete and done commands are exempt, since you type them yourself.
- **MCP exposure:** the server keeps exposing the student tools only. Memory and laptop tools
  stay off MCP unless a default-off flag (`JARVIS_MCP_PERSONAL=1`) turns them on.

**The one sanctioned outbound channel is the LLM provider call.** What goes into prompts is
limited:

- Profile fields stay whitelisted.
- In personal mode, results such as notes, tasks and process lists are **rendered locally and
  not sent back to the model**. The model only sees your request (to choose the tool) and a
  short "done" or "shown" result.
- General mode sends only the question.

If the provider is a cloud API, your question text does leave the machine. A local model would
avoid that (see open questions).

## 5. Provider

- **Provider: Google Gemini** (chosen 2026-11-15), REST via httpx in `llm/gemini.py`.
- It goes in `llm/<name>.py` behind `LLMProvider`, registered in `get_provider()`, and maps our
  `ToolSpec` and `ToolCall` types to the provider's tool-calling format.
- It gets timeouts, a single retry on transient errors, and errors returned as plain messages.
- Keys live in the **macOS Keychain** (`jarvis key set|status|clear`), with an exported shell
  variable as an override. A key in `.env` is ignored with a warning. Keys are never logged or
  put into prompts. See PRIVACY.md.
- `FakeProvider` stays the default for tests and CI. One opt-in `live` smoke test is skipped
  when no key is set.

## 6. Evals (extends step 4)

The golden items gain an `expected_mode` field. New metrics:

- **Router accuracy** overall and per mode, with a confusion matrix in the report.
- **"General answers are never presented as cited."** A hard invariant with a threshold of
  100%: every general-mode answer starts with the label, has zero citations and has no `[n]`
  markers. This also covers the fallback after `NOT_FOUND`.
- **Fallback correctness:** a `NOT_FOUND` on a high-stakes question has no general answer
  attached and does point to the portal; any other `NOT_FOUND` has a labelled general answer.
- **Tricky router cases** sit in the golden set, each tagged `router-tricky`, for example:
  - "remember how recursion works" → general
  - "remind me what the late fee is" → student (it's a question, not a reminder)
  - "remind me to pay the exam fee on 2026-11-19" → personal
  - "note that my CGPA is 7.5" → personal
  - "what does the circular note about fines" → student
  - "is my disk space enough for Xcode" → personal
  - "how do SSDs store data" → general
  - "thanks!" → general (small talk)
- **Personal:** sensitive-data refusals and "no save without an explicit request" stay unit
  tests, since they're deterministic code rather than model quality.

Step 4 so far is `evals/golden.jsonl` (13 fixture items, uncommitted, no runner yet). The
runner, metrics and thresholds would be built mode-aware from the start.

## 7. Order (approved; one OK per step)

1. Real provider behind `LLMProvider`.
2. Router, general mode, the fallback rules and mode display.
3. Evals runner, mode-aware from the start: retrieval, citations, facts, eligibility, not-found,
   router accuracy, the general-never-cited invariant and fallback correctness.
4. Personal memory (notes and tasks), the sensitive-data filter and the CLI commands.
5. Laptop monitoring (`psutil`) and `jarvis daily`.

## Decisions

- A USN is sensitive and never saved.
- Personal tools stay off MCP by default.
- `psutil` is approved.
- Fallback follows §1.
- Private GitHub remote, after a secret scan.

## Open questions

1. None right now. (Provider: Gemini, chosen 2026-11-15.)
