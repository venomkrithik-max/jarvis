# Jarvis design: three modes

_Draft 2026-11-15, awaiting approval. No code written for this yet._

Jarvis grows from a document copilot into a personal assistant with three modes. The existing
pieces stay as they are: the agent loop, `create_tools`, the safety classifier, the shared
executor and the MCP server. This design adds a router, a mode-scoped tool set and two new
local stores.

## 1. Router

`route(question) -> Route(mode, reason)`, decided in two stages:

1. **Deterministic rules first.** These are pure, unit-tested and free.
   - **Personal:** remind, task, to-do, note, remember, forget, battery, disk, storage,
     "what's running", "my day". Personal wins when it matches, because these are actions on
     local data.
   - **Student:** scholarship, circular, VTU, AICTE, exam, fee, semester, CGPA, eligib*,
     deadline, internship, or any word from the titles in the index.
2. **LLM classifier for anything left.** It goes through `LLMProvider`, must answer with JSON,
   and is limited to the three labels. If the reply is invalid or the provider fails, the
   question goes to **student** mode (documents first, the safest default).

**Fallback:** if student mode returns `NOT_FOUND`, Jarvis says so and then adds a general
answer, clearly labelled. It never quietly swaps one for the other. A `--mode` flag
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

- **Provider: not chosen yet.** Your message left this as `[PROVIDER]`.
- It goes in `llm/<name>.py` behind `LLMProvider`, registered in `get_provider()`, and maps our
  `ToolSpec` and `ToolCall` types to the provider's tool-calling format.
- It gets timeouts, a single retry on transient errors, and errors returned as plain messages.
- Keys come **only** from `.env` or the environment, are never logged or put into prompts, and
  `.env.example` gets the variable name only.
- `FakeProvider` stays the default for tests and CI. One opt-in `live` smoke test is skipped
  when no key is set.

## 6. Evals (extends step 4)

The golden items gain an `expected_mode` field. New metrics:

- **Router accuracy** overall and per mode, with a confusion matrix in the report.
- **"General answers are never presented as cited."** A hard invariant with a threshold of
  100%: every general-mode answer starts with the label, has zero citations and has no `[n]`
  markers. This also covers the fallback after `NOT_FOUND`.
- **Personal:** sensitive-data refusals and "no save without an explicit request" stay unit
  tests, since they're deterministic code rather than model quality.

Step 4 so far is `evals/golden.jsonl` (13 fixture items, uncommitted, no runner yet). The
runner, metrics and thresholds would be built mode-aware from the start.

## 7. Proposed order (one OK per step, as before)

1. Finish step 4 (evals runner and report), mode-aware but with student mode only.
2. Real provider behind `LLMProvider` (needs your choice).
3. Router, general mode and mode display, plus the router and invariant evals.
4. Personal memory (notes and tasks), the sensitive-data filter and the CLI commands.
5. Laptop monitoring and `jarvis daily`.

## Open questions

1. **Provider:** which one? Should general mode be allowed to use a local model instead, so that
   nothing leaves the machine at all?
2. **Fallback:** after student mode says `NOT_FOUND`, should Jarvis automatically add the
   labelled general answer, or only offer it?
3. **USN:** should a VTU USN count as sensitive, so it's never saved? Proposed: yes.
4. **MCP:** keep personal tools off MCP by default? Proposed: yes.
5. **Dependency:** is adding `psutil` OK? It's under 1 MB and needs no GPU or network.
