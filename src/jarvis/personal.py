"""Personal mode: reminders, notes and tasks, handled entirely on this machine.

No LLM call is made here, so nothing personal is sent to Gemini; listings and searches are
rendered locally. Saves happen only on an explicit request (the router's action phrasing), are
checked for sensitive data *before* asking, and then go through the shared executor, so the
safety policy and the y/N confirmation apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from jarvis.agent.executor import Confirm, ToolTrace, deny_all, execute_tool_call
from jarvis.clock import Clock
from jarvis.llm.base import ToolCall
from jarvis.memory import MemoryStore
from jarvis.rag.citations import SourceLedger
from jarvis.router import personal_intent
from jarvis.sensitive import find_sensitive, refusal
from jarvis.tools.base import ToolContext, ToolRegistry
from jarvis.tools.memory_tools import make_memory_tools
from jarvis.tools.reminders import ReminderStore, make_reminder_tool
from jarvis.when import parse_when

_LEAD = r"^\s*(?:(?:hey\s+)?jarvis[,:]?\s+)?(?:please\s+|can you\s+|could you\s+)?"
_REMIND_PREFIX = re.compile(
    _LEAD + r"(?:remind me|(?:set|add|create|make)\s+(?:a\s+|an\s+|new\s+)?reminder)\s*", re.I
)
_NOTE_PREFIX = re.compile(
    _LEAD + r"(?:note\s+that|note\s*:|(?:make|take|save)\s+(?:a\s+)?note(?:\s+that|\s*:)?"
    r"|remember\s+that|remember(?=\s+my\b))\s*",
    re.I,
)
_TASK_PREFIX = re.compile(
    _LEAD + r"add\s+(?:a\s+|an\s+|new\s+)?(?:task|to-?do)\s*(?:to\s+|:|-)?\s*", re.I
)
_TASK_TO_LIST = re.compile(
    r"\badd\s+(.+?)\s+to\s+my\s+(?:tasks?|to-?dos?|to-?do\s+list|list)\b", re.I
)
_TASK_ID = re.compile(r"\btask\s+#?([0-9a-f]{4,8})\b", re.I)


@dataclass
class PersonalReply:
    text: str
    trace: list[ToolTrace] = field(default_factory=list)


def _when(dt: datetime | None) -> str:
    return f"{dt:%a %d %b %H:%M}" if dt else "no date"


class PersonalAssistant:
    def __init__(self, reminders: ReminderStore, memory_path: Path, clock: Clock) -> None:
        self.reminders = reminders
        self.memory = MemoryStore(memory_path, clock)
        self.clock = clock
        self.tools = ToolRegistry([make_reminder_tool(reminders), *make_memory_tools(self.memory)])

    def _run(self, name: str, args: dict, confirm: Confirm) -> tuple[dict, ToolTrace]:
        call = ToolCall(id=f"personal_{name}", name=name, arguments=args)
        return execute_tool_call(self.tools, call, ToolContext(ledger=SourceLedger()), confirm)

    def _write(self, name: str, args: dict, confirm: Confirm, done: str) -> PersonalReply:
        if reasons := find_sensitive(args.get("text", "")):
            return PersonalReply(refusal(reasons))  # refused before even asking
        result, trace = self._run(name, args, confirm)
        if trace.outcome == "denied":
            return PersonalReply("Okay, not saved.", [trace])
        if trace.outcome != "ok":
            return PersonalReply(f"Couldn't do that: {result.get('error') or result}", [trace])
        flat = {**result, **result.get("reminder", {})}  # set_reminder nests its fields
        return PersonalReply(done.format(**flat), [trace])

    def handle(self, question: str, confirm: Confirm = deny_all) -> PersonalReply:
        intent = personal_intent(question) or ""
        if intent == "reminder request":
            return self._remind(question, confirm)
        if intent == "save note":
            text = _NOTE_PREFIX.sub("", question, count=1).strip()
            if not text:
                return PersonalReply("What should I note?")
            done = "Noted (id {id}): {text}. Stored only on this computer."
            return self._write("save_note", {"text": text}, confirm, done)
        if intent == "add task":
            return self._add_task(question, confirm)
        if intent == "complete task":
            if not (m := _TASK_ID.search(question)):
                return PersonalReply("Which task? Say 'mark task <id> done' (ids: `jarvis tasks`).")
            return self._write("complete_task", {"id": m.group(1).lower()}, confirm,
                               "Task {id} marked done.")  # fmt: skip
        if intent == "search notes":
            return self._search(question)
        return self._list(question)

    def _remind(self, question: str, confirm: Confirm) -> PersonalReply:
        what, due = parse_when(_REMIND_PREFIX.sub("", question, count=1), self.clock.now())
        if not what:
            return PersonalReply("What should I remind you about?")
        if due is None:
            return PersonalReply(
                f"When should I remind you to {what}? For example: 'remind me to {what} "
                "tomorrow at 6pm' or '... on 2026-11-20'."
            )
        reply = self._write(
            "set_reminder", {"text": what, "due": due.isoformat(timespec="minutes")}, confirm,
            f"Reminder saved: {what}, {due:%a %d %b %Y %H:%M} IST (id {{id}}). "
            "Stored only on this computer.",
        )  # fmt: skip
        return reply

    def _add_task(self, question: str, confirm: Confirm) -> PersonalReply:
        m = _TASK_TO_LIST.search(question)
        raw = m.group(1) if m else _TASK_PREFIX.sub("", question, count=1)
        text, due = parse_when(raw, self.clock.now())
        if not text:
            return PersonalReply("What's the task?")
        args = {"text": text, **({"due": due.isoformat(timespec="minutes")} if due else {})}
        when = f", due {due:%a %d %b %H:%M}" if due else ""
        return self._write("add_task", args, confirm,
                           "Task added (id {id}): {text}" + when + ".")  # fmt: skip

    def _search(self, question: str) -> PersonalReply:
        hits = self.memory.search(question)
        if not hits:
            return PersonalReply("I didn't find a matching note.")
        return PersonalReply("From your notes:\n" + "\n".join(f"- {e.text} (id {e.id})"
                                                             for e in hits[:5]))  # fmt: skip

    def _list(self, question: str) -> PersonalReply:
        q = question.lower()
        want_tasks = bool(re.search(r"tasks?|to-?dos?|list|plate", q))
        want_notes = "note" in q
        want_reminders = "reminder" in q or bool(re.search(r"\bon my (?:list|plate)\b", q))
        sections = []
        if want_tasks:
            tasks = sorted(self.memory.list(kind="task"),
                           key=lambda e: (e.due_at is None, e.due or ""))  # fmt: skip
            sections.append("Your tasks:\n" + "\n".join(
                f"- {e.text} ({_when(e.due_at)}, id {e.id})" for e in tasks
            ) if tasks else "No open tasks.")  # fmt: skip
        if want_notes:
            notes = self.memory.list(kind="note")
            sections.append("Your notes:\n" + "\n".join(f"- {e.text} (id {e.id})" for e in notes)
                            if notes else "No notes saved.")  # fmt: skip
        if want_reminders or not sections:
            items = self.reminders.list()
            sections.append("Your reminders:\n" + "\n".join(
                f"- {r.due_at:%a %d %b %H:%M}: {r.text} (id {r.id})" for r in items
            ) if items else "You have no open reminders.")  # fmt: skip
        return PersonalReply("\n\n".join(sections))
