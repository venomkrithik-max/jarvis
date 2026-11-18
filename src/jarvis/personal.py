"""Personal mode: reminders, notes and tasks, handled entirely on this machine.

No LLM call is made here, so nothing personal is sent to Gemini; listings and searches are
rendered locally. Saves happen only on an explicit request (the router's action phrasing), are
checked for sensitive data *before* asking, and then go through the shared executor, so the
safety policy and the y/N confirmation apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from jarvis.agent.executor import Confirm, ToolTrace, deny_all, execute_tool_call
from jarvis.clock import Clock
from jarvis.llm.base import ToolCall
from jarvis.memory import MemoryStore
from jarvis.rag.citations import SourceLedger
from jarvis.repeat import find_repeat, parse_repeat
from jarvis.router import personal_intent
from jarvis.sensitive import find_sensitive, refusal
from jarvis.snooze import SNOOZE_WINDOW, parse_snooze
from jarvis.tools.base import ToolContext, ToolRegistry
from jarvis.tools.memory_tools import make_memory_tools
from jarvis.tools.reminders import ReminderStore, make_reminder_tool, make_snooze_tool
from jarvis.when import DEFAULT_TIME, parse_when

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
_SNOOZE = re.compile(_LEAD + r"snooze\b\s*(?:it|that|this|the\s+reminder)?\s*", re.I)
_REMINDER_ID = re.compile(r"^#?([0-9a-f]{8})\b\s*", re.I)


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
        self.tools = ToolRegistry([make_reminder_tool(reminders), make_snooze_tool(reminders),
                                   *make_memory_tools(self.memory)])  # fmt: skip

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
            if (dup := self.memory.find_duplicate("note", text, exact=True)) is not None:
                return PersonalReply(f"Already noted (id {dup.id}): {dup.text}.")
            done = "{status} (id {id}): {text}. Stored only on this computer."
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
        if intent == "snooze":
            return self._snooze(question, confirm)
        return self._list(question)

    def _default_start(self, spec: str) -> datetime:
        """A repeat with no time given: one interval from now, else 09:00 (today or tomorrow)."""
        now = self.clock.now()
        if (rule := parse_repeat(spec)) and rule.minutes:
            return (now + timedelta(minutes=rule.minutes)).replace(second=0, microsecond=0)
        start = datetime.combine(now.date(), DEFAULT_TIME, now.tzinfo)
        return start if start > now else start + timedelta(days=1)

    def _remind(self, question: str, confirm: Confirm) -> PersonalReply:
        body = _REMIND_PREFIX.sub("", question, count=1)
        try:
            body, spec = find_repeat(body)
        except ValueError as exc:  # e.g. "every 2 minutes"
            return PersonalReply(str(exc))
        what, due = parse_when(body, self.clock.now())
        if not what:
            return PersonalReply("What should I remind you about?")
        if due is None and spec:
            due = self._default_start(spec)
        if due is None:
            return PersonalReply(
                f"When should I remind you to {what}? For example: 'remind me to {what} "
                "tomorrow at 6pm', '... on 2026-11-20' or '... every weekday at 9am'."
            )
        args = {"text": what, "due": due.isoformat(timespec="minutes")}
        if spec:
            args["repeat"] = spec
            done = ("Reminder saved: {text}, {repeat_label}, starting {due_label} IST (id {id}). "
                    "Stored only on this computer.")  # fmt: skip
        else:
            done = (
                "Reminder saved: {text}, {due_label} IST (id {id}). Stored only on this computer."
            )
        return self._write("set_reminder", args, confirm, done)

    def _snooze(self, question: str, confirm: Confirm) -> PersonalReply:
        rest = _SNOOZE.sub("", question, count=1).strip()
        if m := _REMINDER_ID.match(rest):
            target = self.reminders.get(m.group(1).lower())
            rest = rest[m.end() :]
            if target is None:
                return PersonalReply(f"No open reminder {m.group(1)} (ids: `jarvis due --all`).")
        else:
            target = self.reminders.last_fired()
            if target is None:
                hours = int(SNOOZE_WINDOW.total_seconds() // 3600)
                return PersonalReply(
                    f"There's nothing to snooze: no reminder went off in the last {hours} hours. "
                    "Say 'snooze <id> 10 minutes' (ids: `jarvis due --all`)."
                )
        until = parse_snooze(rest, self.clock.now(), target.due_at)
        if until is None:
            return PersonalReply("When should it come back? Try 'snooze 10 minutes', 'snooze "
                                 "until 6pm' or 'snooze tomorrow'.")  # fmt: skip
        args = {"id": target.id, "until": until.isoformat(timespec="minutes")}
        return self._write("snooze_reminder", args, confirm,
                           "Snoozed: {text}, until {due_label} (id {id}).")  # fmt: skip

    def _add_task(self, question: str, confirm: Confirm) -> PersonalReply:
        m = _TASK_TO_LIST.search(question)
        raw = m.group(1) if m else _TASK_PREFIX.sub("", question, count=1)
        text, due = parse_when(raw, self.clock.now())
        if not text:
            return PersonalReply("What's the task?")
        dup = self.memory.find_duplicate("task", text, exact=True)
        if dup is not None and (due is None or dup.due == due.isoformat(timespec="minutes")):
            return PersonalReply(f"That's already on your list (id {dup.id}): {dup.text}.")
        args = {"text": text, **({"due": due.isoformat(timespec="minutes")} if due else {})}
        when = f", due {due:%a %d %b %H:%M}" if due else ""
        return self._write("add_task", args, confirm,
                           "{status} (id {id}): {text}" + when + ".")  # fmt: skip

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
                f"- {r.due_at:%a %d %b %H:%M}: {r.text}"
                f"{f' ({r.repeat_label})' if r.repeat else ''} (id {r.id})" for r in items
            ) if items else "You have no open reminders.")  # fmt: skip
        return PersonalReply("\n\n".join(sections))
