"""Personal mode: reminders (and, from step D, notes and tasks), handled entirely on this
machine. No LLM call is made here, so nothing personal is sent to Gemini; listings are rendered
locally. Writes go through the shared executor, so the safety policy and y/N confirmation apply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.agent.executor import Confirm, ToolTrace, deny_all, execute_tool_call
from jarvis.clock import Clock
from jarvis.llm.base import ToolCall
from jarvis.rag.citations import SourceLedger
from jarvis.router import personal_intent
from jarvis.tools.base import ToolContext, ToolRegistry
from jarvis.tools.reminders import ReminderStore, make_reminder_tool
from jarvis.when import parse_when

_REMIND_PREFIX = re.compile(
    r"^\s*(?:(?:hey\s+)?jarvis[,:]?\s+)?(?:please\s+|can you\s+|could you\s+)?"
    r"(?:remind me|(?:set|add|create|make)\s+(?:a\s+|an\s+|new\s+)?reminder)\s*",
    re.I,
)


@dataclass
class PersonalReply:
    text: str
    trace: list[ToolTrace] = field(default_factory=list)


class PersonalAssistant:
    def __init__(self, reminders: ReminderStore, memory_path: Path, clock: Clock) -> None:
        self.reminders = reminders
        self.memory_path = memory_path
        self.clock = clock
        self.tools = ToolRegistry([make_reminder_tool(reminders)])

    def _run(self, name: str, args: dict, confirm: Confirm) -> tuple[dict, ToolTrace]:
        call = ToolCall(id=f"personal_{name}", name=name, arguments=args)
        return execute_tool_call(self.tools, call, ToolContext(ledger=SourceLedger()), confirm)

    def handle(self, question: str, confirm: Confirm = deny_all) -> PersonalReply:
        intent = personal_intent(question) or ""
        if intent == "reminder request":
            return self._remind(question, confirm)
        if intent in ("list personal items", "search notes"):
            return self._list(question)
        return PersonalReply(
            "I can set and list reminders. Notes and tasks are coming next. Try: "
            "'remind me to pay the exam fee on 2026-11-19'."
        )

    def _remind(self, question: str, confirm: Confirm) -> PersonalReply:
        what, due = parse_when(_REMIND_PREFIX.sub("", question), self.clock.now())
        if not what:
            return PersonalReply("What should I remind you about?")
        if due is None:
            return PersonalReply(
                f"When should I remind you to {what}? For example: 'remind me to {what} "
                "tomorrow at 6pm' or '... on 2026-11-20'."
            )
        result, trace = self._run(
            "set_reminder", {"text": what, "due": due.isoformat(timespec="minutes")}, confirm
        )
        if trace.outcome == "denied":
            return PersonalReply("Okay, not saved.", [trace])
        if trace.outcome != "ok":
            return PersonalReply(f"Couldn't save that: {result.get('error') or result}", [trace])
        r = result["reminder"]
        return PersonalReply(
            f"Reminder saved: {r['text']}, {due:%a %d %b %Y %H:%M} IST (id {r['id']}). It's "
            "stored only on this computer.", [trace],
        )  # fmt: skip

    def _list(self, question: str) -> PersonalReply:
        items = self.reminders.list()
        if not items:
            return PersonalReply("You have no open reminders.")
        lines = [f"- {r.due_at:%a %d %b %H:%M}: {r.text} (id {r.id})" for r in items]
        return PersonalReply("Your reminders:\n" + "\n".join(lines))
