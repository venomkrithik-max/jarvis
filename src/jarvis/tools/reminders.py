"""set_reminder + a small JSON reminder store (data/reminders.json). Local only: nothing is
sent anywhere. Reminders surface through `jarvis due`, `jarvis daily` and, when it's running,
`jarvis watch` (a macOS notification, once per reminder)."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from jarvis.clock import IST, Clock
from jarvis.llm.base import ToolSpec
from jarvis.sensitive import check_safe_to_store
from jarvis.storage import read_json, write_json_atomic
from jarvis.tools.base import Effect, Tool, ToolContext

DEFAULT_TIME = time(9, 0)


@dataclass
class Reminder:
    id: str
    text: str
    due: str  # ISO 8601 with +05:30 offset
    created: str
    done: bool = False
    source: str = ""
    notified: str = ""  # when `jarvis watch` showed it (ISO); "" = not yet

    @property
    def due_at(self) -> datetime:
        return datetime.fromisoformat(self.due)


def parse_due(value: str) -> datetime:
    value = value.strip()
    try:
        if len(value) == 10:  # YYYY-MM-DD
            return datetime.combine(datetime.fromisoformat(value).date(), DEFAULT_TIME, IST)
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"due must be an ISO date or datetime (e.g. 2026-11-20), got {value!r}"
        ) from exc
    return (dt if dt.tzinfo else dt.replace(tzinfo=IST)).astimezone(IST)


class ReminderStore:
    def __init__(self, path: Path, clock: Clock) -> None:
        self.path = path
        self.clock = clock

    def _load(self) -> list[Reminder]:
        return [Reminder(**r) for r in read_json(self.path, {"reminders": []}).get("reminders", [])]

    def _save(self, reminders: list[Reminder]) -> None:
        write_json_atomic(self.path, {"reminders": [asdict(r) for r in reminders]})

    def add(self, text: str, due: str, source: str = "") -> Reminder:
        text = text.strip()
        if not text:
            raise ValueError("reminder text is empty")
        check_safe_to_store(text)
        now = self.clock.now()
        due_at = parse_due(due)
        if due_at <= now:
            raise ValueError(f"due time {due_at.isoformat()} is in the past")
        reminder = Reminder(
            id=uuid.uuid4().hex[:8], text=text[:500], due=due_at.isoformat(),
            created=now.isoformat(timespec="seconds"), source=source[:300],
        )  # fmt: skip
        self._save([*self._load(), reminder])
        return reminder

    def list(self, include_done: bool = False) -> list[Reminder]:
        items = [r for r in self._load() if include_done or not r.done]
        return sorted(items, key=lambda r: r.due_at)

    def due(self, within: timedelta) -> list[Reminder]:
        """Open reminders that are overdue or due within the window."""
        horizon = self.clock.now() + within
        return [r for r in self.list() if r.due_at <= horizon]

    def pending_notifications(self) -> list[Reminder]:
        """Open reminders whose time has come and that haven't been shown yet."""
        now = self.clock.now()
        return [r for r in self.list() if r.due_at <= now and not r.notified]

    def next_unnotified(self) -> Reminder | None:
        return next((r for r in self.list() if not r.notified), None)

    def mark_notified(self, reminder_id: str) -> bool:
        items = self._load()
        for r in items:
            if r.id == reminder_id:
                r.notified = self.clock.now().isoformat(timespec="seconds")
                self._save(items)
                return True
        return False

    def mark_done(self, reminder_id: str) -> bool:
        items = self._load()
        for r in items:
            if r.id == reminder_id and not r.done:
                r.done = True
                self._save(items)
                return True
        return False


def make_reminder_tool(store: ReminderStore) -> Tool:
    spec = ToolSpec(
        name="set_reminder",
        description="Save a reminder in the local reminder file on this computer (listed by "
        "`jarvis due`). Nothing is sent anywhere. Use only when the user asks to be "
        "reminded; the user is asked to confirm first.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 500,
                         "description": "What to remind the user about."},
                "due": {
                    "type": "string",
                    "description": "ISO date/datetime in IST, e.g. 2026-11-20 or 2026-11-20T18:00",
                },
                "source_n": {"type": "integer", "minimum": 1,
                             "description": "Optional [n] of the source this reminder is about"},
            },
            "required": ["text", "due"],
            "additionalProperties": False,
        },
    )  # fmt: skip

    def run(args: dict, ctx: ToolContext) -> dict:
        source = ""
        if (n := args.get("source_n")) and (cite := ctx.ledger.get(n)):
            source = f"{cite.title} ({cite.url or cite.source})"
        r = store.add(args["text"], args["due"], source=source)
        return {
            "ok": True,
            "reminder": {"id": r.id, "text": r.text, "due": r.due},
            "summary": f"Reminder saved for {r.due_at:%d %b %Y %H:%M} IST (id {r.id}). It is "
            "stored locally; run `jarvis due` to see it.",
        }

    return Tool(spec, Effect.LOCAL_WRITE, run)
