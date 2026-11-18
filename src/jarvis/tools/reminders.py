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
from jarvis.repeat import first_occurrence, label, next_occurrence, parse_repeat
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
    notified: str = ""  # when `jarvis watch` last showed it (ISO); "" = never
    repeat: str = ""  # canonical repeat spec (repeat.py); "" = one-off
    anchor: str = ""  # first occurrence of a repeating series; keeps its schedule

    @property
    def shown(self) -> bool:
        """Already notified for its current due time (a snooze or a repeat makes it due again)."""
        return bool(self.notified) and datetime.fromisoformat(self.notified) >= self.due_at

    @property
    def repeat_label(self) -> str:
        return label(self.repeat) if self.repeat else ""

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

    def add(self, text: str, due: str, source: str = "", repeat: str = "") -> Reminder:
        text = text.strip()
        if not text:
            raise ValueError("reminder text is empty")
        check_safe_to_store(text)
        now = self.clock.now()
        due_at = parse_due(due)
        spec = ""
        if repeat:
            rule = parse_repeat(repeat)
            if rule is None:
                raise ValueError(
                    f"Couldn't understand the repeat {repeat!r}. Use daily, weekdays, weekends, "
                    "weekly, monthly, every N days/hours/minutes, or days like 'mon,wed,fri'."
                )
            spec = rule.spec
            due_at = first_occurrence(rule, due_at)
            if due_at <= now:
                due_at = next_occurrence(rule, due_at, now)
        if due_at <= now:
            raise ValueError(f"due time {due_at.isoformat()} is in the past")
        reminder = Reminder(
            id=uuid.uuid4().hex[:8], text=text[:500], due=due_at.isoformat(),
            created=now.isoformat(timespec="seconds"), source=source[:300],
            repeat=spec, anchor=due_at.isoformat() if spec else "",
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

    def get(self, reminder_id: str) -> Reminder | None:
        return next((r for r in self.list() if r.id == reminder_id), None)

    def pending_notifications(self) -> list[Reminder]:
        """Open reminders whose time has come and that haven't been shown for it yet."""
        now = self.clock.now()
        return [r for r in self.list() if r.due_at <= now and not r.shown]

    def next_unnotified(self) -> Reminder | None:
        return next((r for r in self.list() if not r.shown), None)

    def _update(self, reminder_id: str, change) -> Reminder | None:
        items = self._load()
        for r in items:
            if r.id == reminder_id and not r.done:
                change(r)
                self._save(items)
                return r
        return None

    def _advance(self, r: Reminder, after: datetime) -> None:
        r.due = next_occurrence(parse_repeat(r.repeat), datetime.fromisoformat(r.anchor),
                                after).isoformat()  # fmt: skip

    def mark_notified(self, reminder_id: str) -> Reminder | None:
        """Record that it was shown; a repeating reminder moves on to its next occurrence."""
        now = self.clock.now()

        def change(r: Reminder) -> None:
            r.notified = now.isoformat(timespec="seconds")
            if r.repeat:
                self._advance(r, now)

        return self._update(reminder_id, change)

    def last_fired(self, window: timedelta | None = None) -> Reminder | None:
        """The open reminder shown most recently, if within `window`: what "snooze" means."""
        from jarvis.snooze import SNOOZE_WINDOW

        cutoff = self.clock.now() - (window or SNOOZE_WINDOW)
        fired = [
            r for r in self.list() if r.notified and datetime.fromisoformat(r.notified) >= cutoff
        ]
        return max(fired, key=lambda r: r.notified, default=None)

    def snooze(self, reminder_id: str, until: datetime) -> Reminder | None:
        """Show it again at `until`. For a repeating reminder only this time moves."""
        if until <= self.clock.now():
            raise ValueError("Snooze time must be in the future.")
        r, fired = self.get(reminder_id), self.last_fired()
        just_fired = fired is not None and r is not None and fired.id == r.id
        if r is not None and until < r.due_at and not just_fired:
            raise ValueError(
                f"It isn't due until {r.due_at:%a %d %b %H:%M}; snooze only moves a reminder later."
            )
        return self._update(reminder_id, lambda r: setattr(r, "due", until.isoformat()))

    def mark_done(self, reminder_id: str) -> bool:
        """Done. For a repeating reminder: this time is done; it moves to the next one."""
        now = self.clock.now()

        def change(r: Reminder) -> None:
            if r.repeat:
                self._advance(r, max(now, r.due_at))
            else:
                r.done = True

        return self._update(reminder_id, change) is not None

    def stop(self, reminder_id: str) -> bool:
        """End a reminder (and, if it repeats, the whole series)."""
        return self._update(reminder_id, lambda r: setattr(r, "done", True)) is not None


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
                "repeat": {"type": "string", "maxLength": 40,
                           "description": "Optional repeat: daily, weekdays, weekends, weekly, "
                           "monthly, every N days/hours/minutes (5+), or days like mon,wed,fri"},
            },
            "required": ["text", "due"],
            "additionalProperties": False,
        },
    )  # fmt: skip

    def run(args: dict, ctx: ToolContext) -> dict:
        source = ""
        if (n := args.get("source_n")) and (cite := ctx.ledger.get(n)):
            source = f"{cite.title} ({cite.url or cite.source})"
        r = store.add(args["text"], args["due"], source=source, repeat=args.get("repeat", ""))
        repeating = f", repeating {r.repeat_label}" if r.repeat else ""
        return {
            "ok": True,
            "reminder": {
                "id": r.id,
                "text": r.text,
                "due": r.due,
                "repeat": r.repeat,
                "due_label": f"{r.due_at:%a %d %b %Y %H:%M}",
                "repeat_label": r.repeat_label,
            },  # fmt: skip
            "summary": f"Reminder saved for {r.due_at:%d %b %Y %H:%M} IST{repeating} (id {r.id}). "
            "It is stored locally; run `jarvis due` to see it.",
        }

    return Tool(spec, Effect.LOCAL_WRITE, run)


def make_snooze_tool(store: ReminderStore) -> Tool:
    """Personal mode only (not part of create_tools, so never on MCP)."""
    spec = ToolSpec(
        name="snooze_reminder",
        description="Move a local reminder to a later time so it goes off again then. Only when "
        "the user asks to snooze; the user is asked to confirm first.",
        parameters={
            "type": "object",
            "properties": {
                "id": {"type": "string", "minLength": 4, "maxLength": 16,
                       "description": "The reminder's id."},
                "until": {"type": "string", "description": "ISO datetime in IST to remind again"},
            },
            "required": ["id", "until"],
            "additionalProperties": False,
        },
    )  # fmt: skip

    def run(args: dict, ctx: ToolContext) -> dict:
        r = store.snooze(args["id"], parse_due(args["until"]))
        if r is None:
            return {"error": f"No open reminder {args['id']}."}
        return {"ok": True, "reminder": {"id": r.id, "text": r.text, "due": r.due,
                                         "due_label": f"{r.due_at:%a %d %b %H:%M}"}}  # fmt: skip

    return Tool(spec, Effect.LOCAL_WRITE, run)
