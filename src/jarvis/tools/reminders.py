"""set_reminder + a small JSON reminder store (data/reminders.json). Local only: nothing is
sent anywhere; `jarvis due` is how reminders surface."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from jarvis.clock import IST, Clock
from jarvis.llm.base import ToolSpec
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
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [Reminder(**r) for r in data.get("reminders", [])]

    def _save(self, reminders: list[Reminder]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"reminders": [asdict(r) for r in reminders]}, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".reminders-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload + "\n")
            os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written file
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def add(self, text: str, due: str, source: str = "") -> Reminder:
        text = text.strip()
        if not text:
            raise ValueError("reminder text is empty")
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
        "`jarvis due`). Nothing is sent anywhere. Use only when the student asks to be "
        "reminded; the student is asked to confirm first.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 500,
                         "description": "What to remind the student about."},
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
