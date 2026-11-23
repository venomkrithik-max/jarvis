"""Morning summary: the first chat (or voice session) of the day starts with `jarvis daily`.

The day turns over at 4 am, so a late night still counts as the day before. Only the date of
the last summary is saved (data/state.json). It's local and deterministic: no LLM, nothing
sent. Turn it off with JARVIS_MORNING_SUMMARY=0.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from jarvis.clock import DAY_STARTS_HOUR, IST, Clock, user_day
from jarvis.daily import daily_summary
from jarvis.memory import MemoryStore
from jarvis.storage import read_json, write_json_atomic
from jarvis.tools.reminders import ReminderStore


def brief_day(now: datetime) -> date:
    return user_day(now)


def _greeting(now: datetime) -> str:
    hour = now.astimezone(IST).hour
    if DAY_STARTS_HOUR <= hour < 12:
        return "Good morning"
    return "Good afternoon" if 12 <= hour < 17 else "Good evening"


def morning_summary(memory: MemoryStore, reminders: ReminderStore, clock: Clock,
                    state_path: Path, *, enabled: bool = True) -> str | None:  # fmt: skip
    if not enabled:
        return None
    now = clock.now()
    day = brief_day(now).isoformat()
    state = read_json(state_path, {})
    if state.get("morning_shown") == day:
        return None
    write_json_atomic(state_path, {**state, "morning_shown": day})
    return f"{_greeting(now)}! Here's your day:\n{daily_summary(memory, reminders, clock)}"
