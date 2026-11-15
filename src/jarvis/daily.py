"""`jarvis daily`: today's tasks, due reminders and a one-line summary. Local and deterministic
(no LLM): nothing personal leaves the machine."""

from __future__ import annotations

from datetime import datetime, time

from jarvis.clock import IST, Clock
from jarvis.memory import MemoryStore
from jarvis.tools.reminders import ReminderStore


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def daily_summary(memory: MemoryStore, reminders: ReminderStore, clock: Clock) -> str:
    now = clock.now().astimezone(IST)
    end_of_day = datetime.combine(now.date(), time(23, 59, 59), IST)

    tasks = memory.list(kind="task")
    dated = sorted((t for t in tasks if t.due_at and t.due_at <= end_of_day),
                   key=lambda t: t.due_at)  # fmt: skip
    overdue = [t for t in dated if t.due_at.date() < now.date()]
    undated = [t for t in tasks if not t.due_at]
    due_reminders = [r for r in reminders.list() if r.due_at <= end_of_day]

    parts = []
    if dated:
        parts.append(f"{_n(len(dated), 'task')} due today"
                     + (f" ({len(overdue)} overdue)" if overdue else ""))  # fmt: skip
    if due_reminders:
        parts.append(f"{_n(len(due_reminders), 'reminder')} due")
    if undated:
        parts.append(f"{_n(len(undated), 'open task')} without a date")
    headline = f"{now:%a %d %b %Y}: " + (", ".join(parts) if parts else "nothing due today") + "."
    if not dated and not due_reminders and undated:
        headline = headline.replace(": ", ": nothing due today; ", 1)

    lines = [headline]
    if dated:
        lines.append("\nTasks:")
        for t in dated:
            when = "OVERDUE" if t.due_at.date() < now.date() else f"{t.due_at:%H:%M}"
            lines.append(f"  {when:<7}  {t.text}  (id {t.id})")
    if due_reminders:
        lines.append("\nReminders:")
        for r in due_reminders:
            when = "OVERDUE" if r.due_at < now else f"{r.due_at:%H:%M}"
            lines.append(f"  {when:<7}  {r.text}  (id {r.id})")
    if undated:
        lines.append("\nNo date:")
        lines.extend(f"  -        {t.text}  (id {t.id})" for t in undated)
    return "\n".join(lines)
