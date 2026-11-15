"""jarvis daily: today's tasks, due reminders and a one-line summary (local, no LLM)."""

from datetime import datetime

from jarvis.clock import IST
from jarvis.daily import daily_summary
from jarvis.memory import MemoryStore
from jarvis.tools.reminders import ReminderStore


def test_daily_summary(tmp_path, clock):  # clock: Sun 15 Nov 2026 10:00 IST
    mem = MemoryStore(tmp_path / "memory.json", clock)
    rem = ReminderStore(tmp_path / "reminders.json", clock)
    mem.add("task", "finish DBMS record", due=datetime(2026, 11, 15, 18, tzinfo=IST))
    mem.add("task", "return library book", due=datetime(2026, 11, 14, 9, tzinfo=IST))
    mem.add("task", "plan project", due=datetime(2026, 11, 20, 9, tzinfo=IST))  # not today
    mem.add("task", "buy notebooks")  # no date
    done = mem.add("task", "old", due=datetime(2026, 11, 15, 9, tzinfo=IST))
    mem.complete(done.id)
    mem.add("note", "notes are not tasks")
    rem.add("pay exam fee", "2026-11-15T20:00")
    rem.add("call home", "2026-11-16T09:00")  # tomorrow: not due today

    out = daily_summary(mem, rem, clock)
    lines = out.splitlines()
    assert lines[0] == (
        "Sun 15 Nov 2026: 2 tasks due today (1 overdue), 1 reminder due, "
        "1 open task without a date."
    )

    def line_with(text):
        return next(ln.split() for ln in lines if text in ln)

    assert line_with("return library book")[0] == "OVERDUE"
    assert line_with("finish DBMS record")[0] == "18:00"
    assert line_with("pay exam fee")[0] == "20:00"
    for absent in ("plan project", "call home", "old", "notes are not tasks"):
        assert absent not in out
    assert "buy notebooks" in out  # listed under "no date"


def test_daily_summary_when_nothing_is_due(tmp_path, clock):
    out = daily_summary(MemoryStore(tmp_path / "m.json", clock),
                        ReminderStore(tmp_path / "r.json", clock), clock)  # fmt: skip
    assert out.splitlines()[0] == "Sun 15 Nov 2026: nothing due today."
