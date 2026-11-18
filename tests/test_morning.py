"""Morning summary: the first chat of the day starts with `jarvis daily` (local, no LLM)."""

import json
from datetime import datetime

from jarvis.clock import IST, FixedClock
from jarvis.memory import MemoryStore
from jarvis.morning import brief_day, morning_summary
from jarvis.tools.reminders import ReminderStore


def stores(tmp_path, clock):
    return MemoryStore(tmp_path / "memory.json", clock), ReminderStore(tmp_path / "r.json", clock)


def test_first_chat_of_the_day_gets_the_summary_once(tmp_path, clock):
    mem, rem = stores(tmp_path, clock)
    rem.add("pay exam fee", "2026-11-15T20:00")
    state = tmp_path / "state.json"
    first = morning_summary(mem, rem, clock, state)
    assert first.startswith("Good morning! Here's your day:")
    assert "Sun 15 Nov 2026" in first and "pay exam fee" in first
    assert morning_summary(mem, rem, clock, state) is None
    clock.advance(hours=6)  # 16:00, same day
    assert morning_summary(mem, rem, clock, state) is None
    clock.advance(hours=18)  # Mon 10:00
    assert morning_summary(mem, rem, clock, state).startswith("Good morning")


def test_the_day_turns_over_at_4am(tmp_path):
    assert brief_day(datetime(2026, 11, 16, 2, 30, tzinfo=IST)).isoformat() == "2026-11-15"
    assert brief_day(datetime(2026, 11, 16, 4, 0, tzinfo=IST)).isoformat() == "2026-11-16"
    late = FixedClock(datetime(2026, 11, 15, 23, 0, tzinfo=IST))
    mem, rem = stores(tmp_path, late)
    state = tmp_path / "state.json"
    assert morning_summary(mem, rem, late, state).startswith("Good evening")
    late.advance(hours=3)  # 02:00 Monday: still Sunday's session
    assert morning_summary(mem, rem, late, state) is None


def test_disabled_shows_nothing_and_records_nothing(tmp_path, clock):
    mem, rem = stores(tmp_path, clock)
    assert morning_summary(mem, rem, clock, tmp_path / "s.json", enabled=False) is None
    assert not (tmp_path / "s.json").exists()


def test_state_file_holds_only_the_date(tmp_path, clock):
    mem, rem = stores(tmp_path, clock)
    rem.add("secret-ish reminder text", "2026-11-15T20:00")
    morning_summary(mem, rem, clock, tmp_path / "state.json")
    assert json.loads((tmp_path / "state.json").read_text()) == {"morning_shown": "2026-11-15"}


def test_cli_chat_shows_it_once_per_day(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("JARVIS_MORNING_SUMMARY", "1")
    cli.main(["chat", "What is recursion?"])
    first = capsys.readouterr().out
    assert "Here's your day:" in first
    assert first.index("Here's your day:") < first.index("[general]")
    cli.main(["chat", "What is recursion?"])
    assert "Here's your day:" not in capsys.readouterr().out


def test_cli_chat_respects_the_off_switch(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("JARVIS_MORNING_SUMMARY", "0")
    cli.main(["chat", "What is recursion?"])
    assert "Here's your day:" not in capsys.readouterr().out
