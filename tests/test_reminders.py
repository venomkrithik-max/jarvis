import json
from datetime import datetime, timedelta

import pytest

from jarvis.clock import IST, FixedClock
from jarvis.tools.reminders import ReminderStore
from tests.helpers import run_tool


def test_add_due_and_done(tmp_path, clock):
    s = ReminderStore(tmp_path / "r.json", clock)
    r = s.add("Pay exam fee", "2026-11-18")
    assert r.due == "2026-11-18T09:00:00+05:30"  # date-only -> 09:00 IST
    assert s.due(timedelta(days=2)) == []
    assert [x.id for x in s.due(timedelta(days=3))] == [r.id]
    clock.advance(days=5)
    assert [x.id for x in s.due(timedelta(0))] == [r.id]  # overdue still shows
    assert s.mark_done(r.id)
    assert s.due(timedelta(days=30)) == []
    assert not s.mark_done("nope")


def test_times_and_timezones(tmp_path, clock):
    s = ReminderStore(tmp_path / "r.json", clock)
    assert s.add("a", "2026-11-20T18:30").due == "2026-11-20T18:30:00+05:30"
    assert s.add("b", "2026-11-20T13:00:00+00:00").due == "2026-11-20T18:30:00+05:30"


def test_persists_as_valid_json(tmp_path, clock):
    path = tmp_path / "r.json"
    ReminderStore(path, clock).add("Pay exam fee", "2026-11-18", source="Exam circular")
    again = ReminderStore(path, clock).list()
    assert [(r.text, r.source) for r in again] == [("Pay exam fee", "Exam circular")]
    assert json.loads(path.read_text())["reminders"][0]["text"] == "Pay exam fee"
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]  # no temp files left behind


@pytest.mark.parametrize(
    ("text", "due"),
    [("x", "2026-11-01"), ("x", "2026-11-15T09:00"), ("x", "next tuesday"), ("  ", "2026-12-01")],
)
def test_rejects_past_garbage_and_empty(tmp_path, clock, text, due):
    with pytest.raises(ValueError):
        ReminderStore(tmp_path / "r.json", clock).add(text, due)


def test_tool_links_reminder_to_a_cited_source(tools, tmp_path):
    _, ctx = run_tool(tools, "search_docs", query="examination fee")
    out, _ = run_tool(
        tools, "set_reminder", ctx=ctx, text="Pay exam fee", due="2026-11-19", source_n=1
    )
    assert out["ok"] and "jarvis due" in out["summary"]
    [saved] = ReminderStore(tmp_path / "reminders.json", FixedClock(datetime.now(IST))).list()
    assert saved.source.startswith("SAMPLE CIRCULAR")


def test_cli_due(tmp_path, monkeypatch, capsys, clock):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "SystemClock", lambda: clock)
    s = ReminderStore(tmp_path / "reminders.json", clock)
    soon = s.add("Pay exam fee", "2026-11-18")
    s.add("Scholarship form", "2026-12-30")
    clock.advance(days=4)  # now 2026-11-19: exam fee is overdue

    assert cli.main(["due"]) == 0
    out = capsys.readouterr().out
    assert "OVERDUE" in out and "Pay exam fee" in out and "Scholarship form" not in out

    assert cli.main(["due", "--all"]) == 0
    assert "Scholarship form" in capsys.readouterr().out

    assert cli.main(["due", "--done", soon.id]) == 0
    assert "done" in capsys.readouterr().out
    cli.main(["due"])
    assert "Nothing due" in capsys.readouterr().out
