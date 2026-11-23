"""Visual answers: extraction (timeline, chart, to-do), choosing one for a reply, layout, and
drawing to PNG with our own code."""

from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from jarvis.visuals import (
    chart_from_text,
    layout_chart,
    layout_list,
    layout_timeline,
    timeline_from_text,
    timeline_hours,
    todo_list,
    visual_for,
)

TIMETABLE = """# Improvement tests
## Tuesday, 24 Nov 2026
- 9:30 AM to 11:00 AM: Deep Learning and Reinforcement Learning (BAI701)
- 11:30 AM to 1:00 PM: Machine Learning-II (BAI702)
## Wednesday, 25 Nov 2026
- 9:30 AM to 11:00 AM: Data Security and Privacy (BAD703)
- 11:30 AM to 1:00 PM: no test
- 2:30 PM to 4:00 PM: Big Data Analytics (BCS714D)
"""


def test_timeline_reads_days_and_time_slots_and_skips_empty_ones():
    v = timeline_from_text(TIMETABLE, "Tests")
    assert v.kind == "timeline" and len(v.events) == 4
    first, last = v.events[0], v.events[-1]
    assert first.start == datetime(2026, 11, 24, 9, 30) and first.end.hour == 11
    assert last.label == "Big Data Analytics (BCS714D)" and last.start.hour == 14  # 2:30 PM
    assert all("no test" not in e.label for e in v.events)


def test_timeline_needs_two_events_and_a_day():
    assert timeline_from_text("- 9:30 AM to 11:00 AM: orphan slot, no day") is None
    assert timeline_from_text("## 24 Nov 2026\n- 9:30 AM to 11:00 AM: just one") is None


def test_chart_needs_two_numbers_with_the_same_unit():
    v = chart_from_text("Balanced accuracy: 70.9%\nReal photos called AI: 29.1%")
    assert [(b.label, b.value, b.unit) for b in v.bars] == [
        ("Balanced accuracy", 70.9, "%"), ("Real photos called AI", 29.1, "%")]  # fmt: skip
    assert chart_from_text("only: 1") is None
    assert chart_from_text("loss: 1.7\nsize: 148 MB") is None  # mixed units


def test_todo_list_open_first_soonest_first():
    tasks = [NS(text="Print hall ticket", due_at=None, done=True),
             NS(text="Revise DL", due_at=datetime(2026, 11, 23, 20), done=False)]  # fmt: skip
    rem = [NS(text="Pack calculator", due_at=datetime(2026, 11, 25, 8), done=False)]
    v = todo_list(tasks, rem)
    assert [i.text for i in v.items] == ["Revise DL", "Pack calculator", "Print hall ticket"]
    assert v.items[-1].done and todo_list([], []) is None


def test_visual_for_picks_a_timeline_from_the_cited_note(tmp_path):
    (tmp_path / "t.md").write_text(TIMETABLE)
    reply = NS(mode="docs", text="Your tests are ... [1]",
               citations=[NS(source="t.md", title="Timetable")])  # fmt: skip
    v = visual_for("What tests do I have on Wednesday?", reply, tmp_path)
    assert v.kind == "timeline" and v.title == "Timetable"


def test_visual_for_never_reads_outside_the_notes_folder(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (tmp_path / "secret.md").write_text(TIMETABLE)
    reply = NS(mode="docs", text="x", citations=[NS(source="../secret.md", title="x")])
    assert visual_for("when are my tests?", reply, notes) is None


def test_visual_for_chart_from_reply_numbers_and_tasks_list():
    reply = NS(mode="docs", text="Served: 47.6%\nv3: 29.1%", citations=[])
    assert visual_for("how did v3 do?", reply, None).kind == "chart"
    tasks = [NS(text="Revise", due_at=None, done=False)]
    assert (
        visual_for("what are my tasks?", NS(mode="personal", text="..."), None, tasks).kind
        == "list"
    )
    assert visual_for("hello", NS(mode="general", text="Hi!", citations=[]), None) is None


def test_layouts_stay_inside_the_canvas():
    w, h = 420, 300
    todo = todo_list([NS(text="x", due_at=None, done=False)], [])
    chart = chart_from_text("alpha: 1\nbeta: 3\ngamma: 2")
    timeline = timeline_from_text(TIMETABLE)
    for marks in (layout_chart(chart, w, h), layout_timeline(timeline, w, h),
                  layout_list(todo, w, h)):  # fmt: skip
        assert marks
        for m in marks:
            assert (
                m.x >= 0 and m.x + m.w <= w + 60 and m.y >= 0 and m.y + m.h <= h
            )  # value text may overhang


def test_chart_bars_are_proportional_and_timeline_puts_earlier_higher():
    bars = layout_chart(chart_from_text("alpha: 1\nbeta: 2"), 420, 200)
    assert abs(bars[1].w - 2 * bars[0].w) < 1
    tl = layout_timeline(timeline_from_text(TIMETABLE), 600, 360)
    morning = next(m for m in tl if m.value.startswith("09:30"))
    afternoon = next(m for m in tl if m.value.startswith("14:30"))
    assert morning.y > afternoon.y
    hours = timeline_hours(timeline_from_text(TIMETABLE), 600, 360)
    assert hours[0][1] == "10:00" and hours[-1][1] == "16:00"


def test_render_png_draws_each_kind(tmp_path):
    pytest.importorskip("AppKit")
    from jarvis.companion.visual_view import render_png

    kinds = {
        "chart": chart_from_text("alpha: 1\nbeta: 2"),
        "timeline": timeline_from_text(TIMETABLE),
        "list": todo_list([NS(text="x", due_at=None, done=True)], []),
    }
    for name, v in kinds.items():
        out = render_png(v, tmp_path / f"{name}.png")
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 2000


def test_engine_shows_a_visual_after_the_answer_and_survives_a_bad_one():
    from tests.test_companion import make

    e, out, _ = make()
    shown = []
    e.visualize, e.show_visual = (lambda q, r: "VISUAL"), shown.append
    e.submit_text("what tests do I have on Wednesday?")
    assert shown == ["VISUAL"]

    def broken(q, r):
        raise ValueError("bad note")

    e.visualize = broken
    e.submit_text("again")
    assert out[-1].startswith("[general] answer to again")  # the answer still arrived


def test_cli_show_timeline_writes_a_png(tmp_path, monkeypatch, capsys):
    pytest.importorskip("AppKit")
    from jarvis import cli

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "tests.md").write_text(TIMETABLE)
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_NOTES_DIR", str(notes))
    assert cli.main(["show", "timeline", "tests.md"]) == 0
    assert (tmp_path / "data" / "visuals" / "timeline.png").exists()
    assert cli.main(["show", "tasks"]) == 1 and "No open tasks" in capsys.readouterr().out
