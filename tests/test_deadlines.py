from datetime import date, datetime

import pytest

from jarvis.clock import IST, FixedClock
from jarvis.tools.deadlines import extract_deadlines, find_dates
from tests.helpers import run_tool


@pytest.mark.parametrize(
    "text",
    [
        "20 November 2026",
        "20th Nov 2026",
        "20-Nov-2026",
        "November 20, 2026",
        "Nov. 20th 2026",
        "20/11/2026",
        "20-11-2026",
        "20.11.2026",
    ],
)
def test_find_dates_formats(text):
    assert [d for d, _ in find_dates(f"Pay by {text}.")] == [date(2026, 11, 20)]


@pytest.mark.parametrize("text", ["31/02/2026", "Rs 2,50,000", "version 1.2.2026x", "13/13/2026"])
def test_find_dates_rejects_non_dates(text):
    assert find_dates(text) == []


def test_only_deadline_sentences_count():
    text = "The scheme was launched on 1 June 2020. The last date to apply is 31 December 2026."
    assert extract_deadlines(text) == [
        (date(2026, 12, 31), "The last date to apply is 31 December 2026.")
    ]


def test_tracker_on_corpus(tools):
    out, ctx = run_tool(tools, "deadline_tracker")
    assert out["today"] == "2026-11-15"
    assert [(d["date"], d["days_left"]) for d in out["deadlines"]] == [
        ("2026-11-20", 5),
        ("2026-11-27", 12),
        ("2026-12-31", 46),
        ("2027-01-15", 61),
    ]
    first = out["deadlines"][0]
    assert ctx.ledger.get(first["n"]).source == "sample_circular.txt"
    assert "without fine" in first["what"]
    assert f"[{first['n']}]" in out["summary"]


def test_tracker_window_and_past(make_tools):
    registry = make_tools(FixedClock(datetime(2026, 11, 25, 9, 0, tzinfo=IST)))
    out, _ = run_tool(registry, "deadline_tracker", within_days=30)
    assert [d["date"] for d in out["deadlines"]] == ["2026-11-27"]
    out, _ = run_tool(registry, "deadline_tracker", within_days=30, include_past=True)
    past = out["deadlines"][0]
    assert (past["date"], past["days_left"], past["status"]) == ("2026-11-20", -5, "past")


def test_tracker_nothing_found(make_tools):
    registry = make_tools(FixedClock(datetime(2030, 1, 1, tzinfo=IST)))
    out, _ = run_tool(registry, "deadline_tracker")
    assert out["deadlines"] == [] and "No upcoming" in out["summary"]


def test_generic_scan_ignores_cutoff_but_topic_query_respects_it(indexed_store, clock, tmp_path):
    from jarvis.llm.fake import FakeProvider
    from jarvis.tools import create_tools

    strict = create_tools(
        indexed_store,
        clock,
        FakeProvider(),
        profile_path=tmp_path / "p.json",
        reminders_path=tmp_path / "r.json",
        max_distance=0.8,
    )
    everything, _ = run_tool(strict, "deadline_tracker")
    assert len(everything["deadlines"]) == 4
    focused, ctx = run_tool(strict, "deadline_tracker", query="examination fee")
    assert [d["date"] for d in focused["deadlines"]] == ["2026-11-20", "2026-11-27"]
    assert {c.source for c in ctx.ledger.all()} == {"sample_circular.txt"}
