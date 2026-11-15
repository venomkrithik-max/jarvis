"""Local reminder-date parsing (no LLM). Clock: Sunday 2026-11-15 10:00 IST."""

from datetime import datetime

import pytest

from jarvis.clock import IST
from jarvis.when import parse_when

NOW = datetime(2026, 11, 15, 10, 0, tzinfo=IST)


@pytest.mark.parametrize(
    ("text", "what", "due"),
    [
        ("to pay the exam fee on 2026-11-19", "pay the exam fee", "2026-11-19 09:00"),
        ("pay fee 2026-11-19 18:30", "pay fee", "2026-11-19 18:30"),
        ("tomorrow at 6pm to call home", "call home", "2026-11-16 18:00"),
        ("to submit the record on 20 Nov", "submit the record", "2026-11-20 09:00"),
        ("about the viva on 3rd December 2026 at 10:30 am", "the viva", "2026-12-03 10:30"),
        ("to renew bus pass on January 5", "renew bus pass", "2027-01-05 09:00"),  # next year
        ("to drink water in 2 hours", "drink water", "2026-11-15 12:00"),
        ("to revise DBMS in 3 days", "revise DBMS", "2026-11-18 09:00"),
        ("to call the warden tonight", "call the warden", "2026-11-15 20:00"),
        ("to buy notebooks on friday", "buy notebooks", "2026-11-20 09:00"),
        ("to go to the gym next sunday", "go to the gym", "2026-11-22 09:00"),  # not today
        ("to stretch at 8am", "stretch", "2026-11-16 08:00"),  # 8am already passed today
        ("to take medicine at 21:00", "take medicine", "2026-11-15 21:00"),
        ("day after tomorrow to pay rent", "pay rent", "2026-11-17 09:00"),
    ],
)
def test_parse_when(text, what, due):
    got_what, got_due = parse_when(text, NOW)
    assert got_what == what
    assert got_due.strftime("%Y-%m-%d %H:%M") == due and got_due.utcoffset() == IST.utcoffset(None)


def test_no_when_returns_none():
    assert parse_when("to call home", NOW) == ("call home", None)


def test_invalid_date_is_not_a_date():
    assert parse_when("to x on 2026-02-30", NOW)[1] is None
