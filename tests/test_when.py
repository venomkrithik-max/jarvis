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
        ("tonight at 8 PM to revise ML-II", "revise ML-II", "2026-11-15 20:00"),
        ("tonight at 10:30pm to pack", "pack", "2026-11-15 22:30"),  # not the 20:00 default
        ("to call home tonight at 9", "call home", "2026-11-15 21:00"),
        (
            "at 8pm to revise for tomorrow's tests",
            "revise for tomorrow's tests",
            "2026-11-15 20:00",
        ),  # possessive is not the date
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


# ---- the CLI y/N prompt -----------------------------------------------------------------------


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_cli_confirm_treats_ctrl_d_or_ctrl_c_as_no(monkeypatch, exc):
    from types import SimpleNamespace

    from jarvis import cli

    def boom(prompt):
        raise exc

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", boom)
    call = SimpleNamespace(name="set_reminder", arguments={"text": "x"})
    assert cli._cli_confirm(False)(call, None) is False


# ---- 4 am turnover ----------------------------------------------------------------------------

LATE = datetime(2026, 11, 24, 0, 40, tzinfo=IST)  # 00:40 on Tuesday: still Monday night


@pytest.mark.parametrize(
    ("text", "due"),
    [
        ("tomorrow at 8am to revise ML-II", "2026-11-24 08:00"),  # the day that just started
        ("day after tomorrow to pay rent", "2026-11-25 09:00"),
        ("today at 6pm to call home", "2026-11-24 18:00"),  # calendar today is unchanged
    ],
)
def test_before_4am_tomorrow_means_the_day_that_just_started(text, due):
    assert parse_when(text, LATE)[1].strftime("%Y-%m-%d %H:%M") == due


def test_after_4am_tomorrow_is_the_next_day_again():
    early = datetime(2026, 11, 24, 4, 0, tzinfo=IST)
    assert parse_when("tomorrow at 8am to x", early)[1].strftime("%Y-%m-%d") == "2026-11-25"


def test_live_state_tells_the_model_about_late_night():
    from jarvis.agent.loop import live_state
    from jarvis.clock import FixedClock

    late = live_state(FixedClock(LATE))
    assert "after midnight" in late and "Tuesday 2026-11-24" in late
    assert "after midnight" not in live_state(FixedClock(NOW))
