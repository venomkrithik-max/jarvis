"""Snooze: when it should come back, and which reminder "snooze" means."""

from datetime import datetime

import pytest

from jarvis.clock import IST
from jarvis.snooze import SNOOZE_WINDOW, parse_snooze

NOW = datetime(2026, 11, 15, 10, 0, tzinfo=IST)
DUE = datetime(2026, 11, 15, 9, 45, tzinfo=IST)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "2026-11-15 10:10"),  # default: 10 minutes
        ("10 minutes", "2026-11-15 10:10"), ("15 min", "2026-11-15 10:15"),
        ("20m", "2026-11-15 10:20"), ("an hour", "2026-11-15 11:00"),
        ("2 hours", "2026-11-15 12:00"), ("for 30 minutes", "2026-11-15 10:30"),
        ("until 6pm", "2026-11-15 18:00"), ("till 18:30", "2026-11-15 18:30"),
        ("tonight", "2026-11-15 20:00"),
        ("tomorrow", "2026-11-16 09:45"),  # same time as it was due, next day
        ("tomorrow at 8am", "2026-11-16 08:00"),
    ],
)  # fmt: skip
def test_parse_snooze(text, expected):
    assert parse_snooze(text, NOW, DUE).strftime("%Y-%m-%d %H:%M") == expected


@pytest.mark.parametrize("text", ["blah", "until yesterday", "-5 minutes"])
def test_unreadable_snooze(text):
    assert parse_snooze(text, NOW, DUE) is None


def test_window_is_a_couple_of_hours():
    assert SNOOZE_WINDOW.total_seconds() == 2 * 3600
