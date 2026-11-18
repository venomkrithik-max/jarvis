"""Repeat rules: parsing, next occurrence (missed ones are skipped, not stacked), and finding the
repeat phrase in a reminder request. Clock: Sunday 2026-11-15 10:00 IST."""

from datetime import datetime

import pytest

from jarvis.clock import IST
from jarvis.repeat import find_repeat, first_occurrence, label, next_occurrence, parse_repeat


def at(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=IST)


@pytest.mark.parametrize(
    ("text", "spec"),
    [
        ("daily", "daily"), ("every day", "daily"), ("each day", "daily"),
        ("every other day", "every 2 days"), ("every 3 days", "every 3 days"),
        ("weekdays", "weekdays"), ("every weekday", "weekdays"), ("on weekdays", "weekdays"),
        ("weekends", "weekends"), ("every weekend", "weekends"),
        ("weekly", "weekly"), ("every week", "weekly"),
        ("every monday", "mon"), ("on mondays", "mon"),
        ("every mon, wed and fri", "mon,wed,fri"), ("every Tuesday and Thursday", "tue,thu"),
        ("monthly", "monthly"), ("every month", "monthly"),
        ("hourly", "every 60 minutes"), ("every hour", "every 60 minutes"),
        ("every 2 hours", "every 120 minutes"), ("every 30 minutes", "every 30 minutes"),
        ("every 90 mins", "every 90 minutes"),
    ],
)  # fmt: skip
def test_parse_repeat(text, spec):
    assert parse_repeat(text).spec == spec
    assert parse_repeat(spec).spec == spec  # canonical specs parse to themselves


@pytest.mark.parametrize("text", ["", "tomorrow", "every", "every blue moon", "sometimes"])
def test_not_a_repeat(text):
    assert parse_repeat(text) is None


def test_too_frequent_is_refused():
    with pytest.raises(ValueError, match="5 minutes"):
        parse_repeat("every 2 minutes")


@pytest.mark.parametrize(
    ("spec", "label_text"),
    [("daily", "every day"), ("weekdays", "every weekday"), ("mon,wed,fri", "every Mon, Wed, Fri"),
     ("every 120 minutes", "every 2 hours"), ("every 30 minutes", "every 30 minutes"),
     ("every 2 days", "every 2 days"), ("weekly", "every week"), ("monthly", "every month")],
)  # fmt: skip
def test_labels(spec, label_text):
    assert label(spec) == label_text


@pytest.mark.parametrize(
    ("spec", "anchor", "after", "expected"),
    [
        ("daily", "2026-11-15 09:00", "2026-11-15 09:00", "2026-11-16 09:00"),  # strictly after
        ("daily", "2026-11-15 09:00", "2026-11-18 14:00", "2026-11-19 09:00"),  # missed: skipped
        ("weekdays", "2026-11-16 09:00", "2026-11-20 09:30", "2026-11-23 09:00"),  # Fri -> Mon
        ("weekends", "2026-11-21 10:00", "2026-11-21 10:00", "2026-11-22 10:00"),
        ("weekly", "2026-11-17 18:00", "2026-11-17 18:00", "2026-11-24 18:00"),
        ("mon,wed,fri", "2026-11-16 07:00", "2026-11-16 08:00", "2026-11-18 07:00"),
        ("every 2 days", "2026-11-15 09:00", "2026-11-16 12:00", "2026-11-17 09:00"),
        ("every 120 minutes", "2026-11-15 10:00", "2026-11-15 23:30", "2026-11-16 00:00"),
        ("monthly", "2026-01-31 09:00", "2026-01-31 09:00", "2026-02-28 09:00"),  # clamped
        ("monthly", "2026-01-31 09:00", "2026-02-28 09:00", "2026-03-31 09:00"),  # day kept
    ],
)
def test_next_occurrence(spec, anchor, after, expected):
    assert next_occurrence(parse_repeat(spec), at(anchor), at(after)) == at(expected)


def test_first_occurrence_aligns_to_the_rule():
    sat = at("2026-11-21 09:00")
    assert first_occurrence(parse_repeat("weekdays"), sat) == at("2026-11-23 09:00")
    assert first_occurrence(parse_repeat("daily"), sat) == sat
    assert first_occurrence(parse_repeat("mon"), sat) == at("2026-11-23 09:00")


@pytest.mark.parametrize(
    ("text", "rest", "spec"),
    [
        ("to stretch every weekday at 9am", "to stretch at 9am", "weekdays"),
        ("to call mom every sunday at 6pm", "to call mom at 6pm", "sun"),
        ("to drink water every 2 hours", "to drink water", "every 120 minutes"),
        ("daily at 7am to take vitamins", "at 7am to take vitamins", "daily"),
        ("to water the plants every other day", "to water the plants", "every 2 days"),
        ("to pay rent on 2026-12-01 monthly", "to pay rent on 2026-12-01", "monthly"),
        ("to call home tomorrow at 6pm", "to call home tomorrow at 6pm", None),
    ],
)
def test_find_repeat(text, rest, spec):
    got_rest, got_spec = find_repeat(text)
    assert (got_rest, got_spec) == (rest, spec)
