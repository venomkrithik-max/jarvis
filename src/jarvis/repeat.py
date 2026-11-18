"""Repeat rules for reminders (local, deterministic, no LLM).

A rule is stored as a short canonical spec on the reminder:
  daily | every N days | weekdays | weekends | weekly | monthly | mon,wed,fri | every N minutes
Phrases like "every weekday", "every other day", "every 2 hours", "on mondays" or
"every mon, wed and fri" parse to one of those. Repeats less than 5 minutes apart are refused.

next_occurrence() returns the first time strictly after `after`, so occurrences missed while
the Mac slept are skipped, not stacked up. Times keep the anchor's time of day (IST has no
daylight saving). A monthly rule keeps the anchor's day: Jan 31 -> Feb 28 -> Mar 31.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MIN_MINUTES = 5
_DAY = r"(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?"
_DAY_LIST = rf"{_DAY}(?:\s*(?:,\s*and|,|and|&)\s*{_DAY})*"
_PHRASE = re.compile(
    rf"\b(?:(?:every|each)\s+(?:other\s+day|\d+\s+(?:days?|hours?|hrs?|minutes?|mins?)\b"
    rf"|hour|day|weekday|week\s+day|weekend|week|month|{_DAY_LIST})"
    rf"|daily|hourly|weekly|monthly|on\s+(?:weekdays|weekends|{_DAY}s))\b",
    re.I,
)


@dataclass(frozen=True)
class Rule:
    spec: str
    days: int = 0  # every N days
    weekdays: frozenset[int] = frozenset()  # fixed days (0 = Monday)
    weekly: bool = False  # same weekday as the anchor
    monthly: bool = False
    minutes: int = 0  # fixed interval


def _day_index(token: str) -> int | None:
    t = token.lower().rstrip(".")
    for i, name in enumerate(WEEKDAYS):
        full = calendar.day_name[i].lower()
        if t in (name, full, full + "s", name + "s") or (len(t) >= 3 and full.startswith(t)):
            return i
    return None


def _days_rule(days: set[int]) -> Rule:
    if days == {0, 1, 2, 3, 4}:
        return Rule("weekdays", weekdays=frozenset(days))
    if days == {5, 6}:
        return Rule("weekends", weekdays=frozenset(days))
    return Rule(",".join(WEEKDAYS[i] for i in sorted(days)), weekdays=frozenset(days))


def parse_repeat(text: str) -> Rule | None:
    """A Rule for a repeat phrase or spec, None if it isn't one. ValueError if too frequent."""
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    s = re.sub(r"^(?:repeat(?:s|ing)?|recurring) ", "", s)
    if s in ("daily", "every day", "each day"):
        return Rule("daily", days=1)
    if s == "every other day":
        return Rule("every 2 days", days=2)
    if m := re.fullmatch(r"every (\d+) days?", s):
        n = int(m[1])
        return Rule("daily", days=1) if n == 1 else Rule(f"every {n} days", days=n) if n else None
    if s in ("weekdays", "every weekday", "every week day", "each weekday", "on weekdays"):
        return _days_rule({0, 1, 2, 3, 4})
    if s in ("weekends", "every weekend", "each weekend", "on weekends"):
        return _days_rule({5, 6})
    if s in ("weekly", "every week", "each week"):
        return Rule("weekly", weekly=True)
    if s in ("monthly", "every month", "each month"):
        return Rule("monthly", monthly=True)
    if s in ("hourly", "every hour", "each hour"):
        return Rule("every 60 minutes", minutes=60)
    if m := re.fullmatch(r"every (\d+) ?(hours?|hrs?|h|minutes?|mins?|m)", s):
        n = int(m[1]) * (60 if m[2].startswith("h") else 1)
        if n < MIN_MINUTES:
            raise ValueError(f"Repeats must be at least {MIN_MINUTES} minutes apart.")
        return Rule(f"every {n} minutes", minutes=n)
    body = re.sub(r"^(?:every|each|on) ", "", s)
    tokens = [t for t in re.split(r"\s*(?:,|\band\b|&)\s*|\s+", body) if t]
    days = {_day_index(t) for t in tokens}
    if tokens and None not in days:
        return _days_rule(days)  # type: ignore[arg-type]
    return None


def label(spec: str) -> str:
    rule = parse_repeat(spec)
    if rule is None:
        return spec
    if rule.minutes:
        if rule.minutes % 60 == 0:
            hours = rule.minutes // 60
            return "every hour" if hours == 1 else f"every {hours} hours"
        return f"every {rule.minutes} minutes"
    if rule.days:
        return "every day" if rule.days == 1 else f"every {rule.days} days"
    if rule.weekly:
        return "every week"
    if rule.monthly:
        return "every month"
    if rule.spec == "weekdays":
        return "every weekday"
    if rule.spec == "weekends":
        return "every weekend"
    return "every " + ", ".join(_NAMES[i] for i in sorted(rule.weekdays))


def _month_add(d: date, months: int, day: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def next_occurrence(rule: Rule, anchor: datetime, after: datetime) -> datetime:
    """The first occurrence strictly after `after` (never before the anchor)."""
    if after < anchor:
        return first_occurrence(rule, anchor)
    if rule.minutes:
        step = timedelta(minutes=rule.minutes)
        return anchor + step * (int((after - anchor) / step) + 1)
    if rule.days:
        step = timedelta(days=rule.days)
        cand = anchor + step * ((after.date() - anchor.date()).days // rule.days)
        while cand <= after:
            cand += step
        return cand
    if rule.monthly:
        months = (after.year - anchor.year) * 12 + after.month - anchor.month
        for k in range(max(0, months - 1), months + 3):
            cand = datetime.combine(_month_add(anchor.date(), k, anchor.day), anchor.timetz())
            if cand > after:
                return cand
    days = rule.weekdays or frozenset({anchor.weekday()})
    for i in range(8):
        cand = datetime.combine(after.date() + timedelta(days=i), anchor.timetz())
        if cand > after and cand.weekday() in days:
            return cand
    raise AssertionError("unreachable: some weekday matches within 8 days")


def first_occurrence(rule: Rule, start: datetime) -> datetime:
    """`start` if it fits the rule, else the next time that does."""
    if rule.weekdays and start.weekday() not in rule.weekdays:
        return next_occurrence(rule, start, start)
    return start


def find_repeat(text: str) -> tuple[str, str | None]:
    """Pull a repeat phrase out of a reminder request: (the rest, canonical spec or None)."""
    for m in _PHRASE.finditer(text):
        rule = parse_repeat(m.group(0))  # ValueError (too frequent) goes to the caller
        if rule is not None:
            rest = (text[: m.start()] + " " + text[m.end() :]).strip()
            return re.sub(r"\s+", " ", rest).strip(" ,"), rule.spec
    return text, None
