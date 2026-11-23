"""Local, deterministic parsing of "when" phrases in reminder requests (no LLM involved).

parse_when("pay the fee tomorrow at 6pm", now) -> ("pay the fee", <tomorrow 18:00 IST>)
Understands: ISO dates (optionally with HH:MM), "20 Nov [2026]", "November 20[, 2026]",
today / tonight / tomorrow / day after tomorrow (before 4 am, "tomorrow" is the calendar day
that has just started), "in N minutes|hours|days|weeks",
"[on|next|this] monday", and "at 6pm" / "at 18:30" / "6:30 pm". Date only -> 09:00.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta

from jarvis.clock import IST, late_night

DEFAULT_TIME = time(9, 0)
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"

_ISO = re.compile(r"\b(?:on\s+|by\s+)?(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2}))?\b")
_D_MON = re.compile(rf"\b(?:on\s+|by\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON}(?:,?\s+(\d{{4}}))?\b",
                    re.I)  # fmt: skip
_MON_D = re.compile(rf"\b(?:on\s+|by\s+)?{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b",
                    re.I)  # fmt: skip
# Not "tomorrow's tests": a possessive describes the task, not when to remind.
_RELDAY = re.compile(r"\b(day\s+after\s+tomorrow|tomorrow|today|tonight)\b(?!['\u2019]s\b)", re.I)
_IN = re.compile(r"\bin\s+(\d{1,3}|an?|one)\s+(minute|min|hour|hr|day|week)s?\b", re.I)
_WEEKDAY = re.compile(r"\b(?:on\s+|next\s+|this\s+|coming\s+)?(" + "|".join(_DAYS) + r")\b", re.I)
_TIME = re.compile(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)(?=\W|$)"
                   r"|\bat\s+(\d{1,2}):(\d{2})\b|\bat\s+(\d{1,2})\b(?!\s*(?:%|st|nd|rd|th))",
                   re.I)  # fmt: skip


def _upcoming(month: int, day: int, year: int | None, today: date) -> date | None:
    try:
        d = date(year or today.year, month, day)
    except ValueError:
        return None
    if year is None and d < today:
        try:
            d = date(today.year + 1, month, day)
        except ValueError:
            return None
    return d


def parse_when(text: str, now: datetime) -> tuple[str, datetime | None]:
    now = now.astimezone(IST)
    today = now.date()
    spans: list[tuple[int, int]] = []
    day: date | None = None
    at: time | None = None
    exact: datetime | None = None
    tonight = False

    def take(m: re.Match) -> None:
        spans.append(m.span())

    if m := _ISO.search(text):
        day = _upcoming(int(m[2]), int(m[3]), int(m[1]), today)
        if m[4]:
            at = time(int(m[4]) % 24, int(m[5]))
        take(m)
    elif m := _D_MON.search(text):
        day = _upcoming(_MONTHS[m[2].lower()[:3]], int(m[1]), int(m[3]) if m[3] else None, today)
        take(m)
    elif m := _MON_D.search(text):
        day = _upcoming(_MONTHS[m[1].lower()[:3]], int(m[2]), int(m[3]) if m[3] else None, today)
        take(m)
    elif m := _RELDAY.search(text):
        word = m[1].lower()
        offset = 2 if word.startswith("day") else 1 if word == "tomorrow" else 0
        if offset and late_night(now):  # at 1 am, "tomorrow" is the day that just started
            offset -= 1
        day = today + timedelta(days=offset)
        tonight = word == "tonight"
        take(m)
    elif m := _IN.search(text):
        n = 1 if m[1].lower() in ("a", "an", "one") else int(m[1])
        unit = m[2].lower()
        delta = {"minute": timedelta(minutes=n), "min": timedelta(minutes=n),
                 "hour": timedelta(hours=n), "hr": timedelta(hours=n),
                 "day": timedelta(days=n), "week": timedelta(weeks=n)}[unit]  # fmt: skip
        exact = (now + delta).replace(second=0, microsecond=0)
        if unit in ("day", "week"):
            day, exact = exact.date(), None
        take(m)
    elif m := _WEEKDAY.search(text):
        ahead = (_DAYS.index(m[1].lower()) - today.weekday()) % 7 or 7
        day = today + timedelta(days=ahead)
        take(m)

    if at is None and exact is None and (m := _TIME.search(text)):
        if m[1]:
            hour, minute = int(m[1]) % 12, int(m[2] or 0)
            if m[3].lower().startswith("p"):
                hour += 12
        elif m[4]:
            hour, minute = int(m[4]), int(m[5])
        else:
            hour, minute = int(m[6]), 0
        if tonight and not m[3] and hour < 12:
            hour += 12  # "tonight at 9" is 21:00
        if hour < 24 and minute < 60:
            at = time(hour, minute)
            take(m)
    if tonight and at is None:
        at = time(20, 0)  # "tonight" alone

    rest = text
    for start, end in sorted(spans, reverse=True):
        rest = rest[:start] + " " + rest[end:]
    rest = re.sub(r"\s+", " ", rest).strip()
    rest = re.sub(r"^(?:to|about|that)\s+", "", rest, flags=re.I)
    rest = re.sub(r"\s+(?:on|at|by|in)$", "", rest, flags=re.I).strip(" ,.;:-")

    if exact is not None:
        return rest, exact
    if day is None and at is None:
        return rest, None
    if day is None:  # time only: today, or tomorrow if that time has passed
        day = today if datetime.combine(today, at, IST) > now else today + timedelta(days=1)
    return rest, datetime.combine(day, at or DEFAULT_TIME, IST)
