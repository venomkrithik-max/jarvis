"""Injectable clocks. India has no DST, so a fixed +05:30 offset is exact."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Protocol

IST = timezone(timedelta(hours=5, minutes=30), "IST")

# The user's day turns over at 4 am, not midnight: at 1 am you're still in "tonight", and
# "tomorrow" means the day that has just started on the calendar.
DAY_STARTS_HOUR = 4


def user_day(now: datetime) -> date:
    """The day the user is living in: before 4 am it's still the previous calendar day."""
    return (now.astimezone(IST) - timedelta(hours=DAY_STARTS_HOUR)).date()


def late_night(now: datetime) -> bool:
    return now.astimezone(IST).hour < DAY_STARTS_HOUR


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(IST)


class FixedClock:
    """A clock that only moves when told to (tests, evals, replay)."""

    def __init__(self, at: datetime) -> None:
        self._now = at if at.tzinfo else at.replace(tzinfo=IST)

    def now(self) -> datetime:
        return self._now

    def advance(self, **kwargs: float) -> None:
        self._now += timedelta(**kwargs)
