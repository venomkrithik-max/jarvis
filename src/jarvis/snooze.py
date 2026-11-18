"""Snooze: when a reminder that just went off should come back.

parse_snooze("10 minutes" | "an hour" | "until 6pm" | "tonight" | "tomorrow [at 8am]" | "",
             now, due) -> datetime or None. Empty means 10 minutes. "tomorrow" alone keeps the
reminder's own time of day. Anything unreadable, or not in the future, gives None.
"Snooze" with no id means the reminder that last went off, if that was within SNOOZE_WINDOW.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from jarvis.when import parse_when

SNOOZE_WINDOW = timedelta(hours=2)
DEFAULT_SNOOZE = timedelta(minutes=10)
_DURATION = re.compile(r"^(?:for\s+)?(\d{1,3}|an?|one)\s*(m|mins?|minutes?|h|hrs?|hours?)$")


def parse_snooze(text: str, now: datetime, due: datetime) -> datetime | None:
    s = re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .!")
    if not s:
        return now + DEFAULT_SNOOZE
    if m := _DURATION.match(s):
        n = 1 if m[1] in ("a", "an", "one") else int(m[1])
        delta = timedelta(hours=n) if m[2].startswith("h") else timedelta(minutes=n)
        return now + delta if n > 0 else None
    s = re.sub(r"^(?:until|till|til|to)\s+", "", s)
    if s == "tomorrow":
        return datetime.combine(now.date() + timedelta(days=1), due.timetz())
    if re.fullmatch(r"\d{1,2}(?::\d{2})?", s):
        s = f"at {s}"
    rest, when = parse_when(s, now)
    if when is None or rest or when <= now:
        return None
    return when
