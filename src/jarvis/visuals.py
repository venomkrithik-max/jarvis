"""Visual answers: a bar chart from numbers, a timeline from dated events, a to-do list.

Pure logic here (what to show, and where each mark goes); `companion/visual_view.py` paints it
with AppKit, our own drawing code. Nothing leaves the Mac: the data is the reply, the notes it
cited (read from the notes folder on disk) or your local tasks and reminders.

- timeline_from_text: day headings ("## Tuesday, 24 Nov 2026") + timed lines
  ("- 9:30 AM to 11:00 AM: Deep Learning (BAI701)"); "no test" slots are skipped.
- chart_from_text: lines like "Balanced accuracy: 70.9%" or "train loss = 1.73" (2+ needed).
- todo_list: open tasks and reminders, soonest first, done items ticked.
- visual_for: picks one for a reply (schedule question -> timeline of the cited note, a list
  of tasks -> to-do, several numbers -> chart), or None.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path

__all__ = [
    "Bar", "Event", "Item", "Visual", "chart_from_text", "layout_chart", "layout_list",
    "layout_timeline", "timeline_from_text", "todo_list", "visual_for",
]  # fmt: skip

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_DAY = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
    r"(?:,?\s+(\d{4}))?\b", re.I)  # fmt: skip
_CLOCK = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?"
_SLOT = re.compile(rf"{_CLOCK}\s*(?:to|-|–|until)\s*{_CLOCK}\s*[:\-–]\s*(.+)", re.I)
_AT = re.compile(rf"^\s*[-*•]?\s*{_CLOCK}\s*[:\-–]\s*(.+)", re.I)
_NUMBER_LINE = re.compile(
    r"^\s*[-*•]?\s*(?P<label>[A-Za-z][^:=\n]{1,40}?)\s*[:=]\s*(?P<num>-?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|ms|s|min|h|MB|GB|GiB|MiB|k|M)?\s*(?:[(,.;].*)?$")  # fmt: skip
_EMPTY_SLOT = re.compile(r"^\s*(?:no\s+(?:test|class|exam)|free|break|none)\b", re.I)
_SCHEDULE_Q = re.compile(
    r"\b(?:tests?|exams?|timetable|schedule|classes|when|which day|"
    r"tomorrow|today|monday|tuesday|wednesday|thursday|friday)\b",
    re.I,
)
_TASKS_Q = re.compile(r"\b(?:tasks?|to-?dos?|plan|reminders?|what'?s on my)\b", re.I)


@dataclass(frozen=True)
class Bar:
    label: str
    value: float
    unit: str = ""


@dataclass(frozen=True)
class Event:
    start: datetime
    end: datetime | None
    label: str


@dataclass(frozen=True)
class Item:
    text: str
    when: str = ""
    done: bool = False


@dataclass
class Visual:
    kind: str  # chart | timeline | list
    title: str
    bars: list[Bar] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)


# ---- extraction -------------------------------------------------------------------------------


def _clock(h: str, m: str | None, ampm: str | None, hint: str | None = None) -> time | None:
    hour, minute = int(h), int(m or 0)
    ampm = (ampm or hint or "").lower()
    if ampm == "pm" and hour < 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    return time(hour, minute) if hour < 24 and minute < 60 else None


def timeline_from_text(
    text: str, title: str = "Timeline", year: int | None = None
) -> Visual | None:
    day: date | None = None
    events: list[Event] = []
    for line in text.splitlines():
        if (m := _DAY.search(line)) and not _SLOT.search(line):
            y = int(m[3]) if m[3] else (year or datetime.now().year)
            try:
                day = date(y, _MONTHS[m[2].lower()[:3]], int(m[1]))
            except ValueError:
                day = None
            continue
        if day is None:
            continue
        if s := _SLOT.search(line):
            label = s[7].strip(" .")
            if _EMPTY_SLOT.match(label):
                continue
            end_t = _clock(s[4], s[5], s[6])
            start_t = _clock(s[1], s[2], s[3], hint=s[6])  # "9:30 to 11:00 AM"
            if start_t and end_t:
                events.append(Event(datetime.combine(day, start_t), datetime.combine(day, end_t),
                                    label))  # fmt: skip
        elif a := _AT.match(line):
            t = _clock(a[1], a[2], a[3])
            if t and a[3]:  # a bare number isn't a time
                events.append(Event(datetime.combine(day, t), None, a[4].strip(" .")))
    if len(events) < 2:
        return None
    return Visual("timeline", title, events=sorted(events, key=lambda e: e.start))


def chart_from_text(text: str, title: str = "Numbers") -> Visual | None:
    bars = []
    for line in text.splitlines():
        if (m := _NUMBER_LINE.match(line)) and not _DAY.search(m["label"]):
            bars.append(Bar(m["label"].strip(" -*"), float(m["num"]), m["unit"] or ""))
    units = {b.unit for b in bars}
    if len(bars) < 2 or len(units) > 1:  # mixed units don't share an axis
        return None
    return Visual("chart", title, bars=bars[:12])


def todo_list(tasks, reminders, title: str = "To do") -> Visual | None:
    """From memory tasks (text, done, due_at) and reminders (text, due_at, done)."""
    items = []
    for t in tasks:
        due = getattr(t, "due_at", None)
        items.append((due or datetime.max, Item(t.text, f"{due:%a %d %b}" if due else "",
                                                bool(getattr(t, "done", False)))))  # fmt: skip
    for r in reminders:
        items.append((r.due_at, Item(r.text, f"{r.due_at:%a %d %b %H:%M}",
                                     bool(getattr(r, "done", False)))))  # fmt: skip
    if not items:
        return None
    items.sort(key=lambda x: (x[1].done, x[0].replace(tzinfo=None)))
    return Visual("list", title, items=[i for _, i in items][:12])


def visual_for(
    question: str, reply, notes_dir: Path | None, tasks=(), reminders=()
) -> Visual | None:
    """One visual for this reply, or None. Reads only cited notes from the local notes folder."""
    mode = str(getattr(reply, "mode", ""))
    if mode == "personal" and _TASKS_Q.search(question):
        return todo_list(tasks, reminders)
    cited = []
    if notes_dir is not None:
        root = Path(notes_dir).resolve()
        for c in getattr(reply, "citations", []) or []:
            path = (root / c.source).resolve()
            if path.is_relative_to(root) and path.is_file() and path.suffix in (".md", ".txt"):
                cited.append((c.title or path.stem, path.read_text(errors="replace")))
    if _SCHEDULE_Q.search(question):
        for title, text in cited:
            if v := timeline_from_text(text, title):
                return v
    if v := chart_from_text(getattr(reply, "text", "") or ""):
        return v
    for title, text in cited:
        if v := chart_from_text(text, title):
            return v
    return None


# ---- layout (points; origin bottom-left like AppKit) --------------------------------------------

PAD = 16
HEADER = 30


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    w: float
    h: float
    label: str = ""
    value: str = ""
    extra: str = ""


def _fmt(v: float, unit: str) -> str:
    s = f"{v:.0f}" if v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")
    return s + unit


def layout_chart(v: Visual, w: float, h: float) -> list[Mark]:
    """Horizontal bars, labels on the left, values at the bar ends. Zero is the left edge."""
    n = len(v.bars)
    if not n:
        return []
    top = h - HEADER - PAD
    row = min(34.0, (top - PAD) / n)
    label_w = min(170.0, w * 0.38)
    span = w - 2 * PAD - label_w - 56
    hi = max(max(b.value for b in v.bars), 0) or 1.0
    marks = []
    for i, b in enumerate(v.bars):
        y = top - (i + 1) * row
        bw = max(2.0, span * max(b.value, 0) / hi)
        marks.append(
            Mark(PAD + label_w, y + row * 0.18, bw, row * 0.64, b.label, _fmt(b.value, b.unit))
        )
    return marks


def layout_timeline(v: Visual, w: float, h: float) -> list[Mark]:
    """One column per day, events as blocks placed by time of day (earliest at the top)."""
    days = sorted({e.start.date() for e in v.events})
    if not days:
        return []
    start_min = min(e.start.hour * 60 + e.start.minute for e in v.events)
    end_min = max(((e.end or e.start).hour * 60 + (e.end or e.start).minute) for e in v.events)
    end_min = max(end_min, start_min + 60)
    col_w = (w - 2 * PAD - 44) / len(days)
    top, bottom = h - HEADER - PAD - 18, PAD
    scale = (top - bottom) / (end_min - start_min)
    marks = []
    for e in v.events:
        col = days.index(e.start.date())
        s = e.start.hour * 60 + e.start.minute
        f = (e.end.hour * 60 + e.end.minute) if e.end else s + 30
        y_top = top - (s - start_min) * scale
        y_bot = top - (f - start_min) * scale
        x = PAD + 44 + col * col_w + 4
        when = f"{e.start:%H:%M}" + (f"–{e.end:%H:%M}" if e.end else "")
        marks.append(Mark(x, y_bot, col_w - 8, max(14.0, y_top - y_bot), e.label, when,
                          f"{e.start:%a %d %b}"))  # fmt: skip
    return marks


def layout_list(v: Visual, w: float, h: float) -> list[Mark]:
    top = h - HEADER - PAD
    row = min(30.0, (top - PAD) / max(1, len(v.items)))
    return [
        Mark(
            PAD, top - (i + 1) * row, w - 2 * PAD, row, it.text, it.when, "done" if it.done else ""
        )
        for i, it in enumerate(v.items)
    ]


def timeline_hours(v: Visual, w: float, h: float) -> list[tuple[float, str]]:
    """(y, "09:00") marks for each whole hour in the timeline's range, for the left gutter."""
    if not v.events:
        return []
    start_min = min(e.start.hour * 60 + e.start.minute for e in v.events)
    end_min = max(((e.end or e.start).hour * 60 + (e.end or e.start).minute) for e in v.events)
    end_min = max(end_min, start_min + 60)
    top, bottom = h - HEADER - PAD - 18, PAD
    scale = (top - bottom) / (end_min - start_min)
    first = -(-start_min // 60) * 60
    return [
        (top - (m - start_min) * scale, f"{m // 60:02d}:00") for m in range(first, end_min + 1, 60)
    ]
