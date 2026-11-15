"""deadline_tracker: find deadline-like dates in the docs, relative to the injected clock."""

from __future__ import annotations

import re
from datetime import date

from jarvis.clock import Clock
from jarvis.llm.base import ToolSpec
from jarvis.rag.store import VectorStore
from jarvis.text import split_sentences
from jarvis.tools.base import Effect, Tool, ToolContext

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
)}  # fmt: skip
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_D_MON_Y = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s-]+(?:of\s+)?{_MON}[,\s-]+(\d{{4}})\b", re.I
)
_MON_D_Y = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_NUMERIC = re.compile(r"(?<![\d.])(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?![\d.]*\w)")  # dd/mm/yyyy
_DEADLINE_WORDS = re.compile(
    r"last date|deadline|on or before|\bbefore\b|\bby\b|clos(?:e|es|ing)|\buntil\b|\btill\b"
    r"|\bdue\b|late fee|extended|apply|submi(?:t|ssion)",
    re.I,
)


def _safe_date(y: str, m: int, d: str) -> date | None:
    try:
        return date(int(y), m, int(d))
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[date, int]]:
    """All calendar dates in text as (date, position), Indian dd/mm order for numeric dates."""
    found: list[tuple[date, int]] = []
    for m in _D_MON_Y.finditer(text):
        found.append(
            (_safe_date(m.group(3), _MONTHS[m.group(2).lower()[:3]], m.group(1)), m.start())
        )
    for m in _MON_D_Y.finditer(text):
        found.append(
            (_safe_date(m.group(3), _MONTHS[m.group(1).lower()[:3]], m.group(2)), m.start())
        )
    for m in _NUMERIC.finditer(text):
        found.append((_safe_date(m.group(3), int(m.group(2)) if int(m.group(2)) <= 12 else 0,
                                 m.group(1)), m.start()))  # fmt: skip
    return sorted({(d, pos) for d, pos in found if d is not None}, key=lambda x: x[1])


def extract_deadlines(text: str) -> list[tuple[date, str]]:
    out = []
    for sentence in split_sentences(text):
        if _DEADLINE_WORDS.search(sentence):
            out.extend((d, sentence[:240]) for d, _ in find_dates(sentence))
    return out


def _when(days: int) -> str:
    if days == 0:
        return "today"
    return f"in {days} days" if days > 0 else f"{-days} days ago"


def make_deadline_tool(store: VectorStore, clock: Clock, max_distance: float | None) -> Tool:
    spec = ToolSpec(
        name="deadline_tracker",
        description="List deadlines (last dates, fee payment dates, closing dates) found in "
        "the indexed documents, with days left relative to today (IST). Omit `query` to scan "
        "every document; pass a topic (e.g. 'exam fee') to focus on relevant documents only.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 300,
                          "description": "Optional topic to focus on, e.g. 'exam fee'."},
                "within_days": {"type": "integer", "minimum": 1, "maximum": 365, "default": 90,
                                "description": "Only deadlines up to this many days ahead."},
                "include_past": {"type": "boolean", "default": False,
                                 "description": "Also list deadlines that already passed."},
            },
            "additionalProperties": False,
        },
    )  # fmt: skip

    def run(args: dict, ctx: ToolContext) -> dict:
        today = clock.now().date()
        if args.get("query"):
            hits = store.query(args["query"], k=20)
            if max_distance is not None:
                hits = [h for h in hits if h.distance <= max_distance]
            if not hits:
                return {
                    "today": today.isoformat(),
                    "deadlines": [],
                    "found": False,
                    "message": f"No documents relevant to {args['query']!r}. Omit the query "
                    "to scan all documents.",
                }
        else:
            # "What's coming up?" is semantically far from any one document, so a relevance
            # cutoff would drop everything. Scan all chunks instead (cheap at this corpus size).
            hits = store.all_chunks()
        seen: set[tuple] = set()
        items = []
        for hit in hits:
            for d, sentence in extract_deadlines(hit.text):
                days = (d - today).days
                if days > args["within_days"] or (days < 0 and not args["include_past"]):
                    continue
                key = (d, hit.metadata.get("source"), sentence)
                if key in seen:
                    continue
                seen.add(key)
                items.append({
                    "date": d.isoformat(),
                    "days_left": days,
                    "status": "past" if days < 0 else "today" if days == 0 else "upcoming",
                    "what": sentence,
                    "title": hit.metadata.get("title", ""),
                    "n": ctx.ledger.cite(hit),
                })  # fmt: skip
        items.sort(key=lambda i: (i["date"], i["n"]))
        if items:
            lines = [
                f"{i['date']} ({_when(i['days_left'])}): {i['what']} [{i['n']}]" for i in items
            ]
            summary = "Deadlines: " + "; ".join(lines)
        else:
            summary = f"No upcoming deadlines found within {args['within_days']} days."
        return {"today": today.isoformat(), "deadlines": items, "summary": summary}

    return Tool(spec, Effect.READ, run)
