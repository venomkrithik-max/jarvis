"""Route each question to docs, general or personal mode.

Stage 1 is pure rules (free, deterministic, unit-tested):
  - personal needs *action phrasing* ("remind me to", "add a task", "note that", "what are my
    tasks"); a bare keyword like "remember" or "task" is not enough;
  - small talk goes to general;
  - docs needs a reference to the user's own notes or files ("in my notes", "what did I write
    about", "search my documents for"), or to their own tests, exams, timetable or classes
    ("when is my ML-II test?", "what tests do I have on Wednesday?");
Then, within a chat session, a short follow-up ("why?", "what about the late fee?", "explain
that") keeps the previous turn's mode. Then, with private notes kept local, a question that
names a subject or code from your notes and asks for a detail ("code for Big Data Analytics")
goes to docs (close-match, rag/subjects.py). Stage 2, for anything left, is an optional classifier
(e.g. the LLM) that may pick docs or general only. If it's missing or fails, the default is
general.

"Notes" is ambiguous: saved notes (memory.json, personal mode) vs the notes folder (docs mode).
Listing or searching saved notes ("show my notes", "what did I note about") is personal; asking
what the notes *say* or looking *in* them is docs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from jarvis.llm.base import LLMProvider, Message


class Mode(StrEnum):
    DOCS = "docs"
    GENERAL = "general"
    PERSONAL = "personal"
    EXPLAIN = "explain"  # short exam-style steps: your notes first, then the local model


@dataclass(frozen=True)
class Route:
    mode: Mode
    reason: str
    stage: str  # forced | rule | classifier | default


Classifier = Callable[[str], Mode | None]

_LEAD = r"^\s*(?:(?:hey\s+)?jarvis[,:]?\s+)?(?:please\s+|can you\s+|could you\s+)?"
_PERSONAL = [
    (_LEAD + r"remind me\s+(?:to|about|on|at|in|by|tomorrow|today|tonight|next|this|every)\b",
     "reminder request"),
    (r"\b(?:set|add|create|make)\s+(?:a\s+|an\s+|new\s+)?reminder\b", "reminder request"),
    (r"\badd\s+(?:a\s+|an\s+|new\s+)?(?:task|to-?do)\b", "add task"),
    (r"\badd\s+.+\s+to\s+my\s+(?:tasks?|to-?dos?|to-?do\s+list|list)\b", "add task"),
    (_LEAD + r"(?:note\s+that\b|note\s*:|(?:make|take|save)\s+(?:a\s+)?note\b"
     r"|remember\s+that\b|remember\s+my\b)", "save note"),
    (r"\b(?:what\s+are|show(?:\s+me)?|list|read(?:\s+me)?|tell\s+me)\s+my\s+"
     r"(?:tasks|to-?dos?|notes|reminders)\b", "list personal items"),
    (r"\bwhat(?:'s|\s+is)\s+on\s+my\s+(?:list|to-?do|plate)\b", "list personal items"),
    (r"^\s*my\s+(?:tasks|notes|reminders|to-?dos?)\s*\??\s*$", "list personal items"),
    (r"\bwhat\s+did\s+i\s+(?:note|save|write\s+down)\b", "search notes"),
    (r"\b(?:mark|complete|finish)\s+task\b", "complete task"),
    (_LEAD + r"snooze\b", "snooze"),
    (r"\btask\s+\w+\s+(?:is\s+)?(?:done|complete|finished)\b", "complete task"),
]  # fmt: skip
_PERSONAL_RE = [(re.compile(p, re.I), why) for p, why in _PERSONAL]

_SMALL_TALK = re.compile(
    r"^\s*(?:hi|hello|hey|hiya|namaste|thanks|thank you|thx|ok|okay|bye|good (?:morning|"
    r"afternoon|evening|night)|who are you|what can you do|how are you)"
    r"(?:\s+(?:jarvis|there|so much|a lot|again))?[\s!.?,]*$",
    re.I,
)
# "explain ...", "explain this", "jarvis, explain recursion like an exam answer"
_EXPLAIN = re.compile(_LEAD + r"explain\b", re.I)
_FILES = r"(?:notes|files|docs|documents|pdfs|papers|journal|vault|second\s+brain)"
_DOCS = re.compile(
    rf"\b(?:in|from|according\s+to|based\s+on|search|check|look\s+(?:in|through)|across)\s+"
    rf"my\s+{_FILES}\b"
    rf"|\bmy\s+{_FILES}\s+(?:say|said|mention|mentions|have|about|on)\b"
    rf"|\bwhat\s+(?:did|have)\s+i\s+(?:write|written|wrote|read)\s+(?:about|on|regarding)\b"
    rf"|\b(?:do|did)\s+i\s+have\s+(?:any\s+)?{_FILES}\s+(?:on|about)\b",
    re.I,
)

# The user's own academic schedule lives in their notes (timetables, exam dates, subject codes),
# not in general knowledge: "when is my ML-II test?", "what tests do I have on Wednesday?".
_SCHOOL = (r"(?:tests?|exams?|examinations?|time\s*tables?|class(?:es)?|lectures?|quiz(?:zes)?"
           r"|vivas?)")  # fmt: skip
_MY_SCHEDULE = re.compile(
    rf"\bmy\s+(?:[\w-]+\s+){{0,4}}?{_SCHOOL}\b"
    rf"|\b{_SCHOOL}\s+(?:do|did|will)\s+i\s+have\b"
    rf"|\b(?:do|will)\s+i\s+have\s+(?:a|an|any)\s+(?:[\w-]+\s+){{0,3}}?{_SCHOOL}\b",
    re.I,
)


_FOLLOW_LEAD = re.compile(
    r"^\s*(?:and|but|also|so|then|what\s+about|how\s+about|why|how\s+come|how\s+so|really"
    r"|more|tell\s+me\s+more|go\s+on|explain|elaborate|expand|summari[sz]e|in\s+short"
    r"|which\s+one|the\s+(?:first|second|third|last|other)\s+one)\b",
    re.I,
)
_ANAPHORA = re.compile(r"\b(?:it|its|that|this|those|these|they|them|their|the\s+same)\b", re.I)


def is_follow_up(question: str) -> bool:
    """Leans on the previous turn: a follow-up opener, or a short question with "it/that/them"."""
    if _FOLLOW_LEAD.match(question):
        return True
    return len(question.split()) <= 8 and bool(_ANAPHORA.search(question))


def personal_intent(question: str) -> str | None:
    for rx, why in _PERSONAL_RE:
        if rx.search(question):
            return why
    return None


def route(question: str, *, classifier: Classifier | None = None, force: Mode | None = None,
          previous: Mode | None = None,
          subjects: Callable[[str], str | None] | None = None) -> Route:  # fmt: skip
    if force is not None:
        return Route(force, f"mode forced to {force}", "forced")
    if why := personal_intent(question):
        return Route(Mode.PERSONAL, why, "rule")
    if _SMALL_TALK.match(question):
        return Route(Mode.GENERAL, "small talk", "rule")
    if _EXPLAIN.match(question):
        return Route(Mode.EXPLAIN, "explain request", "rule")
    if m := _DOCS.search(question):
        return Route(Mode.DOCS, f"refers to your files ({m.group(0)!r})", "rule")
    if m := _MY_SCHEDULE.search(question):
        return Route(Mode.DOCS, f"your own schedule ({m.group(0)!r})", "rule")
    if previous in (Mode.DOCS, Mode.GENERAL) and is_follow_up(question):
        return Route(previous, f"follow-up to the previous {previous} answer", "follow-up")
    if subjects is not None and (name := subjects(question)):  # rag/subjects.py
        return Route(Mode.DOCS, f"names {name!r} from your notes", "close-match")
    if classifier is not None:
        try:
            picked = classifier(question)
        except Exception:  # a flaky classifier must not break routing
            picked = None
        if picked in (Mode.DOCS, Mode.GENERAL):
            return Route(picked, "classifier", "classifier")
    return Route(Mode.GENERAL, "no docs or personal signal", "default")


_CLASSIFY_SYSTEM = (
    "Classify the user's message for a personal assistant that can search the user's own "
    'notes and files. Reply with JSON only: {"mode": "docs"} if answering needs the user\'s '
    "own notes, documents, projects or things they wrote, saved or read; "
    '{"mode": "general"} for general knowledge, writing help or chat. '
    f"Allowed values: {json.dumps(['docs', 'general'])}."
)


def llm_classifier(llm: LLMProvider) -> Classifier:
    """Stage-2 classifier. Sends only the question text: no memory, no tools."""

    def classify(question: str) -> Mode | None:
        reply = llm.chat(_CLASSIFY_SYSTEM, [Message("user", question)], []).text
        start, end = reply.find("{"), reply.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            mode = json.loads(reply[start : end + 1]).get("mode")
        except (json.JSONDecodeError, AttributeError):
            return None
        return {"docs": Mode.DOCS, "general": Mode.GENERAL}.get(mode)

    return classify
