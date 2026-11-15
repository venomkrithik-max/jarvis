"""Route each question to student, general or personal mode.

Stage 1 is pure rules (free, deterministic, unit-tested):
  - personal needs *action phrasing* ("remind me to", "add a task", "note that", "what are my
    tasks"); a bare keyword like "remember" or "task" is not enough;
  - small talk goes to general;
  - student keywords and high-stakes words (deadline, fee, eligibility, amount...) go to the
    documents, so those are never answered from model memory by default.
Stage 2, for anything left, is an optional classifier (e.g. the LLM) that may pick student or
general only. If it's missing or fails, the default is general.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from jarvis.llm.base import LLMProvider, Message


class Mode(StrEnum):
    STUDENT = "student"
    GENERAL = "general"
    PERSONAL = "personal"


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
    (_LEAD + r"(?:note\s+that|note:|make\s+a\s+note|take\s+a\s+note|save\s+(?:a\s+)?note"
     r"|remember\s+that|remember\s+my)\b", "save note"),
    (r"\b(?:what\s+are|show(?:\s+me)?|list|read(?:\s+me)?|tell\s+me)\s+my\s+"
     r"(?:tasks|to-?dos?|notes|reminders)\b", "list personal items"),
    (r"\bwhat(?:'s|\s+is)\s+on\s+my\s+(?:list|to-?do|plate)\b", "list personal items"),
    (r"^\s*my\s+(?:tasks|notes|reminders|to-?dos?)\s*\??\s*$", "list personal items"),
    (r"\bwhat\s+did\s+i\s+(?:note|save|write\s+down)\b", "search notes"),
    (r"\b(?:mark|complete|finish)\s+task\b", "complete task"),
    (r"\btask\s+\w+\s+(?:is\s+)?(?:done|complete|finished)\b", "complete task"),
]  # fmt: skip
_PERSONAL_RE = [(re.compile(p, re.I), why) for p, why in _PERSONAL]

_SMALL_TALK = re.compile(
    r"^\s*(?:hi|hello|hey|hiya|namaste|thanks|thank you|thx|ok|okay|bye|good (?:morning|"
    r"afternoon|evening|night)|who are you|what can you do|how are you)"
    r"(?:\s+(?:jarvis|there|so much|a lot|again))?[\s!.?,]*$",
    re.I,
)
_STUDENT = re.compile(
    r"\b(?:scholarships?|circulars?|vtu|aicte|nsp|ssp|exams?|examinations?|semesters?|sem|"
    r"cgpa|sgpa|internships?|hall\s+tickets?|revaluation|backlogs?|admissions?|pragati|"
    r"saksham|syllabus|usn|affiliated|principal)\b",
    re.I,
)
_HIGH_STAKES = re.compile(
    r"\b(?:deadlines?|last\s+date|due\s+date|exam\s+date|apply\s+by|fees?|fine|eligib\w*|"
    r"qualify|stipend|income\s+limit|cut-?off|amount|how\s+much\s+(?:money|is\s+the|does\s+the)"
    r"|when\s+is\s+the\s+\w+\s+(?:fee|exam|deadline)|due)\b",
    re.I,
)


def is_high_stakes(question: str) -> bool:
    """Deadline, fee, eligibility, amount or date questions: never answered from model memory
    unless the student explicitly asks for a general answer."""
    return bool(_HIGH_STAKES.search(question))


def personal_intent(question: str) -> str | None:
    for rx, why in _PERSONAL_RE:
        if rx.search(question):
            return why
    return None


def route(question: str, *, classifier: Classifier | None = None, force: Mode | None = None
          ) -> Route:  # fmt: skip
    if force is not None:
        return Route(force, f"mode forced to {force}", "forced")
    if why := personal_intent(question):
        return Route(Mode.PERSONAL, why, "rule")
    if _SMALL_TALK.match(question):
        return Route(Mode.GENERAL, "small talk", "rule")
    if m := _STUDENT.search(question):
        return Route(Mode.STUDENT, f"student keyword {m.group(0)!r}", "rule")
    if m := _HIGH_STAKES.search(question):
        return Route(Mode.STUDENT, f"deadline/fee/eligibility wording {m.group(0)!r}", "rule")
    if classifier is not None:
        try:
            picked = classifier(question)
        except Exception:  # a flaky classifier must not break routing
            picked = None
        if picked in (Mode.STUDENT, Mode.GENERAL):
            return Route(picked, "classifier", "classifier")
    return Route(Mode.GENERAL, "no student or personal signal", "default")


_CLASSIFY_SYSTEM = (
    "Classify the user's message for a student assistant. Reply with JSON only: "
    '{"mode": "student"} if it is about Indian university/college admin (VTU circulars, exams, '
    'fees, scholarships, internships, eligibility), else {"mode": "general"}. '
    f"Allowed values: {json.dumps(['student', 'general'])}."
)


def llm_classifier(llm: LLMProvider) -> Classifier:
    """Stage-2 classifier. Sends only the question text: no profile, no memory, no tools."""

    def classify(question: str) -> Mode | None:
        reply = llm.chat(_CLASSIFY_SYSTEM, [Message("user", question)], []).text
        start, end = reply.find("{"), reply.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            mode = json.loads(reply[start : end + 1]).get("mode")
        except (json.JSONDecodeError, AttributeError):
            return None
        return {"student": Mode.STUDENT, "general": Mode.GENERAL}.get(mode)

    return classify


def portal_hint(question: str) -> str:
    q = question.lower()
    portals = []
    if re.search(r"karnataka|\bssp\b|state scholarship", q):
        portals.append("the State Scholarship Portal (ssp.karnataka.gov.in)")
    if re.search(r"scholarship|\bnsp\b|pragati|saksham|aicte", q):
        portals.append("the National Scholarship Portal (scholarships.gov.in)")
    if re.search(r"\bvtu\b|exam|circular|revaluation|semester|\bfee", q) and not portals:
        portals.append("vtu.ac.in or your college exam section")
    if not portals:
        portals = ["vtu.ac.in", "scholarships.gov.in", "ssp.karnataka.gov.in"]
    return "Check " + ", or ".join(portals) + " for the official information."
