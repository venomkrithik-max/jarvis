"""Router: student / general / personal. Personal needs action phrasing, not just a keyword."""

import json

import pytest

from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider
from jarvis.router import Mode, is_high_stakes, llm_classifier, portal_hint, route

CASES = [
    # personal: action phrasing
    ("remind me to pay the exam fee on 2026-11-19", Mode.PERSONAL),
    ("Remind me tomorrow at 6pm to call home", Mode.PERSONAL),
    ("add a task: finish the DBMS lab record", Mode.PERSONAL),
    ("add buy printer paper to my to-do list", Mode.PERSONAL),
    ("note that the lab exam is in room 204", Mode.PERSONAL),
    ("note that my CGPA is 7.5", Mode.PERSONAL),  # personal wins over the CGPA keyword
    ("remember that my hostel room is B-12", Mode.PERSONAL),
    ("what are my tasks", Mode.PERSONAL),
    ("What are my tasks for today?", Mode.PERSONAL),
    ("show my notes", Mode.PERSONAL),
    ("what are my reminders?", Mode.PERSONAL),
    ("what did I note about the lab exam?", Mode.PERSONAL),
    ("mark task 3f2a done", Mode.PERSONAL),
    # tricky: personal-sounding words without action phrasing
    ("remember how recursion works", Mode.GENERAL),
    ("Can you help me remember how recursion works?", Mode.GENERAL),
    ("what is a task scheduler in an OS?", Mode.GENERAL),
    ("explain note-taking techniques for exams", Mode.STUDENT),  # "exams" keyword
    ("remind me what the late fee is", Mode.STUDENT),  # a question, not a reminder
    ("what does the circular note about fines?", Mode.STUDENT),
    ("my notes app keeps crashing, how do I fix it?", Mode.GENERAL),
    # student
    ("When is the exam fee due?", Mode.STUDENT),
    ("Am I eligible for the Example Merit Scholarship?", Mode.STUDENT),
    ("What is the income limit for AICTE Pragati?", Mode.STUDENT),
    ("any new VTU circulars about revaluation?", Mode.STUDENT),
    ("what is the last date to apply?", Mode.STUDENT),  # high-stakes words go to the docs
    # general
    ("how do SSDs store data?", Mode.GENERAL),
    ("What is recursion?", Mode.GENERAL),
    ("write a haiku about Bengaluru rain", Mode.GENERAL),
    ("thanks!", Mode.GENERAL),
    ("hello", Mode.GENERAL),
    ("when was the French revolution?", Mode.GENERAL),
]


@pytest.mark.parametrize(("question", "mode"), CASES)
def test_rules(question, mode):
    r = route(question)
    assert r.mode is mode, r.reason
    assert r.reason


def test_classifier_only_sees_unmatched_questions_and_cannot_pick_personal():
    asked = []

    def classifier(q):
        asked.append(q)
        return Mode.PERSONAL  # not allowed: personal needs action phrasing

    assert route("How do SSDs store data?", classifier=classifier).mode is Mode.GENERAL
    assert route("When is the exam fee due?", classifier=classifier).mode is Mode.STUDENT
    assert route("remind me to pay on 2026-11-19", classifier=classifier).mode is Mode.PERSONAL
    assert asked == ["How do SSDs store data?"]


def test_classifier_can_send_unmatched_questions_to_student():
    r = route("who do I contact about hostel allotment?", classifier=lambda q: Mode.STUDENT)
    assert (r.mode, r.stage) == (Mode.STUDENT, "classifier")


def test_classifier_failure_falls_back_to_general():
    def boom(q):
        raise RuntimeError("provider down")

    r = route("What is a monad?", classifier=boom)
    assert (r.mode, r.stage) == (Mode.GENERAL, "default")


def test_forced_mode_wins():
    r = route("What is recursion?", force=Mode.STUDENT)
    assert (r.mode, r.stage) == (Mode.STUDENT, "forced")


def test_llm_classifier_sends_only_the_question_and_validates_output():
    llm = FakeProvider(script=[
        LLMResponse(text='```json\n{"mode": "student"}\n```'),
        LLMResponse(text='{"mode": "personal"}'),
        LLMResponse(text="no idea"),
    ])  # fmt: skip
    classify = llm_classifier(llm)
    assert classify("hall allotment?") is Mode.STUDENT
    assert classify("x") is None  # personal is not a classifier label
    assert classify("y") is None
    call = llm.calls[0]
    assert [m.content for m in call.messages] == ["hall allotment?"] and call.tools == []
    assert "profile" not in call.system.lower() and json.dumps(["student", "general"]) in (
        call.system
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("When is the last date for the merit scholarship?", True),
        ("What is the exam fee?", True),
        ("Am I eligible for Pragati?", True),
        ("What is the scholarship amount?", True),
        ("What's the stipend for the internship?", True),
        ("What is the income limit?", True),
        ("Who runs the merit scholarship?", False),
        ("how do SSDs store data?", False),
        ("when was the French revolution?", False),
    ],
)
def test_is_high_stakes(question, expected):
    assert is_high_stakes(question) is expected


def test_portal_hint_picks_the_relevant_portal():
    assert "scholarships.gov.in" in portal_hint("Pragati scholarship last date")
    assert "ssp.karnataka.gov.in" in portal_hint("StateX SSP scholarship fee")
    assert "vtu.ac.in" in portal_hint("exam fee last date")
    generic = portal_hint("what is the deadline?")
    assert "vtu.ac.in" in generic and "scholarships.gov.in" in generic
