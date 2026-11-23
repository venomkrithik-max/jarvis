"""Router: docs / general / personal. Personal needs action phrasing; docs needs a reference to
the user's own notes or files (or the classifier); everything else is general."""

import json

import pytest

from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider
from jarvis.router import Mode, llm_classifier, route

CASES = [
    # personal: action phrasing
    ("remind me to pay the exam fee on 2026-11-19", Mode.PERSONAL),
    ("Remind me tomorrow at 6pm to call home", Mode.PERSONAL),
    ("add a task: finish the DBMS lab record", Mode.PERSONAL),
    ("add buy printer paper to my to-do list", Mode.PERSONAL),
    ("note that the lab exam is in room 204", Mode.PERSONAL),
    ("note that my CGPA is 7.5", Mode.PERSONAL),
    ("remember that my hostel room is B-12", Mode.PERSONAL),
    ("what are my tasks", Mode.PERSONAL),
    ("What are my tasks for today?", Mode.PERSONAL),
    ("show my notes", Mode.PERSONAL),  # saved notes (memory), not the notes folder
    ("what are my reminders?", Mode.PERSONAL),
    ("what did I note about the lab exam?", Mode.PERSONAL),
    ("mark task 3f2a done", Mode.PERSONAL),
    # docs: a reference to the user's own notes or files
    ("what do my notes say about the transformer paper?", Mode.DOCS),
    ("search my notes for the Veritas training plan", Mode.DOCS),
    ("according to my notes, when is the exam fee due?", Mode.DOCS),
    ("what did I write about attention heads?", Mode.DOCS),
    ("find the part in my documents about checkpointing", Mode.DOCS),
    ("do I have any notes on CUDA streams?", Mode.DOCS),
    ("Is there anything in my files about the hostel fee?", Mode.DOCS),
    # docs: the user's own tests, exams, timetable or classes (these live in their notes)
    ("When is my Machine Learning-II test?", Mode.DOCS),
    ("What tests do I have on Wednesday?", Mode.DOCS),
    ("How many tests do I have tomorrow, and which subjects?", Mode.DOCS),
    ("When is my Operating Systems test?", Mode.DOCS),
    ("show me my exam timetable", Mode.DOCS),
    ("Do I have any class on Friday?", Mode.DOCS),
    ("what time is my first lecture tomorrow?", Mode.DOCS),
    ("remind me about my DBMS exam on friday", Mode.PERSONAL),  # an action still wins
    # tricky
    ("remember how recursion works", Mode.GENERAL),
    ("Can you help me remember how recursion works?", Mode.GENERAL),
    ("what is a task scheduler in an OS?", Mode.GENERAL),
    ("explain note-taking techniques for exams", Mode.EXPLAIN),
    ("Jarvis, explain recursion", Mode.EXPLAIN),
    ("can you explain this?", Mode.EXPLAIN),
    ("what does explain mean?", Mode.GENERAL),  # not a request to explain
    ("remind me what the late fee is", Mode.GENERAL),  # a question, not a reminder
    ("my notes app keeps crashing, how do I fix it?", Mode.GENERAL),
    ("how do I organise my notes folder?", Mode.GENERAL),
    ("what is a unit test?", Mode.GENERAL),  # tests in general, not mine
    ("how should I revise for exams?", Mode.GENERAL),
    ("my classmate asked me about recursion", Mode.GENERAL),  # not "my class"
    ("what is a class in Python?", Mode.GENERAL),
    # general (no classifier given)
    ("When is the exam fee due?", Mode.GENERAL),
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
    assert route("what do my notes say about SSDs?", classifier=classifier).mode is Mode.DOCS
    assert route("remind me to pay on 2026-11-19", classifier=classifier).mode is Mode.PERSONAL
    assert route("thanks!", classifier=classifier).mode is Mode.GENERAL
    assert asked == ["How do SSDs store data?"]


def test_classifier_can_send_unmatched_questions_to_docs():
    r = route("what was the learning rate in the Veritas run?", classifier=lambda q: Mode.DOCS)
    assert (r.mode, r.stage) == (Mode.DOCS, "classifier")


def test_classifier_failure_falls_back_to_general():
    def boom(q):
        raise RuntimeError("provider down")

    r = route("What is a monad?", classifier=boom)
    assert (r.mode, r.stage) == (Mode.GENERAL, "default")


def test_forced_mode_wins():
    r = route("What is recursion?", force=Mode.DOCS)
    assert (r.mode, r.stage) == (Mode.DOCS, "forced")


def test_llm_classifier_sends_only_the_question_and_validates_output():
    llm = FakeProvider(script=[
        LLMResponse(text='```json\n{"mode": "docs"}\n```'),
        LLMResponse(text='{"mode": "personal"}'),
        LLMResponse(text='{"mode": "student"}'),
        LLMResponse(text="no idea"),
    ])  # fmt: skip
    classify = llm_classifier(llm)
    assert classify("what was my lr?") is Mode.DOCS
    assert classify("x") is None  # personal is not a classifier label
    assert classify("y") is None  # student mode no longer exists
    assert classify("z") is None
    call = llm.calls[0]
    assert [m.content for m in call.messages] == ["what was my lr?"] and call.tools == []
    assert json.dumps(["docs", "general"]) in call.system
    assert "student" not in call.system.lower()


def test_there_is_no_student_mode():
    assert {m.value for m in Mode} == {"docs", "general", "personal", "explain"}


SNOOZES = ["snooze", "snooze 10 minutes", "Snooze until 6pm", "jarvis, snooze it for an hour",
           "snooze 1a2b3c4d tomorrow"]  # fmt: skip


@pytest.mark.parametrize("q", SNOOZES)
def test_snooze_is_personal(q):
    assert route(q).mode is Mode.PERSONAL


def test_snooze_word_in_a_question_is_not_personal():
    assert route("what is snooze mode on an alarm clock?").mode is Mode.GENERAL


# ---- step 5: follow-ups keep the previous mode ----------------------------------------------

FOLLOW_UPS = ["why?", "what about the late fee?", "and the second one?",
              "tell me more", "how so?", "what does that mean?", "is it free?"]  # fmt: skip


@pytest.mark.parametrize("q", FOLLOW_UPS)
def test_follow_ups_keep_the_previous_mode(q):
    from jarvis.router import is_follow_up

    assert is_follow_up(q)
    r = route(q, previous=Mode.DOCS)
    assert (r.mode, r.stage) == (Mode.DOCS, "follow-up")
    assert route(q, previous=Mode.GENERAL).mode is Mode.GENERAL
    assert route(q).mode is Mode.GENERAL  # no previous turn: the normal rules


@pytest.mark.parametrize("q", ["What is recursion?", "how do SSDs store data in flash cells?",
                               "write a haiku about Bengaluru rain"])  # fmt: skip
def test_new_topics_are_not_follow_ups(q):
    from jarvis.router import is_follow_up

    assert not is_follow_up(q)
    assert route(q, previous=Mode.DOCS).mode is Mode.GENERAL


def test_personal_and_docs_rules_beat_follow_up():
    assert (
        route("remind me to call it in tomorrow at 6pm", previous=Mode.DOCS).mode is Mode.PERSONAL
    )
    assert route("and what do my notes say about it?", previous=Mode.GENERAL).mode is Mode.DOCS
    assert route("thanks!", previous=Mode.DOCS).mode is Mode.GENERAL  # small talk
