"""Claim check (codes, dates, numbers must be in the cited text) and hybrid retrieval."""

import pytest

from jarvis.agent.loop import Agent
from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider, tool_call
from jarvis.prompts import NOT_FOUND
from jarvis.rag.claims import unsupported_facts
from jarvis.rag.embeddings import HashEmbedder
from jarvis.rag.hybrid import hybrid_retrieve, keyword_hits
from jarvis.rag.privacy import answer_from_hits
from jarvis.rag.store import Chunk, Hit, VectorStore

TIMETABLE = """## Tuesday, 24 Nov 2026
- 9:30 AM to 11:00 AM: Deep Learning and Reinforcement Learning (BAI701)
- 11:30 AM to 1:00 PM: Machine Learning-II (BAI702)
## Wednesday, 25 Nov 2026
- 9:30 AM to 11:00 AM: Data Security and Privacy (BAD703)
Five improvement tests over two days: three on Tuesday and two on Wednesday."""


# ---- claim check ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "Your ML-II (BAI702) test is on Tuesday 24 Nov 2026, 11:30 AM to 1:00 PM [1].",
        "You have 3 tests tomorrow:\n1. Deep Learning (BAI701) at 9:30 [1]\n2. ML-II [1]",
        "Data Security and Privacy (bad703) is on Wednesday [1].",  # case doesn't matter
        "There are five tests in total [1].",
    ],
)
def test_supported_answers_pass(answer):
    assert unsupported_facts(answer, [TIMETABLE]) == []


@pytest.mark.parametrize(
    ("answer", "missing"),
    [
        ("Your major project code is BAI703 (Data Security and Privacy) [1].", ["BAI703"]),
        ("The ML-II test starts at 10:30 AM [1].", ["10:30"]),
        ("It is on 26 Nov [1].", ["26"]),
        ("The test is worth 29.1% [1].", ["29.1"]),
    ],
)
def test_invented_codes_times_and_numbers_are_caught(answer, missing):
    assert unsupported_facts(answer, [TIMETABLE]) == missing


def test_question_and_todays_date_count_as_support():
    extra = "When is my test?\n<live_state>today: 2026-11-23 (Monday)</live_state>"
    assert unsupported_facts("Today is 23 November; the test is on 24 Nov [1].", [TIMETABLE],
                             extra) == []  # fmt: skip


def test_numbers_must_be_whole_numbers_not_parts():
    assert unsupported_facts("Room 30 [1].", ["Starts 9:30 AM"]) == ["30"]
    assert unsupported_facts("Version 2 [1].", ["v2.5 released"]) == ["2"]


# ---- the local path and the agent refuse with "not sure" --------------------------------------


def _hit(text, n="a"):
    return Hit(n, text, {"source": "timetable.md", "title": "Timetable"}, 0.3)


def test_local_answer_with_an_invented_code_becomes_not_sure_after_one_retry(clock):
    llm = FakeProvider([LLMResponse(text="Your major project is BAI703 [1]."),
                        LLMResponse(text="It is BAI703, the security course [1].")])  # fmt: skip
    res = answer_from_hits("Which code is my major project?", [_hit(TIMETABLE)], llm, clock)
    assert res.stop_reason == "unsure" and res.calls == 2 and res.citations == []
    assert res.text.startswith("I'm not sure") and "BAI703" in res.text
    assert "BAI703, which the cited sources don't contain" in llm.calls[1].messages[-1].content


def test_local_answer_fixed_after_the_claim_nudge_is_accepted(clock):
    llm = FakeProvider([LLMResponse(text="It is BAI703 [1]."), LLMResponse(text="BAD703 [1].")])
    res = answer_from_hits("Data security code?", [_hit(TIMETABLE)], llm, clock)
    assert res.stop_reason == "answer" and res.text == "BAD703 [1]."


def test_claim_is_checked_against_the_cited_passage_only(clock):
    hits = [_hit("Veritas AI is course BAI786.", "v"), _hit(TIMETABLE, "t")]
    llm = FakeProvider([LLMResponse(text="Veritas AI is BAI786 [2]."),
                        LLMResponse(text="Veritas AI is BAI786 [2].")])  # fmt: skip
    res = answer_from_hits("Veritas code?", hits, llm, clock)
    assert res.stop_reason == "unsure"  # BAI786 is in [1], not in the cited [2]


def test_agent_answer_with_an_unsupported_number_becomes_not_sure(tools, clock):
    llm = FakeProvider([
        tool_call("search_docs", query="examination fee last date"),
        LLMResponse(text="The last date is 31 December 2026 [1]."),
        LLMResponse(text="It is 31 December 2026 [1]."),
    ])  # fmt: skip
    res = Agent(llm, tools, clock).run("when is the exam fee due?")
    assert res.stop_reason == "unsure" and res.text.startswith("I'm not sure")
    assert "31" in res.text and res.citations == []


def test_agent_supported_answer_is_unchanged(tools, clock):
    llm = FakeProvider([
        tool_call("search_docs", query="examination fee last date"),
        LLMResponse(text="The last date is 20 November 2026 [1]."),
    ])  # fmt: skip
    res = Agent(llm, tools, clock).run("when is the exam fee due?")
    assert res.stop_reason == "answer" and res.citations


# ---- hybrid retrieval -------------------------------------------------------------------------


@pytest.fixture
def notes_store(tmp_path):
    store = VectorStore(tmp_path / "chroma", HashEmbedder(), collection="hybrid-test")
    docs = {
        "resume.md": "Placements. Keep four projects: Veritas AI, ToxicGuard, CineMatch.",
        "veritas.md": "Veritas AI (BAI786, major project Phase II). A detector web app.",
        "timetable.md": TIMETABLE,
        "timetable2.md": "Second timetable chunk about tests.",
    }
    store.add([Chunk(f"{s}::p0::c0", t, {"source": s, "title": s}) for s, t in docs.items()])
    store.add([Chunk(f"resume.md::p0::c{i}", f"Resume detail {i}.", {"source": "resume.md"})
               for i in (1, 2, 3)])  # fmt: skip
    return store


def test_keyword_pass_finds_a_literal_phrase(notes_store):
    hits = keyword_hits("which is my major project?", notes_store.all_chunks())
    assert hits and hits[0].metadata["source"] == "veritas.md"


def test_keyword_pass_needs_a_phrase_or_half_the_words(notes_store):
    assert keyword_hits("what is recursion?", notes_store.all_chunks()) == []
    assert keyword_hits("tell me about project", notes_store.all_chunks()) == []  # one weak word


def test_hybrid_brings_in_the_second_note_and_caps_chunks_per_note(notes_store):
    q = "Which of my resume projects is also my major project, and what is its course code?"
    hits = hybrid_retrieve(notes_store, q, k=6, max_distance=None)
    sources = [h.metadata["source"] for h in hits]
    assert "veritas.md" in sources and sources.count("resume.md") <= 2


def test_hybrid_with_nothing_relevant_returns_nothing(notes_store):
    assert hybrid_retrieve(notes_store, "what is recursion?", k=6, max_distance=0.0) == []


def test_not_found_reply_still_short_circuits(clock):
    llm = FakeProvider([LLMResponse(text=NOT_FOUND)])
    assert answer_from_hits("x?", [_hit(TIMETABLE)], llm, clock).stop_reason == "not_found"
