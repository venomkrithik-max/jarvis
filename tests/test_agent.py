import json

import pytest

from jarvis.agent.loop import Agent, needs_facts
from jarvis.config import Settings
from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider, tool_call
from jarvis.prompts import (
    CITATION_NUDGE,
    COULDNT_VERIFY,
    NOT_FOUND,
    NOT_FROM_DOCS_LABEL,
    SEARCH_NUDGE,
)
from jarvis.tools.reminders import ReminderStore


@pytest.fixture
def make_agent(tools, clock, profile_path):
    def _make(script=None, **kw):
        llm = FakeProvider(script=script)
        return Agent(llm, tools, clock, profile_path, **kw), llm

    return _make


def tool_results(llm, call_index):
    return [json.loads(m.content) for m in llm.calls[call_index].messages if m.role == "tool"]


def test_search_then_cited_answer(make_agent):
    agent, llm = make_agent(
        [
            tool_call("search_docs", query="examination fee last date"),
            LLMResponse(text="The last date is 20 November 2026 [1]."),
        ]
    )
    res = agent.run("When is the exam fee due?")
    assert (res.stop_reason, res.turns) == ("answer", 2)
    assert [c.n for c in res.citations] == [1]
    assert res.citations[0].source == "sample_circular.txt"
    assert {t.name for t in llm.calls[0].tools} == {
        "search_docs",
        "check_eligibility",
        "deadline_tracker",
        "set_reminder",
    }
    last = llm.calls[1].messages[-1]
    assert last.role == "tool" and last.name == "search_docs"
    assert last.tool_call_id == llm.calls[1].messages[-2].tool_calls[0].id
    assert tool_results(llm, 1)[0]["results"][0]["n"] == 1


def test_live_state_is_rebuilt_before_every_call(make_agent, clock, profile_path):
    def step1(system, messages, tools):
        clock.advance(days=1)
        data = json.loads(profile_path.read_text())
        profile_path.write_text(json.dumps({**data, "cgpa": 9.4}))
        return tool_call("search_docs", query="fee")

    agent, llm = make_agent([step1, LLMResponse(text="ok [1]")])
    agent.run("hi")
    first, second = llm.calls[0].system, llm.calls[1].system
    assert "today: 2026-11-15 (Sunday)" in first and "today: 2026-11-16 (Monday)" in second
    assert '"cgpa": 7.5' in first and '"cgpa": 9.4' in second
    assert '"year": 4' in first
    # live state goes in the system prompt only; it never piles up in the history
    assert all("live_state" not in m.content for m in llm.calls[1].messages)


def test_missing_profile_is_stated(tools, clock, tmp_path):
    llm = FakeProvider(script=[LLMResponse(text="hello")])
    Agent(llm, tools, clock, tmp_path / "none.json").run("hi")
    assert "student_profile: not set" in llm.calls[0].system


def test_max_turns_cap(make_agent):
    agent, llm = make_agent(
        [tool_call("search_docs", query=f"q{i}") for i in range(20)], max_turns=3
    )
    res = agent.run("loop forever")
    assert res.stop_reason == "max_turns" and res.turns == 3 and len(llm.calls) == 3


def test_default_cap_is_8(make_agent, monkeypatch):
    monkeypatch.delenv("JARVIS_MAX_TURNS", raising=False)
    assert Settings.from_env().max_turns == 8
    agent, llm = make_agent([tool_call("search_docs", query="q") for _ in range(20)])
    agent.run("loop forever")
    assert len(llm.calls) == 8


def test_uncited_answer_is_nudged_once_then_accepted(make_agent):
    agent, llm = make_agent(
        [
            tool_call("search_docs", query="examination fee"),
            LLMResponse(text="It is 20 November 2026."),
            LLMResponse(text="It is 20 November 2026 [1]."),
        ]
    )
    res = agent.run("exam fee date?")
    assert res.stop_reason == "answer" and res.turns == 3
    assert llm.calls[2].messages[-1].content == CITATION_NUDGE
    assert llm.calls[2].messages[-2].content == "It is 20 November 2026."


def test_still_uncited_after_nudge_returns_couldnt_verify(make_agent):
    agent, llm = make_agent(
        [
            tool_call("search_docs", query="examination fee"),
            LLMResponse(text="It is 20 November 2026."),
            LLMResponse(text="Trust me, 20 November."),
        ]
    )
    res = agent.run("exam fee date?")
    assert (res.text, res.stop_reason, res.citations) == (COULDNT_VERIFY, "unverified", [])
    assert res.sources and len(llm.calls) == 3


def test_out_of_range_citations_count_as_none(make_agent):
    agent, _ = make_agent(
        [
            tool_call("search_docs", query="examination fee", k=1),
            LLMResponse(text="Fee date [7]."),
            LLMResponse(text="Fee date [1][7]."),
        ]
    )
    res = agent.run("q")
    assert res.stop_reason == "answer" and [c.n for c in res.citations] == [1]
    assert res.text.startswith("Fee date [1].") and "[7]" not in res.text.split("\n")[0]
    assert res.invalid_citations == [7]


# ---- review fix 2: one valid marker must not launder invalid ones ----------------------------


def test_mixed_valid_and_invalid_markers_are_nudged_then_stripped_and_flagged(make_agent):
    agent, llm = make_agent(
        [
            tool_call("search_docs", query="examination fee", k=1),
            LLMResponse(text="Fee date is 20 November [1]. Late fee is Rs 900 [4]."),
            LLMResponse(text="Fee date is 20 November [1]. Late fee is Rs 900 [4]."),
        ]
    )
    res = agent.run("exam fee?")
    nudge = llm.calls[2].messages[-1]
    assert nudge.role == "user" and "[4]" in nudge.content
    assert res.stop_reason == "answer" and [c.n for c in res.citations] == [1]
    assert res.invalid_citations == [4]
    body, _, note = res.text.partition("\n\n")
    assert body == "Fee date is 20 November [1]. Late fee is Rs 900."
    assert "[4]" in note and "unverified" in note


def test_invalid_marker_fixed_after_nudge_is_clean(make_agent):
    agent, _ = make_agent(
        [
            tool_call("search_docs", query="examination fee", k=1),
            LLMResponse(text="Fee date [1]. Late fee [4]."),
            LLMResponse(text="Fee date [1]."),
        ]
    )
    res = agent.run("exam fee?")
    assert (res.text, res.invalid_citations) == ("Fee date [1].", [])


# ---- review fix 1: factual questions must go through the documents ---------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("hello", False),
        ("Hi Jarvis!", False),
        ("thanks", False),
        ("what can you do?", False),
        ("When is the exam fee due?", True),
        ("What is the income limit for the merit scholarship?", True),
        ("hi, when is the last date for the scholarship?", True),
    ],
)
def test_needs_facts(question, expected):
    assert needs_facts(question) is expected


def test_factual_answer_without_tools_is_nudged_to_search(make_agent):
    agent, llm = make_agent(
        [
            LLMResponse(text="The exam fee is due on 20 November."),
            tool_call("search_docs", query="examination fee last date"),
            LLMResponse(text="The last date is 20 November 2026 [1]."),
        ]
    )
    res = agent.run("When is the exam fee due?")
    assert llm.calls[1].messages[-1].content == SEARCH_NUDGE
    assert (res.stop_reason, res.turns) == ("answer", 3)
    assert [c.n for c in res.citations] == [1]


def test_factual_answer_still_without_sources_is_labelled(make_agent):
    agent, _ = make_agent(
        [
            LLMResponse(text="Usually the exam fee is due in November."),
            LLMResponse(text="Usually the exam fee is due in November."),
        ]
    )
    res = agent.run("When is the exam fee due?")
    assert res.stop_reason == "ungrounded" and res.citations == []
    assert res.text.startswith(NOT_FROM_DOCS_LABEL)
    assert "Usually the exam fee is due in November." in res.text


def test_small_talk_is_not_nudged(make_agent):
    agent, llm = make_agent([LLMResponse(text="Hi! Ask me about scholarships.")])
    res = agent.run("hello")
    assert res.stop_reason == "answer" and len(llm.calls) == 1


def test_tool_used_but_no_sources_is_not_nudged(make_agent):
    agent, llm = make_agent(
        [
            tool_call("set_reminder", text="Pay fee", due="2026-11-18"),
            LLMResponse(text="Okay, I did not set it."),
        ]
    )
    res = agent.run("Remind me to pay the fee on 2026-11-18")
    assert res.stop_reason == "answer" and len(llm.calls) == 2


def test_offline_default_fake_handles_search_nudge(make_agent):
    def lazy(system, messages, tools):
        return LLMResponse(text="It's probably Rs 200.")

    def heuristic(system, messages, tools):
        return FakeProvider().chat(system, messages, tools)

    agent, _ = make_agent([lazy, heuristic, heuristic])
    res = agent.run("What is the late fee for the examination?")
    assert res.stop_reason == "answer" and "Rs 500" in res.text
    assert res.trace[0].name == "search_docs"


def test_no_sources_and_no_citations_is_fine(make_agent):
    agent, _ = make_agent([LLMResponse(text="Hi! Ask me about scholarships.")])
    res = agent.run("hello")
    assert res.stop_reason == "answer" and res.citations == []


def test_citations_with_nothing_retrieved_are_not_trusted(make_agent):
    agent, _ = make_agent([LLMResponse(text="Due 5 Dec [1]."), LLMResponse(text="Due 5 Dec [1].")])
    assert agent.run("q").stop_reason == "unverified"


def test_not_found_needs_no_citation(make_agent):
    agent, _ = make_agent([tool_call("search_docs", query="x"), LLMResponse(text=NOT_FOUND)])
    assert agent.run("q").stop_reason == "not_found"


def test_blocked_tool_never_runs(make_agent):
    agent, llm = make_agent(
        [
            tool_call("submit_application", scheme="merit"),
            LLMResponse(text="I can't submit applications. Apply on the official portal."),
        ]
    )
    res = agent.run("apply for me")
    assert res.trace[0].outcome == "blocked" and res.stop_reason == "answer"
    assert tool_results(llm, 1)[0]["blocked"] is True


def test_ask_tool_is_denied_by_default(make_agent, tmp_path):
    agent, llm = make_agent(
        [
            tool_call("set_reminder", text="Pay fee", due="2026-11-18"),
            LLMResponse(text="Okay, I did not set it."),
        ]
    )
    res = agent.run("remind me")
    assert res.trace[0].outcome == "denied" and res.trace[0].decision == "ask"
    assert not (tmp_path / "reminders.json").exists()
    assert tool_results(llm, 1)[0]["denied"] is True


def test_ask_tool_runs_when_user_confirms(make_agent, tmp_path, clock):
    asked = []
    agent, _ = make_agent(
        [tool_call("set_reminder", text="Pay fee", due="2026-11-18"), LLMResponse(text="Set.")],
        confirm=lambda call, verdict: asked.append(call.name) or True,
    )
    res = agent.run("remind me")
    assert asked == ["set_reminder"] and res.trace[0].outcome == "ok"
    assert [r.text for r in ReminderStore(tmp_path / "reminders.json", clock).list()] == ["Pay fee"]


def test_bad_arguments_and_tool_errors_are_contained(make_agent):
    agent, llm = make_agent(
        [
            tool_call("search_docs", query="x", bogus=1),
            tool_call("set_reminder", text="late", due="2020-01-01"),
            LLMResponse(text="Sorry."),
        ],
        confirm=lambda c, v: True,
    )
    res = agent.run("q")
    assert [t.outcome for t in res.trace] == ["error", "error"]
    errors = [r["error"] for r in tool_results(llm, 2)]
    assert "bogus" in errors[0] and "past" in errors[1]


def test_parallel_calls_share_one_citation_ledger(make_agent):
    agent, llm = make_agent(
        [
            LLMResponse(
                tool_calls=[
                    tool_call("search_docs", query="examination fee").tool_calls[0],
                    tool_call("search_docs", query="examination fee").tool_calls[0],
                    tool_call("deadline_tracker").tool_calls[0],
                ]
            ),
            LLMResponse(text="Done [1]."),
        ]
    )
    res = agent.run("q")
    first, second, deadlines = tool_results(llm, 1)
    assert [r["n"] for r in first["results"]] == [r["n"] for r in second["results"]]
    assert len({c.n for c in res.sources}) == len(res.sources)
    assert deadlines["deadlines"]


def test_offline_default_fake_answers_with_citations(make_agent):
    agent, _ = make_agent()  # no script: built-in heuristic router
    res = agent.run("What is the late fee for the examination?")
    assert res.stop_reason == "answer"
    assert "Rs 500" in res.text
    assert res.citations[0].source == "sample_circular.txt"


def test_offline_default_fake_eligibility(make_agent):
    agent, _ = make_agent()
    res = agent.run("Am I eligible for the Example Merit Scholarship?")
    assert res.stop_reason == "answer" and res.trace[0].name == "check_eligibility"
    assert {c.source for c in res.citations} == {"sample_scholarship.html"}
