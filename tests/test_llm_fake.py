import pytest

from jarvis.llm.base import LLMResponse, Message, ToolSpec
from jarvis.llm.fake import FakeProvider, ScriptExhaustedError, tool_call

SPECS = [
    ToolSpec(n, "d", {"type": "object"})
    for n in ["search_docs", "check_eligibility", "deadline_tracker", "set_reminder"]
]


def test_script_is_replayed_in_order_and_calls_are_recorded():
    llm = FakeProvider(script=[tool_call("search_docs", query="fee"), LLMResponse(text="done")])
    first = llm.chat("sys", [Message("user", "q")], SPECS)
    assert first.tool_calls[0].name == "search_docs"
    assert first.tool_calls[0].arguments == {"query": "fee"}
    assert llm.chat("sys", [Message("user", "q")]).text == "done"
    assert [c.system for c in llm.calls] == ["sys", "sys"]
    assert llm.calls[0].tools == SPECS


def test_tool_call_ids_are_unique():
    a, b = tool_call("x"), tool_call("x")
    assert a.tool_calls[0].id != b.tool_calls[0].id


def test_exhausted_script_raises():
    llm = FakeProvider(script=[])
    with pytest.raises(ScriptExhaustedError):
        llm.chat("s", [Message("user", "q")])


def test_callable_steps_see_the_conversation():
    seen = {}

    def step(system, messages, tools):
        seen["last"] = messages[-1].content
        return LLMResponse(text="ok")

    FakeProvider(script=[step]).chat("s", [Message("user", "hello")])
    assert seen["last"] == "hello"


@pytest.mark.parametrize(
    ("question", "tool"),
    [
        ("Am I eligible for the merit scholarship?", "check_eligibility"),
        ("What deadlines are coming up?", "deadline_tracker"),
        ("What is the last date for the exam fee?", "deadline_tracker"),
        ("Tell me about the internship stipend", "search_docs"),
        ("Remind me to pay the exam fee on 2026-11-19", "set_reminder"),
    ],
)
def test_default_mode_routes_questions_to_tools(question, tool):
    resp = FakeProvider().chat("s", [Message("user", question)], SPECS)
    assert resp.tool_calls[0].name == tool
