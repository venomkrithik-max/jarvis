"""Session-only chat history: follow-ups work, nothing is saved, personal data never enters it."""

import pytest

from jarvis.assistant import MAX_TURNS_KEPT, Assistant
from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider, tool_call
from jarvis.personal import PersonalAssistant
from jarvis.prompts import GENERAL_LABEL
from jarvis.router import Mode
from jarvis.tools.reminders import ReminderStore


@pytest.fixture
def make(tools, clock, tmp_path):
    def _make(script):
        llm = FakeProvider(script=script)
        personal = PersonalAssistant(ReminderStore(tmp_path / "reminders.json", clock),
                                     tmp_path / "memory.json", clock)  # fmt: skip
        return Assistant(llm, tools, personal, clock, confirm=lambda c, v: True), llm

    return _make


def contents(call):
    return [(m.role, m.content) for m in call.messages if m.role in ("user", "assistant")]


def test_docs_follow_up_sees_the_previous_exchange_without_old_markers(make):
    a, llm = make([
        tool_call("search_docs", query="exam fee last date"),
        LLMResponse(text="The last date is 20 November 2026 [1]."),
        tool_call("search_docs", query="late fee"),
        LLMResponse(text="The late fee is Rs 500 [1]."),
    ])  # fmt: skip
    a.ask("according to my notes, when is the exam fee due?")
    r = a.ask("what about the late fee?")
    assert r.mode is Mode.DOCS and r.route.stage == "follow-up"
    first_call_of_turn_2 = llm.calls[2]
    assert contents(first_call_of_turn_2)[:3] == [
        ("user", "according to my notes, when is the exam fee due?"),
        ("assistant", "The last date is 20 November 2026."),
        ("user", "what about the late fee?"),
    ]


def test_general_follow_up_uses_general_history(make):
    a, llm = make([LLMResponse(text="Recursion is a function calling itself."),
                   LLMResponse(text="Because each call has a smaller input.")])  # fmt: skip
    a.ask("What is recursion?")
    r = a.ask("why does it stop?")
    assert r.mode is Mode.GENERAL and r.route.stage == "follow-up"
    assert contents(llm.calls[1]) == [
        ("user", "What is recursion?"),
        ("assistant", f"{GENERAL_LABEL}\nRecursion is a function calling itself."),
        ("user", "why does it stop?"),
    ]


def test_general_calls_never_carry_turns_from_the_notes(make):
    a, llm = make([
        tool_call("search_docs", query="exam fee"),
        LLMResponse(text="The last date is 20 November 2026 [1]."),
        LLMResponse(text="SSDs store charge in cells."),
    ])  # fmt: skip
    a.ask("according to my notes, when is the exam fee due?")
    a.ask("How do SSDs store data?")  # a new topic: general, not a follow-up
    assert contents(llm.calls[-1]) == [("user", "How do SSDs store data?")]


def test_personal_turns_are_never_recorded(make):
    a, llm = make([LLMResponse(text="Fine.")])
    a.ask("note that the lab exam is in room 204")
    a.ask("remind me to call home tomorrow at 6pm")
    a.ask("show my notes")
    assert a.history == []
    a.ask("What is recursion?")
    assert contents(llm.calls[0]) == [("user", "What is recursion?")]
    assert all("204" not in t.question + t.answer for t in a.history)


def test_sensitive_turns_are_not_recorded(make):
    a, llm = make([LLMResponse(text="I can't help with card numbers."),
                   LLMResponse(text="ok")])  # fmt: skip
    a.ask("is 4111 1111 1111 1111 a valid card number?")
    assert a.history == []
    a.ask("thanks, what is recursion?")
    assert "4111" not in str(contents(llm.calls[1]))


def test_history_is_capped(make):
    a, llm = make([LLMResponse(text=f"answer {i}") for i in range(MAX_TURNS_KEPT + 3)])
    for i in range(MAX_TURNS_KEPT + 3):
        a.ask(f"general question number {i} about rivers")
    assert len(a.history) == MAX_TURNS_KEPT
    assert a.history[0].question == "general question number 3 about rivers"


def test_clear_history(make):
    a, llm = make([LLMResponse(text="Recursion is..."), LLMResponse(text="It means...")])
    a.ask("What is recursion?")
    a.clear_history()
    r = a.ask("why does it stop?")
    assert r.route.stage != "follow-up" and contents(llm.calls[1]) == [
        ("user", "why does it stop?")
    ]


def test_chat_session_keeps_history_but_writes_none_of_it(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    data = tmp_path / "data"
    monkeypatch.setenv("JARVIS_DATA_DIR", str(data))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("JARVIS_MORNING_SUMMARY", "0")
    lines = iter(["What is zqxwvuniquetoken recursion?", "why does it stop?", "/new",
                  "why does it stop?", "quit"])  # fmt: skip
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    seen = []
    real = cli.build_assistant

    def spy(settings, confirm):
        a = real(settings, confirm)
        seen.append(a)
        return a

    monkeypatch.setattr(cli, "build_assistant", spy)
    assert cli.main(["chat"]) == 0
    out = capsys.readouterr().out
    assert out.count("[general]") == 3 and "Started a new conversation" in out
    [assistant] = seen
    assert [t.question for t in assistant.history] == ["why does it stop?"]  # after /new
    for f in data.rglob("*"):
        if f.is_file():
            assert b"zqxwvuniquetoken" not in f.read_bytes(), f
