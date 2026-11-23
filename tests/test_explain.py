"""Explain mode: short exam-style steps from your notes first (cited, checked), then the local
model (labelled). Never Gemini."""

import pytest

import tests.test_private_docs as private_docs
from jarvis.llm.base import LLMResponse, ProviderError
from jarvis.prompts import EXPLAIN_NOT_IN_NOTES, LOCAL_LABEL, NOT_FOUND
from jarvis.router import Mode, route
from tests.test_private_docs import Recording

notes = private_docs.notes  # reuse its fixtures: a private timetable note + a gate
setup = private_docs.setup


def test_explain_is_routed_by_rule():
    assert route("explain the Machine Learning-II timetable").mode is Mode.EXPLAIN
    assert route("Jarvis, explain this").mode is Mode.EXPLAIN


def test_notes_first_cited_and_in_exam_steps(setup):
    local = Recording([LLMResponse(text="On Tuesday 24 Nov 2026, 11:30 AM [1].\n1. ML-II "
                                        "(BAI702) [1].\nKey point: Tuesday [1].")],
                      name="local")  # fmt: skip
    a, gemini, local, _ = setup(local=local)
    r = a.ask("explain my Machine Learning-II test timing")
    assert r.mode is Mode.EXPLAIN and r.text.startswith(LOCAL_LABEL) and r.citations
    assert r.citations[0].source == "timetable.md" and "explained from your notes" in r.detail
    system = local.calls[0].system
    assert "exam-style" in system and "numbered steps" in system and "Key point" in system
    assert gemini.calls == []


def test_not_in_notes_falls_back_to_the_local_model_labelled_with_no_notes_sent(setup):
    local = Recording([LLMResponse(text=NOT_FOUND),
                       LLMResponse(text="Recursion is a function calling itself.\n1. Base case.\n"
                                        "2. Recursive step.\nKey point: always stop.")],
                      name="local")  # fmt: skip
    a, gemini, local, _ = setup(local=local)
    r = a.ask("explain recursion")
    assert r.mode is Mode.EXPLAIN and r.text.startswith(EXPLAIN_NOT_IN_NOTES)
    assert "[General answer, not from your documents]" in r.text and r.citations == []
    assert "Sources:" not in " ".join(m.content for m in local.calls[1].messages)  # no notes
    assert gemini.calls == []


def test_explain_this_means_the_last_topic(setup):
    local = Recording([LLMResponse(text="Tuesday [1]."), LLMResponse(text=NOT_FOUND),
                       LLMResponse(text="Steps.\n1. a\nKey point: b")], name="local")  # fmt: skip
    a, _, local, _ = setup(local=local)
    a.ask("When is my Machine Learning-II test?")
    assert "Machine Learning-II test" in a.explain_topic("explain this")
    assert a.explain_topic("explain gradient descent") == "gradient descent"


def test_explain_never_uses_gemini_when_no_local_model(tmp_path, clock):
    from jarvis.assistant import Assistant
    from jarvis.personal import PersonalAssistant
    from jarvis.tools.base import ToolRegistry
    from jarvis.tools.reminders import ReminderStore

    gemini = Recording([LLMResponse(text="should not be called")])
    personal = PersonalAssistant(ReminderStore(tmp_path / "r.json", clock), tmp_path / "m", clock)
    a = Assistant(gemini, ToolRegistry([]), personal, clock)
    with pytest.raises(ProviderError, match="local model"):
        a.ask("explain recursion")
    assert gemini.calls == []


def test_cli_explain_command(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    from jarvis import cli

    asked = []
    fake = SimpleNamespace(
        ask=lambda text, mode=None: (
            asked.append((text, mode))
            or SimpleNamespace(
                label="[explain]",
                text="Steps.",
                citations=[],
                sources=[],
                stop_reason="general",
                route=SimpleNamespace(mode="explain", stage="forced", reason="x"),
                trace=[],
                detail="",
            )
        )
    )
    monkeypatch.setattr(cli, "build_assistant", lambda s, c: fake)
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "d"))
    assert cli.main(["explain", "binary", "search"]) == 0
    assert (
        asked == [("binary search", Mode.EXPLAIN)] and "[explain] Steps." in capsys.readouterr().out
    )
