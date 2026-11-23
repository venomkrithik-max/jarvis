"""JARVIS_DOCS_PROVIDER=auto|local: private notes are answered by the local model only.

The central guarantee, tested end to end: a private note's text never reaches the Gemini
provider: not in a prompt, not in a tool result, not in session history.
"""

import json

import pytest

from jarvis.assistant import Assistant
from jarvis.config import Settings
from jarvis.ingest.loaders import load_text
from jarvis.ingest.pipeline import ingest_dir
from jarvis.llm.base import LLMResponse, ProviderError
from jarvis.llm.fake import FakeProvider, tool_call
from jarvis.personal import PersonalAssistant
from jarvis.prompts import COULDNT_VERIFY, LOCAL_LABEL, NOT_FOUND
from jarvis.rag.citations import SourceLedger
from jarvis.rag.embeddings import HashEmbedder
from jarvis.rag.privacy import DocsGate, NotePrivacy, answer_from_hits, split_front_matter
from jarvis.rag.store import VectorStore
from jarvis.router import Mode
from jarvis.tools import create_tools
from jarvis.tools.base import ToolContext
from jarvis.tools.reminders import ReminderStore

SECRET = "ZEBRA-7731 timetable"  # appears only in the private note
PRIVATE = f"""# Improvement tests
Machine Learning-II (BAI702) is on Tuesday 24 Nov 2026, 11:30 AM. Room code {SECRET}.
"""
PUBLIC = """---
public: true
title: Jarvis reminders
---
# Jarvis reminders
Snooze brings back a reminder that went off in the last 2 hours.
"""


class Recording(FakeProvider):
    """A provider that keeps every byte it was sent, so tests can search it."""

    def __init__(self, script=None, name="gemini"):
        super().__init__(script)
        self.name = name

    def everything(self) -> str:
        parts = []
        for c in self.calls:
            parts.append(c.system)
            parts += [m.content or "" for m in c.messages]
        return "\n".join(parts)


@pytest.fixture
def notes(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    (d / "timetable.md").write_text(PRIVATE)
    (d / "reminders.md").write_text(PUBLIC)
    return d


@pytest.fixture
def setup(notes, tmp_path, clock):
    store = VectorStore(tmp_path / "chroma", HashEmbedder(), collection="priv")
    ingest_dir(notes, store)

    def _make(mode="auto", gemini=None, local=None):
        gemini = gemini or Recording([])
        local = local if local is not None else Recording([], name="local")
        gate = DocsGate(mode, store, NotePrivacy(notes), local, clock, k=2, max_distance=None)
        tools = create_tools(store, clock, reminders_path=tmp_path / "r.json",
                             max_distance=None, allow=gate.allow())  # fmt: skip
        personal = PersonalAssistant(ReminderStore(tmp_path / "r.json", clock),
                                     tmp_path / "m.json", clock)  # fmt: skip
        a = Assistant(gemini, tools, personal, clock, docs_gate=gate)
        return a, gemini, local, gate

    return _make


# ---- front matter and the public/private decision ---------------------------------------------


def test_front_matter_is_parsed_and_stripped():
    meta, body = split_front_matter("---\npublic: true\ntitle: 'Hi'\n---\n# Body\n")
    assert meta == {"public": "true", "title": "Hi"} and body == "# Body\n"
    assert split_front_matter("# no front matter\n---\n") == ({}, "# no front matter\n---\n")


def test_loader_does_not_index_front_matter(notes):
    [doc] = load_text(notes / "reminders.md")
    assert "public: true" not in doc.text and doc.metadata["title"] == "Jarvis reminders"


def test_notes_are_private_by_default(notes):
    p = NotePrivacy(notes)
    assert p.note_is_public("reminders.md") is True
    assert p.note_is_public("timetable.md") is False  # no front matter -> private


def test_private_wins_and_removing_the_flag_takes_effect_without_reindexing(notes):
    p = NotePrivacy(notes)
    (notes / "both.md").write_text("---\npublic: true\nprivate: true\n---\nx\n")
    assert p.note_is_public("both.md") is False
    (notes / "reminders.md").write_text(PUBLIC.replace("public: true", "public: false"))
    assert p.note_is_public("reminders.md") is False  # read from disk at question time


def test_unknown_missing_or_outside_paths_are_private(notes, tmp_path):
    (tmp_path / "outside.md").write_text("---\npublic: true\n---\nx\n")
    p = NotePrivacy(notes)
    assert not p.note_is_public("") and not p.note_is_public("gone.md")
    assert not p.note_is_public("../outside.md")
    (notes / "link.md").symlink_to(tmp_path / "outside.md")
    assert not p.note_is_public("link.md")  # resolves outside the notes folder


def test_pdf_opts_in_through_the_manifest(notes):
    (notes / "paper.pdf").write_bytes(b"%PDF")
    (notes / "manifest.json").write_text(json.dumps({"files": {"paper.pdf": {"public": True}}}))
    p = NotePrivacy(notes)
    assert p.note_is_public("paper.pdf") and not p.note_is_public("other.pdf")


def test_sensitive_text_is_private_even_in_a_public_note(notes):
    from jarvis.rag.store import Hit

    p = NotePrivacy(notes)
    meta = {"source": "reminders.md"}
    assert p.is_public(Hit("a", "Snooze works for 2 hours.", meta, 0.1))
    assert not p.is_public(Hit("b", "my password is hunter22", meta, 0.1))


# ---- the guarantee ----------------------------------------------------------------------------


def test_private_note_text_never_reaches_the_gemini_provider(setup):
    """A whole session: a private question, a public one, and a follow-up. Gemini may answer
    the public question, but no byte of the private note reaches it, in any call."""
    local = Recording([LLMResponse(text="Your ML-II test is on Tuesday 24 Nov, 11:30 AM [1].")],
                      name="local")  # fmt: skip
    gemini = Recording([
        tool_call("search_docs", query="timetable ML-II snooze"),  # even if it searches broadly
        LLMResponse(text="Snooze works for 2 hours [1]."),
    ])  # fmt: skip
    a, gemini, local, gate = setup(gemini=gemini, local=local)

    r1 = a.ask("When is my Machine Learning-II test? ZEBRA-7731", mode=Mode.DOCS)
    assert r1.private and r1.text.startswith(LOCAL_LABEL)
    assert r1.citations[0].source == "timetable.md"
    assert SECRET in local.everything()  # the local model did see the passage
    assert gemini.calls == []

    # Public question: retrieval must return only public passages for Gemini to be used.
    gate.k = 1
    r2 = a.ask("Snooze brings back a reminder that went off in the last 2 hours", mode=Mode.DOCS)
    assert not r2.private and len(gemini.calls) == 2

    sent = gemini.everything()
    assert SECRET not in sent and "BAI702" not in sent and "Machine Learning-II" not in sent
    # its search tool result held public passages only
    tool_results = [m.content for c in gemini.calls for m in c.messages if m.role == "tool"]
    assert tool_results and all("timetable" not in t for t in tool_results)


def test_any_private_passage_sends_the_question_to_the_local_model(setup):
    local = Recording([LLMResponse(text="It is on Tuesday [1].")], name="local")
    a, gemini, local, _ = setup(local=local)
    r = a.ask("ML-II test timetable snooze reminders", mode=Mode.DOCS)  # mixes both notes
    assert r.private and gemini.calls == [] and len(local.calls) == 1
    assert "private passages from timetable.md" in r.detail and "nothing sent to Gemini" in r.detail


def test_local_mode_keeps_even_public_notes_local(setup):
    local = Recording([LLMResponse(text="Two hours [1].")], name="local")
    a, gemini, local, gate = setup(mode="local", local=local)
    gate.k = 1
    r = a.ask("Snooze brings back a reminder that went off in the last 2 hours", mode=Mode.DOCS)
    assert r.private and gemini.calls == [] and "JARVIS_DOCS_PROVIDER=local" in r.detail


def test_not_found_is_decided_before_any_model_call(setup, tmp_path, clock):
    a, gemini, local, gate = setup()
    gate.store = VectorStore(tmp_path / "empty", HashEmbedder(), collection="empty")
    r = a.ask("When is my Operating Systems test?", mode=Mode.DOCS)
    assert r.text == NOT_FOUND and not r.fallback  # no guessed general answer either
    assert gemini.calls == [] and local.calls == []
    assert "no model was called" in r.detail


def test_no_silent_fallback_to_gemini_when_the_local_model_is_down(setup):
    def down(system, messages, tools):
        raise ProviderError("Can't reach the local model. Start it with `jarvis local start`.")

    a, gemini, _, _ = setup(local=Recording([down], name="local"))
    with pytest.raises(ProviderError) as exc:
        a.ask("When is my Machine Learning-II test?", mode=Mode.DOCS)
    msg = str(exc.value)
    assert "jarvis local start" in msg and "won't send private notes to Gemini" in msg
    assert gemini.calls == []


def test_private_turns_are_never_replayed_to_gemini_later(setup):
    local = Recording([LLMResponse(text=f"Room code {SECRET} [1].")], name="local")
    gemini = Recording([LLMResponse(text="General answer.")])
    a, gemini, local, _ = setup(gemini=gemini, local=local)
    a.ask("When is my Machine Learning-II test?", mode=Mode.DOCS)
    a.ask("What is recursion?", mode=Mode.GENERAL)  # general turn on the main provider
    assert a._history(Mode.DOCS) == [] or all(SECRET not in m.content
                                              for m in a._history(Mode.DOCS))  # fmt: skip
    assert SECRET not in gemini.everything()


# ---- cite-checking the local answer -----------------------------------------------------------


def _hits(gate, q="Machine Learning-II test timetable"):
    return gate.retrieve(q)


def test_cite_check_accepts_valid_markers(setup, clock):
    *_, gate = setup()
    llm = Recording([LLMResponse(text="Tuesday [1].")], name="local")
    res = answer_from_hits("When?", _hits(gate), llm, clock)
    assert res.stop_reason == "answer" and [c.n for c in res.citations] == [1]
    assert "today: 2026-11-15" in llm.calls[0].system  # "tomorrow" needs today's date


def test_cite_check_retries_once_then_strips_made_up_markers(setup, clock):
    *_, gate = setup()
    llm = Recording([LLMResponse(text="Tuesday [1][7]."), LLMResponse(text="Tuesday [1][9].")],
                    name="local")  # fmt: skip
    res = answer_from_hits("When?", _hits(gate), llm, clock)
    assert res.calls == 2 and [c.n for c in res.citations] == [1]
    assert "[9]" not in res.text.split("\n")[0] and "removed citation(s) [9]" in res.text


def test_uncited_answer_is_not_stated_as_fact(setup, clock):
    *_, gate = setup()
    llm = Recording([LLMResponse(text="Tuesday."), LLMResponse(text="Probably Tuesday.")],
                    name="local")  # fmt: skip
    res = answer_from_hits("When?", _hits(gate), llm, clock)
    assert res.text == COULDNT_VERIFY and res.stop_reason == "unverified"


def test_model_not_found_reply_is_passed_through(setup, clock):
    *_, gate = setup()
    llm = Recording([LLMResponse(text=NOT_FOUND)], name="local")
    assert answer_from_hits("OS test?", _hits(gate), llm, clock).stop_reason == "not_found"


# ---- search tool filter, settings, CLI wiring -------------------------------------------------


def test_search_tool_withholds_private_passages(setup):
    a, *_ = setup()
    tool = a.agent.tools.get("search_docs")
    out = tool.fn({"query": "Machine Learning-II timetable", "k": 5}, ToolContext(SourceLedger()))
    assert all(r["where"] != "timetable.md" for r in out["results"])
    assert SECRET not in json.dumps(out)


def test_docs_provider_setting(monkeypatch):
    monkeypatch.delenv("JARVIS_DOCS_PROVIDER", raising=False)
    assert Settings.from_env().docs_provider == "gemini"  # unchanged behaviour by default
    monkeypatch.setenv("JARVIS_DOCS_PROVIDER", "auto")
    assert Settings.from_env().docs_provider == "auto"


def test_cli_builds_the_gate_for_auto(monkeypatch, tmp_path):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_DOCS_PROVIDER", "auto")
    a = cli.build_assistant(Settings.from_env(), lambda c, v: False)
    assert a.docs_gate is not None and a.docs_gate.mode == "auto"
    monkeypatch.setenv("JARVIS_DOCS_PROVIDER", "gemini")
    assert cli.build_assistant(Settings.from_env(), lambda c, v: False).docs_gate is None
