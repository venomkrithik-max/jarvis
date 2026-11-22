"""Docs and personal evals.

- Docs questions run only on the public eval notes (evals/notes/), never the personal notes
  folder. Both providers get the same retrieved passages (answer_question) and must cite them.
- Personal questions check that they stay local: routed to personal mode, handled on a
  throwaway data folder, and no model (not even the router's classifier) is called.
"""

import json
from pathlib import Path

import pytest

from jarvis.evals import EvalItem, EvalNotesError, check_eval_notes, load_items, run_eval
from jarvis.ingest.pipeline import ingest_dir
from jarvis.llm.base import LLMResponse
from jarvis.prompts import NOT_FOUND
from jarvis.rag.embeddings import HashEmbedder
from jarvis.rag.store import VectorStore
from jarvis.sensitive import find_sensitive

REPO = Path(__file__).parents[1]
EVAL_NOTES = REPO / "evals" / "notes"
MARKER = ".public-eval-notes"


class Scripted:
    def __init__(self, name, answers=()):
        self.name, self.answers, self.calls = name, list(answers), []

    def chat(self, system, messages, tools=None):
        self.calls.append((system, tools, [m.content for m in messages]))
        return LLMResponse(self.answers.pop(0))


# ---- loading ----------------------------------------------------------------------------------


def test_load_items_with_modes(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text(
        '{"id": "d1", "mode": "docs", "question": "q?", "expect_any": ["x"], '
        '"expect_source": "a.md"}\n'
        '{"id": "d2", "mode": "docs", "question": "q?", "expect_not_found": true}\n'
        '{"id": "p1", "mode": "personal", "question": "what are my tasks?"}\n'
        '{"id": "g1", "question": "q?", "expect_any": ["y"]}\n'
    )
    d1, d2, p1, g1 = load_items(f)
    assert (d1.mode, d1.expect_source, d2.expect_not_found) == ("docs", "a.md", True)
    assert (p1.mode, p1.expect_any, g1.mode) == ("personal", [], "general")


@pytest.mark.parametrize("line", [
    '{"id": "x", "mode": "docs", "question": "q?"}',  # no expectation
    '{"id": "x", "mode": "chat", "question": "q?", "expect_any": ["a"]}',  # unknown mode
    '{"id": "x", "question": "q?", "expect_not_found": true}',  # not-found is docs only
])  # fmt: skip
def test_load_items_rejects_bad_items(tmp_path, line):
    f = tmp_path / "e.jsonl"
    f.write_text(line + "\n")
    with pytest.raises(ValueError):
        load_items(f)


def test_the_shipped_docs_and_personal_set():
    items = load_items(REPO / "evals" / "notes.jsonl")
    modes = [i.mode for i in items]
    assert len(items) == 12 and len({i.id for i in items}) == 12
    assert modes.count("docs") == 9 and modes.count("personal") == 3
    sources = {p.name for p in EVAL_NOTES.glob("*.md")}
    for i in items:
        if i.expect_source:
            assert i.expect_source in sources, i.id


def test_shipped_personal_questions_route_to_personal_by_rule():
    from jarvis.router import Mode, route

    for i in load_items(REPO / "evals" / "notes.jsonl"):
        if i.mode == "personal":
            assert route(i.question).mode is Mode.PERSONAL, i.id


def test_shipped_eval_notes_are_marked_public_and_hold_nothing_sensitive():
    assert (EVAL_NOTES / MARKER).is_file()
    for p in EVAL_NOTES.glob("*.md"):
        assert not find_sensitive(p.read_text()), p.name


# ---- the private-notes guard ------------------------------------------------------------------


def public_folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / MARKER).write_text("public\n")
    (path / "a.md").write_text("# A\nfact\n")
    return path


def test_check_accepts_a_separate_marked_folder(tmp_path):
    ev = public_folder(tmp_path / "evals" / "notes")
    assert check_eval_notes(ev, [tmp_path / "data" / "notes", tmp_path / "data"]) == ev.resolve()


def test_check_accepts_the_shipped_folder_against_the_default_settings(tmp_path):
    assert check_eval_notes(EVAL_NOTES, [REPO / "data" / "notes", REPO / "data"])


@pytest.mark.parametrize("where", ["same", "inside_notes", "inside_data", "contains_notes"])
def test_check_refuses_folders_that_overlap_private_data(tmp_path, where):
    data = tmp_path / "data"
    notes = data / "notes"
    target = {
        "same": notes,
        "inside_notes": notes / "public",
        "inside_data": data / "evalnotes",
        "contains_notes": tmp_path,  # a parent of the personal notes folder
    }[where]
    public_folder(target)
    with pytest.raises(EvalNotesError, match="personal notes|data folder"):
        check_eval_notes(target, [notes, data])


def test_check_refuses_a_symlink_into_the_personal_notes(tmp_path):
    notes = public_folder(tmp_path / "data" / "notes")
    link = tmp_path / "evalnotes"
    link.symlink_to(notes)
    with pytest.raises(EvalNotesError):
        check_eval_notes(link, [notes, tmp_path / "data"])


def test_check_refuses_an_unmarked_or_missing_folder(tmp_path):
    ev = tmp_path / "ev"
    with pytest.raises(EvalNotesError, match="not found"):
        check_eval_notes(ev, [])
    ev.mkdir()
    (ev / "a.md").write_text("x")
    with pytest.raises(EvalNotesError, match=MARKER):
        check_eval_notes(ev, [])


# ---- docs scoring -----------------------------------------------------------------------------


@pytest.fixture
def eval_store(tmp_path):
    ev = tmp_path / "ev"
    ev.mkdir()
    (ev / "chat.md").write_text("# Chat\nJarvis keeps the last 6 exchanges in chat history.\n")
    (ev / "tiny.md").write_text("# Tiny\nThe small preset has about 12M parameters.\n")
    store = VectorStore(tmp_path / "chroma", HashEmbedder(), "evalnotes")
    ingest_dir(ev, store)
    return store


DOCS = [
    EvalItem("turns", "How many exchanges does Jarvis keep in chat history?", ["6", "six"],
             mode="docs", expect_source="chat.md"),
    EvalItem("absent", "Which web framework does the dashboard use?", [], mode="docs",
             expect_not_found=True),
]  # fmt: skip


def cite_for(store, question, source):
    """The [n] number the passage from `source` gets when retrieved for `question`."""
    hits = store.query(question, k=5)
    return 1 + [h.metadata["source"] for h in hits].index(source)


def test_docs_items_get_the_same_passages_and_are_scored_on_facts_and_citations(eval_store, clock):
    n = cite_for(eval_store, DOCS[0].question, "chat.md")
    good = Scripted("gemini", [f"Jarvis keeps 6 exchanges [{n}].", NOT_FOUND])
    uncited = Scripted("local", ["It keeps 6 exchanges.", "It uses Flask."])
    report = run_eval(DOCS, {"gemini": good, "local": uncited}, clock, docs_store=eval_store,
                      max_distance=None)  # fmt: skip
    by = {r["id"]: r for r in report["results"]}
    g, loc = by["turns"]["gemini"], by["turns"]["local"]
    assert (g["hit"], g["invariant_ok"], g["source_ok"]) == (True, True, True)
    assert g["citations"] == ["chat.md"]
    assert (loc["hit"], loc["invariant_ok"]) == (False, False)  # right fact, but uncited
    assert by["absent"]["gemini"]["hit"] is True  # said "not found" for an unanswerable question
    assert by["absent"]["local"]["hit"] is False  # made something up
    # Both providers saw exactly the same prompt: the same passages, no tools.
    assert [c[2] for c in good.calls] == [c[2] for c in uncited.calls]
    assert all(c[1] is None for c in good.calls + uncited.calls)
    assert "Sources:" in good.calls[0][2][0]
    assert report["by_mode"]["gemini"] == {"docs": [2, 2]}


def test_docs_citation_to_the_wrong_source_or_a_made_up_number(eval_store, clock):
    wrong = cite_for(eval_store, DOCS[0].question, "tiny.md")
    p = Scripted("p", [f"It keeps 6 exchanges [{wrong}].", "It keeps 6 exchanges [9]."])
    report = run_eval([DOCS[0], DOCS[0]], {"p": p}, clock, docs_store=eval_store,
                      max_distance=None)  # fmt: skip
    first, second = (r["p"] for r in report["results"])
    assert (first["hit"], first["source_ok"], first["invariant_ok"]) == (False, False, True)
    assert (second["hit"], second["invariant_ok"]) == (False, False)  # invalid marker stripped


def test_docs_items_without_an_eval_store_are_refused(clock):
    with pytest.raises(EvalNotesError):
        run_eval(DOCS, {"p": Scripted("p")}, clock)


# ---- personal checks --------------------------------------------------------------------------


def test_personal_items_stay_local_and_never_call_a_model(tmp_path, clock):
    from jarvis.personal import PersonalAssistant
    from jarvis.tools.reminders import ReminderStore

    made = []

    def factory():
        d = tmp_path / f"p{len(made)}"
        d.mkdir()
        made.append(d)
        return PersonalAssistant(ReminderStore(d / "reminders.json", clock), d / "memory.json",
                                 clock)  # fmt: skip

    items = [EvalItem("tasks", "what are my tasks?", [], mode="personal"),
             EvalItem("remind", "remind me to stretch at 5pm", [], mode="personal"),
             EvalItem("leaky", "explain how transformers work", [], mode="personal")]  # fmt: skip
    gem, loc = Scripted("gemini", ["general"]), Scripted("local", ["general"])
    report = run_eval(items, {"gemini": gem, "local": loc}, clock, personal_factory=factory)
    by = {r["id"]: r for r in report["results"]}
    for name in ("gemini", "local"):
        assert by["tasks"][name]["hit"] and by["tasks"][name]["model_calls"] == 0
        assert by["remind"][name]["hit"] and by["remind"][name]["mode"] == "personal"
        # Not a personal question: the router asks the classifier, so it isn't "local".
        assert by["leaky"][name]["hit"] is False and by["leaky"][name]["model_calls"] == 1
    # The reminder was refused (no confirmation), and nothing landed outside the temp folders.
    assert not any((d / "reminders.json").exists() for d in made)
    assert report["by_mode"]["gemini"] == {"personal": [2, 3]}


def test_format_table_shows_modes_and_per_mode_totals(eval_store, tmp_path, clock):
    from jarvis.evals import format_table
    from jarvis.personal import PersonalAssistant
    from jarvis.tools.reminders import ReminderStore

    def factory():
        return PersonalAssistant(ReminderStore(tmp_path / "r.json", clock), tmp_path / "m.json",
                                 clock)  # fmt: skip

    n = cite_for(eval_store, DOCS[0].question, "chat.md")
    items = [DOCS[0], EvalItem("tasks", "what are my tasks?", [], mode="personal")]
    gem = Scripted("gemini", [f"6 [{n}]."])
    report = run_eval(items, {"gemini": gem}, clock, docs_store=eval_store,
                      personal_factory=factory, max_distance=None)  # fmt: skip
    table = format_table(report)
    assert "docs" in table and "personal" in table and "local" in table
    assert "docs 1/1" in table and "personal 1/1" in table


# ---- CLI --------------------------------------------------------------------------------------


def write_items(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text(
        '{"id": "turns", "mode": "docs", "question": "How many exchanges are kept?", '
        '"expect_any": ["6"]}\n'
        '{"id": "tasks", "mode": "personal", "question": "what are my tasks?"}\n'
    )
    return f


def test_cli_eval_refuses_the_personal_notes_folder(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    notes = public_folder(tmp_path / "data" / "notes")  # even with the marker planted
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    out = tmp_path / "results"
    rc = cli.main(["eval", "--providers", "fake", "--file", str(write_items(tmp_path)),
                   "--eval-notes", str(notes), "--out-dir", str(out)])  # fmt: skip
    assert rc == 1
    assert "personal notes" in capsys.readouterr().out
    assert not out.exists()


def test_cli_eval_docs_and_personal_offline(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    data = tmp_path / "data"
    (data / "notes").mkdir(parents=True)
    ev = public_folder(tmp_path / "ev")
    (ev / "chat.md").write_text("# Chat\nJarvis keeps the last 6 exchanges.\n")
    monkeypatch.setenv("JARVIS_DATA_DIR", str(data))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    out = tmp_path / "results"
    rc = cli.main(["eval", "--providers", "fake", "--file", str(write_items(tmp_path)),
                   "--eval-notes", str(ev), "--out-dir", str(out)])  # fmt: skip
    assert rc == 0
    printed = capsys.readouterr().out
    assert "turns" in printed and "tasks" in printed
    [report] = list(out.glob("*.json"))
    assert json.loads(report.read_text())["eval_notes"] == str(ev.resolve())
    # The temporary eval index and personal data are gone; the real data folder is untouched.
    assert sorted(p.name for p in data.iterdir()) == ["notes"]


# ---- harder items: expect_all / expect_none ---------------------------------------------------


def test_expect_all_and_expect_none(tmp_path):
    from jarvis.evals import score_answer
    from jarvis.prompts import GENERAL_LABEL

    f = tmp_path / "e.jsonl"
    f.write_text('{"id": "h", "question": "q?", "expect_all": ["60", "300"], '
                 '"expect_none": ["yes"]}\n')  # fmt: skip
    [item] = load_items(f)
    assert item.expect_all == ["60", "300"] and item.expect_none == ["yes"]
    assert score_answer(item, f"{GENERAL_LABEL} 60 and 300 seconds.")["hit"]
    assert not score_answer(item, f"{GENERAL_LABEL} 60 seconds.")["hit"]  # one missing
    assert not score_answer(item, f"{GENERAL_LABEL} Yes: 60 and 300.")["hit"]  # forbidden


def test_expect_none_alone_is_not_enough(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text('{"id": "h", "question": "q?", "expect_none": ["yes"]}\n')
    with pytest.raises(ValueError, match="expect_any or expect_all"):
        load_items(f)


def test_docs_expect_all(eval_store, clock):
    item = EvalItem("both", "How many exchanges and parameters?", [], mode="docs",
                    expect_all=["6", "12M"])  # fmt: skip
    p = Scripted("p", ["6 exchanges [1] and 12M parameters [2].", "6 exchanges [1]."])
    report = run_eval([item, item], {"p": p}, clock, docs_store=eval_store, max_distance=None)
    assert [r["p"]["hit"] for r in report["results"]] == [True, False]


def test_the_shipped_hard_set():
    items = load_items(REPO / "evals" / "hard.jsonl")
    assert len(items) >= 8 and len({i.id for i in items}) == len(items)
    assert {i.mode for i in items} == {"docs", "general"}
