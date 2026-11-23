"""Close-match routing: naming a subject or code from your notes (plus a detail) -> docs."""

from jarvis.llm.base import LLMResponse
from jarvis.prompts import GENERAL_LABEL, NOT_FOUND
from jarvis.rag.store import Hit
from jarvis.rag.subjects import NoteSubjects
from jarvis.router import Mode, route

TIMETABLE = """# 7th semester improvement tests
- 9:30 AM to 11:00 AM: Data Security and Privacy (BAD703)
- 2:30 PM to 4:00 PM: Big Data Analytics (BCS714D)
- 11:30 AM to 1:00 PM: Machine Learning-II (BAI702)
One day I went to the park."""


def subjects():
    return NoteSubjects.from_chunks([Hit("t", TIMETABLE, {"title": "Timetable"}, 0.0)])


def test_names_and_codes_are_learned_from_the_notes():
    s = subjects()
    assert {"big data analytics", "data security and privacy", "machine learning-ii"} <= s.names
    assert {"bad703", "bcs714d", "bai702"} <= s.codes
    assert "one day" not in s.names  # sentence starts are not subjects ("One" is junk)


def test_a_subject_with_a_detail_or_a_code_matches():
    s = subjects()
    assert s.match("What is the code for Big Data Analytics?") == "big data analytics"
    assert s.match("when is data security and privacy") == "data security and privacy"
    assert s.match("Which room is BCS714D in?") == "BCS714D"


def test_definitional_and_unrelated_questions_do_not_match():
    s = subjects()
    assert s.match("What is big data analytics?") is None  # no detail asked: general knowledge
    assert s.match("Explain machine learning") is None
    assert s.match("What is the code for a binary search?") is None


def test_router_close_match_stage_order():
    m = subjects().match
    r = route("What is the code for Big Data Analytics?", subjects=m)
    assert r.mode is Mode.DOCS and r.stage == "close-match" and "big data analytics" in r.reason
    assert route("remind me about Big Data Analytics code at 6pm", subjects=m).mode is Mode.PERSONAL
    assert route("What is the code for Big Data Analytics?").mode is Mode.GENERAL  # off by default


def test_close_match_not_found_adds_a_labelled_general_answer(tmp_path, clock):
    """Private path: the local model says not found -> a general answer is added (question only)."""
    from jarvis.assistant import Assistant
    from jarvis.ingest.pipeline import ingest_dir
    from jarvis.personal import PersonalAssistant
    from jarvis.rag.embeddings import HashEmbedder
    from jarvis.rag.privacy import DocsGate, NotePrivacy
    from jarvis.rag.store import VectorStore
    from jarvis.tools import create_tools
    from jarvis.tools.reminders import ReminderStore
    from tests.test_private_docs import Recording

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "t.md").write_text(TIMETABLE)
    store = VectorStore(tmp_path / "c", HashEmbedder(), collection="subjects")
    ingest_dir(notes, store)
    local = Recording([LLMResponse(text=NOT_FOUND), LLMResponse(text="A general answer.")],
                      name="local")  # fmt: skip
    gemini = Recording([])
    gate = DocsGate("auto", store, NotePrivacy(notes), local, clock, max_distance=None)
    a = Assistant(gemini, create_tools(store, clock, reminders_path=tmp_path / "r.json"),
                  PersonalAssistant(ReminderStore(tmp_path / "r.json", clock), tmp_path / "m",
                                    clock),
                  clock, docs_gate=gate, general_llm=local,
                  subjects=NoteSubjects.from_chunks(store.all_chunks()).match)  # fmt: skip
    r = a.ask("What is the syllabus for Big Data Analytics?")
    assert r.route.stage == "close-match" and r.fallback
    assert r.text.startswith(NOT_FOUND) and GENERAL_LABEL in r.text
    assert gemini.calls == []  # private notes and the fallback both stayed local
    general_call = local.calls[1]
    assert "Sources:" not in " ".join(m.content for m in general_call.messages)  # no notes sent
