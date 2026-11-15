from jarvis.ingest.pipeline import ingest_dir
from jarvis.llm.base import LLMResponse, Message
from jarvis.llm.fake import NOT_FOUND
from jarvis.rag.answer import SYSTEM_PROMPT, answer_question


class RecordingProvider:
    name = "recording"

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[tuple[str, list[Message]]] = []

    def chat(self, system, messages, tools=None):
        self.calls.append((system, messages))
        return LLMResponse(text=self.reply)


def test_answer_cites_the_right_source(raw_dir, store):
    from jarvis.llm.fake import FakeProvider

    ingest_dir(raw_dir, store)
    ans = answer_question(
        "What is the last date to pay the examination fee?",
        store,
        FakeProvider(),
        max_distance=None,
    )
    assert ans.found
    assert "20 November 2026" in ans.text
    assert ans.citations
    assert ans.citations[0].source == "sample_circular.txt"
    assert ans.citations[0].url == "https://example.org/circulars/exam-fee"


def test_pdf_citation_has_page_number(raw_dir, store):
    from jarvis.llm.fake import FakeProvider

    ingest_dir(raw_dir, store)
    ans = answer_question(
        "What is the internship stipend per month?", store, FakeProvider(), max_distance=None
    )
    pdf_cites = [c for c in ans.citations if c.source == "sample_internship.pdf"]
    assert pdf_cites and pdf_cites[0].page == 2


def test_prompt_contains_numbered_sources_and_rules(raw_dir, store):
    ingest_dir(raw_dir, store)
    provider = RecordingProvider("Rs 20,000 per year [1].")
    answer_question("scholarship award amount", store, provider, k=3, max_distance=None)
    system, messages = provider.calls[0]
    assert system == SYSTEM_PROMPT
    assert messages[-1].content.startswith("Sources:\n\n[1] ")
    assert "Question: scholarship award amount" in messages[-1].content


def test_hallucinated_citation_numbers_are_dropped(raw_dir, store):
    ingest_dir(raw_dir, store)
    provider = RecordingProvider("Something [1] and something else [42].")
    ans = answer_question("scholarship", store, provider, k=2, max_distance=None)
    assert [c.n for c in ans.citations] == [1]


def test_nothing_relevant_short_circuits_without_llm_call(raw_dir, store):
    ingest_dir(raw_dir, store)
    provider = RecordingProvider("should not be called")
    ans = answer_question("quantum chromodynamics lattice gauge", store, provider, max_distance=0.5)
    assert ans.text == NOT_FOUND and not ans.found
    assert provider.calls == []


def test_empty_store(store):
    ans = answer_question("anything", store, RecordingProvider("x"))
    assert not ans.found


def test_fake_provider_never_quotes_the_question_and_prefers_specific_facts():
    from jarvis.llm.fake import FakeProvider

    prompt = (
        "Sources:\n\n[1] Merit Scholarship (x)\nThe Merit Scholarship supports students.\n"
        "Annual family income | Below Rs 2,50,000\n\n"
        "Question: What is the income limit for the merit scholarship?"
    )
    out = FakeProvider().chat("", [Message(role="user", content=prompt)]).text
    assert "Question" not in out
    assert out.startswith("Annual family income | Below Rs 2,50,000 [1]")


def test_invalid_citation_markers_are_stripped_and_flagged(raw_dir, store):
    ingest_dir(raw_dir, store)
    provider = RecordingProvider("Fee is due 20 November 2026 [1]. Late fee Rs 900 [9].")
    ans = answer_question("exam fee last date", store, provider, k=2, max_distance=None)
    assert [c.n for c in ans.citations] == [1]
    assert ans.invalid_citations == [9]
    body, _, note = ans.text.partition("\n\n")
    assert body == "Fee is due 20 November 2026 [1]. Late fee Rs 900."
    assert "[9]" in note
