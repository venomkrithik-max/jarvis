"""Context budget: requests to the local model fit half its window (oldest history, then the
lowest-ranked passages, are dropped first; one passage always stays)."""

from jarvis.llm.base import LLMResponse, Message
from jarvis.llm.fake import FakeProvider
from jarvis.rag.budget import estimate_tokens, fit_request
from jarvis.rag.privacy import answer_from_hits
from jarvis.rag.store import Hit


def hit(i, size=800):
    return Hit(f"n{i}", f"passage {i} " + "w" * size, {"source": f"n{i}.md", "title": f"N{i}"},
               0.1 * i)  # fmt: skip


def test_small_requests_are_untouched():
    f = fit_request("sys", "q?", [Message("user", "hi")], [hit(1), hit(2)], ctx=8192)
    assert len(f.history) == 1 and len(f.hits) == 2 and f.note() == ""
    assert f.tokens <= f.budget == 4096


def test_oldest_history_goes_first_then_lowest_ranked_passages():
    history = [Message("user", f"old {i} " + "h" * 2000) for i in range(6)]
    hits = [hit(i, 2000) for i in range(1, 7)]
    f = fit_request("s" * 400, "question?", history, hits, ctx=4096)  # budget 2048 tokens
    assert f.tokens <= f.budget
    assert f.history == [] and f.dropped_turns == 6  # all history before any passage
    assert [h.id for h in f.hits] == [f"n{i}" for i in range(1, len(f.hits) + 1)]  # best kept
    assert f.dropped_passages and f.dropped_passages[0] == "n6"
    assert "older chat message" in f.note() and "lower-ranked passage" in f.note()


def test_one_passage_always_stays():
    f = fit_request("s", "q", [], [hit(1, 50_000), hit(2, 50_000)], ctx=2048)
    assert [h.id for h in f.hits] == ["n1"]


def test_estimate_overestimates_rather_than_under():
    assert estimate_tokens("word " * 100) >= 100 and estimate_tokens("") == 0


def test_local_docs_answer_reports_what_was_dropped(clock):
    llm = FakeProvider([LLMResponse(text="passage 1 says so [1].")])
    hits = [hit(i, 3000) for i in range(1, 7)]
    res = answer_from_hits("what?", hits, llm, clock, ctx=4096)
    sent = llm.calls[0].messages[-1].content
    assert "passage 1" in sent and "passage 6" not in sent  # the lowest-ranked was dropped
    assert len(res.sources) < 6 and "lower-ranked passage" in res.budget_note


def test_local_ctx_setting(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.setenv("JARVIS_LOCAL_CTX", "16384")
    assert Settings.from_env().local_ctx == 16384
