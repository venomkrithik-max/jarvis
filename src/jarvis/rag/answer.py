"""Retrieve -> build a numbered-source prompt -> ask the LLM -> return answer + citations."""

from __future__ import annotations

from dataclasses import dataclass, field

from jarvis.llm.base import LLMProvider, Message
from jarvis.prompts import INVALID_CITATION_NOTE, NOT_FOUND, RAG_SYSTEM_PROMPT
from jarvis.rag.citations import Citation, cited_numbers, format_markers, strip_markers
from jarvis.rag.store import Hit, VectorStore

__all__ = ["SYSTEM_PROMPT", "Answer", "Citation", "answer_question", "format_context"]

SYSTEM_PROMPT = RAG_SYSTEM_PROMPT


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)  # sources actually cited
    hits: list[Hit] = field(default_factory=list)  # everything retrieved (for evals)
    invalid_citations: list[int] = field(default_factory=list)  # stripped [n] markers

    @property
    def found(self) -> bool:
        return self.text.strip() != NOT_FOUND


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        m = h.metadata
        page = f", page {m['page']}" if m.get("page") else ""
        header = f"[{n}] {m.get('title', '')} ({m.get('url') or m.get('source')}{page})"
        blocks.append(f"{header}\n{h.text}")
    return "\n\n".join(blocks)


def answer_question(
    question: str,
    store: VectorStore,
    provider: LLMProvider,
    k: int = 5,
    max_distance: float | None = 0.8,
) -> Answer:
    hits = store.query(question, k=k)
    if max_distance is not None:
        hits = [h for h in hits if h.distance <= max_distance]
    if not hits:
        return Answer(text=NOT_FOUND)

    prompt = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"
    text = provider.chat(SYSTEM_PROMPT, [Message(role="user", content=prompt)]).text.strip()

    cited = cited_numbers(text)
    invalid = [n for n in cited if not 1 <= n <= len(hits)]
    citations = [Citation.from_hit(n, hits[n - 1]) for n in sorted(cited) if n not in invalid]
    if invalid:  # never let one valid marker vouch for made-up ones
        note = INVALID_CITATION_NOTE.format(markers=format_markers(invalid))
        text = f"{strip_markers(text, set(invalid))}\n\n{note}"
    return Answer(text=text, citations=citations, hits=hits, invalid_citations=invalid)
