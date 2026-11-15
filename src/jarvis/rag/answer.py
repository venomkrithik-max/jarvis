"""Retrieve -> build a numbered-source prompt -> ask the LLM -> return answer + citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from jarvis.llm.base import LLMProvider, Message
from jarvis.llm.fake import NOT_FOUND
from jarvis.rag.store import Hit, VectorStore

SYSTEM_PROMPT = f"""You are Jarvis, a careful assistant for engineering students in StateX \
(VTU-affiliated colleges). Answer ONLY from the numbered sources provided.
Rules:
- Cite every factual claim with its source number in square brackets, e.g. [1] or [2][3].
- Quote dates, deadlines, amounts and eligibility limits exactly as the source states them.
- If the sources do not answer the question, reply exactly: "{NOT_FOUND}"
- Never invent URLs, circular numbers, deadlines or amounts.
- Sources can be outdated; if a source shows an academic year, mention it."""


@dataclass
class Citation:
    n: int
    title: str
    source: str
    url: str = ""
    page: int | None = None
    snippet: str = ""

    def label(self) -> str:
        where = self.url or self.source
        page = f", p.{self.page}" if self.page else ""
        return f"[{self.n}] {self.title} ({where}{page})"


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)  # sources actually cited
    hits: list[Hit] = field(default_factory=list)  # everything retrieved (for evals)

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
    text = provider.complete(SYSTEM_PROMPT, [Message(role="user", content=prompt)]).strip()

    cited_nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    citations = []
    for n in cited_nums:
        if 1 <= n <= len(hits):  # drop hallucinated citation numbers
            m = hits[n - 1].metadata
            citations.append(
                Citation(
                    n=n,
                    title=str(m.get("title", "")),
                    source=str(m.get("source", "")),
                    url=str(m.get("url", "")),
                    page=int(m["page"]) if m.get("page") else None,
                    snippet=hits[n - 1].text[:200],
                )
            )
    return Answer(text=text, citations=citations, hits=hits)
