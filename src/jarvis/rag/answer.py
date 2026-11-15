"""Retrieve -> build a numbered-source prompt -> ask the LLM -> return answer + citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from jarvis.llm.base import LLMProvider, Message
from jarvis.prompts import NOT_FOUND, RAG_SYSTEM_PROMPT
from jarvis.rag.citations import Citation
from jarvis.rag.store import Hit, VectorStore

__all__ = ["SYSTEM_PROMPT", "Answer", "Citation", "answer_question", "format_context"]

SYSTEM_PROMPT = RAG_SYSTEM_PROMPT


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
    text = provider.chat(SYSTEM_PROMPT, [Message(role="user", content=prompt)]).text.strip()

    cited_nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    citations = [  # drop hallucinated citation numbers
        Citation.from_hit(n, hits[n - 1]) for n in cited_nums if 1 <= n <= len(hits)
    ]
    return Answer(text=text, citations=citations, hits=hits)
