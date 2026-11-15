"""Deterministic offline provider: extracts the most question-relevant sentences
from the numbered sources in the prompt and cites them. Used for tests and demos."""

from __future__ import annotations

import re

from jarvis.llm.base import Message

NOT_FOUND = "I couldn't find this in the indexed documents."
_SOURCE_BLOCK = re.compile(r"^\[(\d+)\]([^\n]*)\n(.*?)(?=^\[\d+\]|\Z)", re.M | re.S)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "be",
        "what",
        "when",
        "who",
        "how",
        "which",
        "do",
        "does",
        "i",
        "my",
        "me",
        "can",
        "there",
        "any",
    }
)


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


class FakeProvider:
    name = "fake"

    def complete(self, system: str, messages: list[Message]) -> str:
        prompt = messages[-1].content
        sources_part, _, question_part = prompt.rpartition("\nQuestion:")
        question = _words(question_part)
        sentences: list[tuple[int, set[str], str]] = []
        for num, header, body in _SOURCE_BLOCK.findall(sources_part):
            for sent in re.split(r"(?<=[.!?])\s+|\n+", body):
                if sent.strip():
                    sentences.append((int(num), _words(header), sent.strip()))
        # IDF-style weighting: a question word that appears in few sentences is more telling.
        df: dict[str, int] = {}
        for _, _, sent in sentences:
            for w in _words(sent) & question:
                df[w] = df.get(w, 0) + 1
        scored = []
        # Words already in the source title are topic words ("merit scholarship"), not the
        # answer-bearing ones ("income"), so they count for less.
        for num, header, sent in sentences:
            score = sum((0.25 if w in header else 1.0) / df[w] for w in _words(sent) & question)
            if score:
                scored.append((score, -num, sent))
        if not scored:
            return NOT_FOUND
        scored.sort(reverse=True)
        return " ".join(f"{sent} [{-neg}]" for _, neg, sent in scored[:2])
