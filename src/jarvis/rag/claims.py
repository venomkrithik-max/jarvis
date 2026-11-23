"""Claim check: every code, date, time and number in a cited answer must appear in the cited text.

The citation check alone proves only that each [n] matches a retrieved passage. On 2026-11-23
the local model invented "BAI703 (Data Security and Privacy)" and attached a real citation.
This check catches that: it pulls the concrete facts out of the answer (subject codes like
BAI702, times like 11:30, numbers like 24 or 29.1) and requires each one to appear in the
passages the answer cites. The question itself and today's date (the live state) also count as
support, so "tomorrow is 24 November" is fine. Numbers written as words in the notes ("three
tests") support the digit, and the reverse.

What it does not do: judge prose, names or reasoning. A number the model *computed* (a sum, a
difference) isn't in any note, so it fails the check: Jarvis then says it's not sure instead of
stating it.
"""

from __future__ import annotations

import re

__all__ = ["unsupported_facts"]

_CODE = re.compile(r"\b[A-Z]{2,}[0-9]{2,}[A-Z0-9]*\b")
_TIME = re.compile(r"(?<![\d:.])(\d{1,2})[:.](\d{2})(?![\d:])")
_NUMBER = re.compile(r"(?<![A-Za-z0-9.,])\d+(?:[.,]\d+)?")
_MARKER = re.compile(r"\[\d+\]")
_LIST_NUMBER = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_WORDS = re.findall(
    r"\w+",
    "zero one two three four five six seven eight nine ten eleven "
    "twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
)


def _facts(answer: str) -> list[str]:
    text = _LIST_NUMBER.sub("", _MARKER.sub(" ", answer))
    facts: list[str] = []
    for m in _CODE.finditer(text):
        facts.append(m.group(0))
    text = _CODE.sub(" ", text)
    for m in _TIME.finditer(text):
        facts.append(f"{int(m[1])}:{m[2]}")
    text = _TIME.sub(" ", text)
    facts += [m.group(0).replace(",", "") for m in _NUMBER.finditer(text)]
    return list(dict.fromkeys(facts))


def _supported(fact: str, corpus: str) -> bool:
    if _CODE.fullmatch(fact):
        return re.search(rf"(?<![A-Za-z0-9]){re.escape(fact.lower())}(?![A-Za-z0-9])",
                         corpus) is not None  # fmt: skip
    if ":" in fact:
        h, mm = fact.split(":")
        return re.search(rf"(?<!\d)0?{int(h)}[:.]{mm}(?!\d)", corpus) is not None
    if re.search(rf"(?<![\d.:]){re.escape(fact)}(?!\d|[.:]\d)", corpus):
        return True
    if fact.isdigit() and int(fact) < len(_WORDS):
        return re.search(rf"\b{_WORDS[int(fact)]}\b", corpus) is not None
    return False


def unsupported_facts(answer: str, cited_texts: list[str], extra: str = "") -> list[str]:
    """Codes, times and numbers in `answer` that none of `cited_texts` (or `extra`) contains."""
    corpus = "\n".join([*cited_texts, extra]).lower()
    corpus_words = corpus
    # "three" in the answer is fine when the notes say 3: map number words back to digits
    for i, w in enumerate(_WORDS):
        if re.search(rf"\b{w}\b", corpus_words):
            corpus += f"\n{i}"
    return [f for f in _facts(answer) if not _supported(f, corpus)]
