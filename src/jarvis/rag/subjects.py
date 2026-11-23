"""Close-match routing: questions that name something your notes define go to docs mode.

"What is the code for Big Data Analytics?" has no "my" and no "in my notes", so the rules sent
it to general mode, and the general model talked about programming languages. But "Big Data
Analytics" is a subject name in your timetable. This builds, from the indexed notes, the set
of **names** (multi-word Title Case phrases such as "Big Data Analytics", "Data Security and
Privacy", "Machine Learning-II") and **codes** (BAI702, BCS714D) your notes contain, and the
router sends a question to docs when:

- it contains one of your codes ("when is BAI702?"), or
- it names one of your subjects **and** asks for a detail notes hold (code, date, time, room,
  deadline...): "code for Big Data Analytics", "when is Data Security and Privacy".

"What is machine learning?" names no detail, so it stays general. Only active with
JARVIS_DOCS_PROVIDER=auto|local, where private notes are answered on this Mac. If the notes
turn out not to answer, a close-match question still gets a labelled general answer (it never
asked about the notes explicitly).
"""

from __future__ import annotations

import re

from jarvis.rag.store import Hit

__all__ = ["NoteSubjects"]

_CODE = re.compile(r"\b[A-Z]{2,}[0-9]{2,}[A-Z0-9]*\b")
_CAP = r"[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*"
_JOIN = r"(?:\s+(?:and|of|to|for|in|the|&)\s+|\s+)"
_PHRASE = re.compile(rf"\b{_CAP}(?:{_JOIN}{_CAP})+\b")
_DETAIL = re.compile(
    r"\b(?:code|codes|date|dates|when|time|timing|timings|slot|room|venue|deadline|due|schedule|"
    r"marks?|score|result|status|syllabus|exam|test|where|which day|what day)\b",
    re.I,
)
_LEADING_JUNK = {"the", "a", "an", "and", "of", "to", "for", "in", "one", "my"}
MAX_CHUNKS = 20000


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


class NoteSubjects:
    def __init__(self, names: set[str], codes: set[str]) -> None:
        self.names = {n for n in names if len(n) >= 6}
        self.codes = codes

    @classmethod
    def from_chunks(cls, chunks: list[Hit]) -> NoteSubjects:
        names: set[str] = set()
        codes: set[str] = set()
        for c in chunks[:MAX_CHUNKS]:
            text = f"{c.metadata.get('title', '')}\n{c.text}"
            codes.update(m.group(0).lower() for m in _CODE.finditer(text))
            for line in text.splitlines():
                for m in _PHRASE.finditer(line):
                    words = m.group(0).split()
                    while words and words[0].lower() in _LEADING_JUNK:
                        words.pop(0)
                    if len(words) >= 2:
                        names.add(_norm(" ".join(words)))
        return cls(names, codes)

    def match(self, question: str) -> str | None:
        """The name or code that makes this a notes question, or None."""
        q = _norm(question)
        for code in self.codes:
            if re.search(rf"(?<![a-z0-9]){re.escape(code)}(?![a-z0-9])", q):
                return code.upper()
        if not _DETAIL.search(question):
            return None
        hits = [n for n in self.names if re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", q)]
        return max(hits, key=len) if hits else None
