"""Citations and the per-run ledger that gives every retrieved chunk a stable [n]."""

from __future__ import annotations

import re
from dataclasses import dataclass

from jarvis.rag.store import Hit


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

    @classmethod
    def from_hit(cls, n: int, hit: Hit) -> Citation:
        m = hit.metadata
        return cls(
            n=n,
            title=str(m.get("title", "")),
            source=str(m.get("source", "")),
            url=str(m.get("url", "")),
            page=int(m["page"]) if m.get("page") else None,
            snippet=hit.text[:200],
        )


class SourceLedger:
    """Numbers sources across all tool calls in one agent run. The same chunk keeps the same n."""

    def __init__(self) -> None:
        self._by_chunk: dict[str, int] = {}
        self._citations: list[Citation] = []
        self._texts: list[str] = []  # full passage text, for the claim check

    def cite(self, hit: Hit) -> int:
        if hit.id not in self._by_chunk:
            n = len(self._citations) + 1
            self._by_chunk[hit.id] = n
            self._citations.append(Citation.from_hit(n, hit))
            self._texts.append(hit.text)
        return self._by_chunk[hit.id]

    def get(self, n: int) -> Citation | None:
        return self._citations[n - 1] if 1 <= n <= len(self._citations) else None

    def text(self, n: int) -> str:
        return self._texts[n - 1] if 1 <= n <= len(self._texts) else ""

    def all(self) -> list[Citation]:
        return list(self._citations)

    def __len__(self) -> int:
        return len(self._citations)


_MARKER = re.compile(r"\[(\d+)\]")
_MARKER_WITH_SPACE = re.compile(r"\s*\[(\d+)\]")


def cited_numbers(text: str) -> list[int]:
    """Distinct [n] markers in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in _MARKER.findall(text)))


def strip_markers(text: str, numbers: set[int]) -> str:
    """Remove the given [n] markers (and the space before each), leave the rest untouched."""
    return _MARKER_WITH_SPACE.sub(lambda m: "" if int(m[1]) in numbers else m[0], text)


def format_markers(numbers: list[int]) -> str:
    return "".join(f"[{n}]" for n in numbers)
