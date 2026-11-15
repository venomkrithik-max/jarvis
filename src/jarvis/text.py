"""Small text helpers shared by tools."""

from __future__ import annotations

import re

# Split after . ! ? or on newlines, but not after common abbreviations ("Rs. 500", "No. 12").
_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\bRs\.)(?<!\brs\.)(?<!\bNo\.)(?<!\bno\.)(?<!\bSl\.)(?<!\bDr\.)(?<!\bSt\.)\s+|\n+"
)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(text) if s and s.strip()]
