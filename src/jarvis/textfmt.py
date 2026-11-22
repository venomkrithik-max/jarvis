"""plain_text(): show Markdown answers plainly in a terminal.

- `**bold**` loses its asterisks.
- `* item` and `+ item` bullets become `- item` (indentation kept; numbered lists unchanged).
- Untouched: citation markers like [1], inline code (`**kwargs`), fenced code blocks, and
  arithmetic such as `2 * 3`.
Display only: the stored answer and the citation check see the original text.
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"^\s*```")
_INLINE_CODE = re.compile(r"(`[^`\n]*`)")
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_BULLET = re.compile(r"^(\s*)[*+]\s+")


def plain_text(text: str) -> str:
    out, in_code = [], False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
        line = _BULLET.sub(r"\1- ", line)
        parts = _INLINE_CODE.split(line)  # odd indices are inline code: leave them alone
        out.append("".join(p if i % 2 else _BOLD.sub(r"\1", p) for i, p in enumerate(parts)))
    return "\n".join(out)
