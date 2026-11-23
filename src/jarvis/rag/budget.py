"""Context budget for the local model. (Idea from Roamies; no code copied.)

llama-server runs with a fixed window (JARVIS_LOCAL_CTX, default 8192 tokens, the `-c` that
`jarvis local start` passes). If a request is bigger, the server cuts it or fails, silently
losing passages. So Jarvis fits each request to **half** the window, leaving the other half
for the answer and one correction round:

1. drop the oldest chat-history turns first (they matter least);
2. then the lowest-ranked passages (retrieval order is best-first), always keeping one.

Tokens are estimated from characters (about 3.2 per token for English with a 4k-32k BPE; a
deliberate overestimate, so we trim a little early rather than late). The trace says what was
dropped, so nothing disappears unannounced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from jarvis.llm.base import Message
from jarvis.rag.store import Hit

__all__ = ["DEFAULT_CTX", "Fitted", "estimate_tokens", "fit_request"]

DEFAULT_CTX = 8192
CHARS_PER_TOKEN = 3.2
PASSAGE_OVERHEAD = 30  # tokens for the "[n] title (source)" header and spacing


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


@dataclass
class Fitted:
    history: list[Message]
    hits: list[Hit]
    dropped_turns: int = 0
    dropped_passages: list[str] = field(default_factory=list)  # chunk ids
    tokens: int = 0
    budget: int = 0

    def note(self) -> str:
        parts = []
        if self.dropped_turns:
            parts.append(f"{self.dropped_turns} older chat message(s)")
        if self.dropped_passages:
            parts.append(f"{len(self.dropped_passages)} lower-ranked passage(s)")
        return ("dropped " + " and ".join(parts) + f" to fit the local model's window "
                f"(~{self.tokens}/{self.budget} tokens)") if parts else ""  # fmt: skip


def fit_request(system: str, question: str, history: list[Message], hits: list[Hit],
                ctx: int = DEFAULT_CTX) -> Fitted:  # fmt: skip
    budget = max(512, ctx // 2)
    fixed = estimate_tokens(system) + estimate_tokens(question) + 20
    history, hits = list(history), list(hits)

    def total() -> int:
        return (fixed + sum(estimate_tokens(m.content or "") + 4 for m in history)
                + sum(estimate_tokens(h.text) + PASSAGE_OVERHEAD for h in hits))  # fmt: skip

    dropped_turns, dropped = 0, []
    while total() > budget and history:
        history.pop(0)  # oldest first
        dropped_turns += 1
    while total() > budget and len(hits) > 1:
        dropped.append(hits.pop().id)  # lowest-ranked first
    return Fitted(history, hits, dropped_turns, dropped, total(), budget)
