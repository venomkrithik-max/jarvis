"""Hybrid retrieval: vector search plus keyword search, fused by rank.

MiniLM misses literal matches that matter in personal notes: "my major project" never
retrieved `veritas-ai.md`, whose title says "major project Phase II". A small keyword pass
over the indexed chunks (idf-weighted terms, with a bonus for two-word phrases from the
question) finds those, and reciprocal rank fusion merges both lists. At most
MAX_PER_SOURCE chunks come from one note, so a question that needs two notes sees both.

Admission ("is anything relevant?") stays strict: a vector hit must be under the distance
cutoff; a keyword-only hit must match a two-word phrase from the question or at least half of
its content words. Nothing admitted -> "not found", decided before any model call.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from jarvis.rag.store import Hit, VectorStore

__all__ = ["MAX_PER_SOURCE", "content_terms", "hybrid_retrieve", "keyword_hits"]

MAX_PER_SOURCE = 2
KEYWORD_LIMIT = 20000  # chunks; above this the keyword pass is skipped (vector only)
RRF_K = 60
_WORD = re.compile(r"[a-z0-9][a-z0-9-]*")
_STOP = set(
    re.findall(
        r"\w+",
        "a an and are as at be been but by can could did do does for from had has have how i if in "
        "is it its me my of on or our so than that the their them then there these they this those "
        "to up was we were what when where which who whom why will with would you your also any "
        "all about tell show give list find please many much some get got am",
    )
)


def content_terms(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


def _phrases(question: str) -> set[str]:
    """Adjacent content-word pairs, in question order ("major project", "course code")."""
    words = _WORD.findall(question.lower())
    out = set()
    for a, b in zip(words, words[1:], strict=False):
        if a not in _STOP and b not in _STOP and len(a) > 1 and len(b) > 1:
            out.add(f"{a} {b}")
    return out


def keyword_hits(question: str, chunks: list[Hit], k: int = 10) -> list[Hit]:
    """Chunks that match the question's words, best first. Only admitted matches are returned."""
    terms = list(dict.fromkeys(content_terms(question)))
    if not terms or not chunks:
        return []
    phrases = _phrases(question)
    texts = [" ".join(_WORD.findall(c.text.lower())) for c in chunks]
    docsets = [set(t.split()) for t in texts]
    n = len(chunks)
    df = Counter(t for s in docsets for t in terms if t in s)
    idf = {t: math.log(1 + n / (1 + df[t])) for t in terms}
    need = max(2, math.ceil(len(terms) / 2))
    scored = []
    for chunk, text, words in zip(chunks, texts, docsets, strict=True):
        matched = [t for t in terms if t in words]
        hit_phrases = [p for p in phrases if p in text]
        if not hit_phrases and len(matched) < need:  # one stray word is never enough
            continue
        score = sum(idf[t] for t in matched) + sum(
            2 * (idf.get(p.split()[0], 1) + idf.get(p.split()[1], 1)) for p in hit_phrases
        )
        scored.append((score, chunk))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


def hybrid_retrieve(store: VectorStore, question: str, k: int = 6,
                    max_distance: float | None = 0.8, pool: int = 10) -> list[Hit]:  # fmt: skip
    vector = store.query(question, k=pool)
    distance = {h.id: h.distance for h in vector}
    admitted_vec = [h for h in vector if max_distance is None or h.distance <= max_distance]
    keyword: list[Hit] = []
    if store.count() <= KEYWORD_LIMIT:
        keyword = keyword_hits(question, store.all_chunks(), k=pool)

    fused: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for ranked in (admitted_vec, keyword):
        for rank, h in enumerate(ranked):
            fused[h.id] = fused.get(h.id, 0.0) + 1.0 / (RRF_K + rank)
            by_id.setdefault(h.id, h)

    out: list[Hit] = []
    per_source: Counter[str] = Counter()
    for hid in sorted(fused, key=lambda i: -fused[i]):
        h = by_id[hid]
        src = str(h.metadata.get("source", ""))
        if per_source[src] >= MAX_PER_SOURCE:
            continue
        per_source[src] += 1
        # keyword-only hits keep their real vector distance when known (else 1.0, "keyword")
        out.append(Hit(h.id, h.text, h.metadata, distance.get(hid, 1.0)))
        if len(out) >= k:
            break
    return out
