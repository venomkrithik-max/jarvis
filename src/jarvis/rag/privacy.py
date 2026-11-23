"""Which passages may leave the Mac, and the local-only docs path for the ones that may not.

JARVIS_DOCS_PROVIDER picks who answers docs questions:

- `gemini` (default): the main provider's cited agent, as before.
- `local`: every docs answer comes from the local model; nothing from the notes folder goes out.
- `auto` (recommended): Jarvis retrieves the passages itself, on this Mac, *before* any model
  call. If any of them is private, the local model answers; only when every passage is public
  may the main provider (Gemini) answer, and even then its search tool returns public passages
  only.

**Notes are private by default.** A note is public only when its front matter says so, read
from the file on disk at question time (so removing the flag takes effect without re-indexing):

    ---
    public: true
    ---

`private: true` always wins. PDFs and saved web pages can opt in through `manifest.json`
(`"public": true`). A passage the sensitive-data filter flags (ID numbers, card numbers,
passwords...) is treated as private even in a public note. Anything that can't be checked
(missing file, a path outside the notes folder, unreadable front matter) is private.

Other rules:

- "Not found" is decided by retrieval, before any model call: no passage under the distance
  cutoff means Jarvis says so itself, with no model involved.
- **No silent fallback.** If the local model is needed and isn't running, Jarvis says so and
  stops. Private passages are never sent to Gemini instead.
- Codes, dates, times and numbers in the answer must appear in the cited passages
  (rag/claims.py); one correction round, then "I'm not sure" instead of the answer.
- The local answer is cite-checked like the agent's: [n] must match a retrieved passage; one
  correction round, then made-up markers are stripped and flagged, and an answer with no valid
  citation is not stated as fact.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.agent.loop import live_state
from jarvis.clock import Clock
from jarvis.ingest.manifest import load_manifest
from jarvis.llm.base import LLMProvider, Message, ProviderError
from jarvis.prompts import (
    CITATION_NUDGE,
    CLAIM_NUDGE,
    COULDNT_VERIFY,
    INVALID_CITATION_NOTE,
    INVALID_CITATION_NUDGE,
    NOT_FOUND,
    NOT_SURE,
    RAG_SYSTEM_PROMPT,
)
from jarvis.rag.answer import format_context
from jarvis.rag.budget import DEFAULT_CTX, fit_request
from jarvis.rag.citations import Citation, cited_numbers, format_markers, strip_markers
from jarvis.rag.claims import unsupported_facts
from jarvis.rag.hybrid import hybrid_retrieve
from jarvis.rag.store import Hit, VectorStore
from jarvis.sensitive import find_sensitive

__all__ = [
    "DOCS_PROVIDERS", "LOCAL_NEEDED", "DocsGate", "LocalDocsAnswer", "NotePrivacy",
    "split_front_matter",
]  # fmt: skip

DOCS_PROVIDERS = ("gemini", "local", "auto")
TEXT_SUFFIXES = {".md", ".txt"}
_TRUE = {"true", "yes", "1", "on"}
_FRONT = re.compile(r"\A﻿?---[ \t]*\r?\n(.*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)", re.S)
_LINE = re.compile(r"^([A-Za-z][\w-]*)\s*:\s*(.*?)\s*$")

LOCAL_NEEDED = (
    "This answer needs passages from private notes, so only the local model may answer it, and "
    "it isn't available: {error} Jarvis won't send private notes to Gemini instead."
)


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """({key: value}, body) for a leading `---` block of `key: value` lines; else ({}, text)."""
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if lm := _LINE.match(line):
            meta[lm.group(1).lower()] = lm.group(2).strip().strip("'\"")
    return meta, text[m.end() :]


def _flag(meta: dict, key: str) -> bool:
    return str(meta.get(key, "")).strip().lower() in _TRUE


class NotePrivacy:
    """Decides, per passage and at question time, whether it may go to a cloud model."""

    def __init__(self, notes_dir: Path) -> None:
        self.root = Path(notes_dir).resolve()

    def note_is_public(self, source: str) -> bool:
        if not source:
            return False
        path = (self.root / source).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            return False
        if path.suffix.lower() in TEXT_SUFFIXES:
            try:
                head = path.read_text(encoding="utf-8", errors="replace")[:8192]
            except OSError:
                return False
            meta, _ = split_front_matter(head)
        else:
            try:
                meta = load_manifest(self.root).get(source, {})
            except (OSError, ValueError):
                return False
        return _flag(meta, "public") and not _flag(meta, "private")

    def is_public(self, hit: Hit) -> bool:
        if find_sensitive(hit.text):
            return False
        return self.note_is_public(str(hit.metadata.get("source", "")))


@dataclass
class LocalDocsAnswer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[Citation] = field(default_factory=list)  # every passage shown to the model
    stop_reason: str = "answer"  # answer | not_found | unverified | unsure
    invalid_citations: list[int] = field(default_factory=list)
    calls: int = 0
    budget_note: str = ""  # what was dropped to fit the window, if anything


@dataclass
class DocsGate:
    """Retrieval and the private/public decision, done by Jarvis before any model sees text."""

    mode: str  # local | auto
    store: VectorStore
    privacy: NotePrivacy
    local_llm: LLMProvider | None
    clock: Clock
    k: int = 6
    max_distance: float | None = 0.8
    ctx: int = DEFAULT_CTX  # the local model's window (JARVIS_LOCAL_CTX)

    def __post_init__(self) -> None:
        if self.mode not in ("local", "auto"):
            raise ValueError(f"DocsGate mode must be local or auto, got {self.mode!r}")

    def retrieve(self, question: str) -> list[Hit]:
        """Vector + keyword search, at most two chunks per note (rag/hybrid.py)."""
        return hybrid_retrieve(self.store, question, k=self.k, max_distance=self.max_distance)

    def private_hits(self, hits: list[Hit]) -> list[Hit]:
        return [h for h in hits if not self.privacy.is_public(h)]

    def must_stay_local(self, hits: list[Hit]) -> bool:
        return self.mode == "local" or bool(self.private_hits(hits))

    def allow(self) -> Callable[[Hit], bool]:
        """Filter for any search tool a cloud model can call: public passages only."""
        return self.privacy.is_public

    def answer_locally(self, question: str, hits: list[Hit],
                       history: list[Message] | None = None) -> LocalDocsAnswer:  # fmt: skip
        if self.local_llm is None:
            raise ProviderError(LOCAL_NEEDED.format(
                error="no local model is configured (set JARVIS_LOCAL_MODEL)."
            ))  # fmt: skip
        try:
            return answer_from_hits(question, hits, self.local_llm, self.clock, history,
                                    ctx=self.ctx)  # fmt: skip
        except ProviderError as exc:
            raise ProviderError(LOCAL_NEEDED.format(error=str(exc))) from exc


def answer_from_hits(question: str, hits: list[Hit], llm: LLMProvider, clock: Clock,
                     history: list[Message] | None = None,
                     ctx: int = DEFAULT_CTX, style: str = "") -> LocalDocsAnswer:  # fmt: skip
    """One cited answer from passages Jarvis already retrieved. No tools. One citation correction
    and one claim correction at most; then made-up markers are stripped, and an answer whose
    codes, dates or numbers aren't in its cited passages becomes "I'm not sure"."""
    if not hits:
        return LocalDocsAnswer(NOT_FOUND, stop_reason="not_found")
    system = (
        f"{RAG_SYSTEM_PROMPT}\n\n{style}\n\n{live_state(clock)}"
        if style
        else (f"{RAG_SYSTEM_PROMPT}\n\n{live_state(clock)}")
    )
    fitted = fit_request(system, question, history or [], hits, ctx)  # half the window, at most
    hits = fitted.hits
    sources = [Citation.from_hit(n, h) for n, h in enumerate(hits, start=1)]
    prompt = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"
    messages = [*fitted.history, Message("user", prompt)]
    calls = 0
    cite_nudged = claim_nudged = False
    extra = f"{question}\n{live_state(clock)}"
    for _ in range(3):
        calls += 1
        text = llm.chat(system, messages, []).text.strip()
        if text.startswith(NOT_FOUND) or not text:
            return LocalDocsAnswer(
                NOT_FOUND, [], sources, "not_found", calls=calls, budget_note=fitted.note()
            )
        markers = cited_numbers(text)
        invalid = sorted(n for n in markers if not 1 <= n <= len(hits))
        valid = [sources[n - 1] for n in sorted(markers) if n not in invalid]
        note = ""
        if invalid or not valid:
            if not cite_nudged:
                cite_nudged = True
                nudge = (
                    INVALID_CITATION_NUDGE.format(markers=format_markers(invalid))
                    if valid
                    else CITATION_NUDGE
                ).replace("tool results", "the sources")
                messages += [Message("assistant", text), Message("user", nudge)]
                continue
            if not valid:
                break
            text = strip_markers(text, set(invalid))  # keep the verified part, flag the rest
            note = "\n\n" + INVALID_CITATION_NOTE.format(markers=format_markers(invalid))
        missing = unsupported_facts(text, [hits[c.n - 1].text for c in valid], extra)
        if not missing:
            return LocalDocsAnswer(
                text + note, valid, sources, "answer", invalid, calls, fitted.note()
            )
        facts = ", ".join(missing)
        if not claim_nudged and not note:
            claim_nudged = True
            messages += [Message("assistant", text),
                         Message("user", CLAIM_NUDGE.format(facts=facts))]  # fmt: skip
            continue
        return LocalDocsAnswer(
            NOT_SURE.format(facts=facts),
            [],
            sources,
            "unsure",
            calls=calls,
            budget_note=fitted.note(),
        )
    return LocalDocsAnswer(
        COULDNT_VERIFY, [], sources, "unverified", calls=calls, budget_note=fitted.note()
    )
