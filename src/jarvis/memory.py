"""Personal memory: notes and tasks in data/memory.json (gitignored, local only).

Writes are refused when the text contains sensitive data (see sensitive.py). Entries are never
sent to an LLM by this module; personal mode renders them locally.

Duplicates are merged: saving a note (or open task) that near_duplicate() matches updates the
existing entry to the newest wording instead of adding another. `dedupe()` merges duplicates
already in the file, keeping the oldest id and the newest wording.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from jarvis.clock import Clock
from jarvis.sensitive import SensitiveDataError, check_safe_to_store
from jarvis.storage import read_json, write_json_atomic

__all__ = ["KINDS", "Entry", "MemoryStore", "SensitiveDataError", "near_duplicate"]

KINDS = ("note", "task")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "is",
        "are",
        "my",
        "about",
        "what",
        "where",
        "did",
        "i",
        "note",
        "notes",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "when",
        "how",
    ]
)


_ARTICLES = frozenset({"a", "an", "the"})
_NEGATIONS = frozenset({"not", "no", "never", "nt", "isnt", "dont", "doesnt", "cant", "wont"})
_NUMBER = re.compile(r"\d+(?:[.:]\d+)?")
SIMILARITY = 0.8


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower().replace("'", "")) if w not in _ARTICLES]


def near_duplicate(a: str, b: str, *, exact: bool = False) -> bool:
    """Same note in other words: equal after normalising, or >= 80% word overlap, with the same
    numbers and the same negation. `exact` = only the normalised-equal case."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    if wa == wb:
        return True
    if exact:
        return False
    if set(_NUMBER.findall(a)) != set(_NUMBER.findall(b)):
        return False
    sa, sb = set(wa), set(wb)
    if bool(sa & _NEGATIONS) != bool(sb & _NEGATIONS):
        return False
    return len(sa & sb) / len(sa | sb) >= SIMILARITY


@dataclass
class Entry:
    id: str
    kind: str
    text: str
    created: str
    due: str | None = None
    done: bool = False

    @property
    def due_at(self) -> datetime | None:
        return datetime.fromisoformat(self.due) if self.due else None


class MemoryStore:
    def __init__(self, path: Path, clock: Clock) -> None:
        self.path = path
        self.clock = clock

    def _load(self) -> list[Entry]:
        return [Entry(**e) for e in read_json(self.path, {"entries": []}).get("entries", [])]

    def _save(self, entries: list[Entry]) -> None:
        write_json_atomic(self.path, {"entries": [asdict(e) for e in entries]})

    def add(self, kind: str, text: str, due: datetime | None = None) -> Entry:
        return self.save(kind, text, due)[0]

    def find_duplicate(self, kind: str, text: str, *, exact: bool = False) -> Entry | None:
        return next((e for e in self.list(kind=kind) if near_duplicate(e.text, text, exact=exact)),
                    None)  # fmt: skip

    def save(self, kind: str, text: str, due: datetime | None = None) -> tuple[Entry, bool]:
        """Add an entry, or update a near-duplicate open one. Returns (entry, merged)."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        text = text.strip()
        if not text:
            raise ValueError("nothing to save")
        check_safe_to_store(text)
        entries = self._load()
        for e in entries:
            if e.kind == kind and not e.done and near_duplicate(e.text, text):
                e.text = text[:500]
                if due:
                    e.due = due.isoformat(timespec="minutes")
                self._save(entries)
                return e, True
        entry = Entry(
            id=uuid.uuid4().hex[:6], kind=kind, text=text[:500],
            created=self.clock.now().isoformat(timespec="seconds"),
            due=due.isoformat(timespec="minutes") if due else None,
        )  # fmt: skip
        self._save([*entries, entry])
        return entry, False

    def plan_dedupe(self) -> list[tuple[Entry, list[Entry]]]:
        """Groups of duplicates among open entries: (the one kept, the ones merged into it)."""
        groups: list[tuple[Entry, list[Entry]]] = []
        for e in sorted(self.list(), key=lambda x: x.created):
            for keep, dups in groups:
                if keep.kind == e.kind and near_duplicate(keep.text, e.text):
                    dups.append(e)
                    break
            else:
                groups.append((e, []))
        return [(keep, dups) for keep, dups in groups if dups]

    def dedupe(self) -> int:
        """Merge duplicates: oldest id, newest wording, newest due. Returns entries removed."""
        plan = self.plan_dedupe()
        if not plan:
            return 0
        entries = self._load()
        by_id = {e.id: e for e in entries}
        removed: set[str] = set()
        for keep, dups in plan:
            newest = max([keep, *dups], key=lambda x: x.created)
            target = by_id[keep.id]
            target.text = newest.text
            newest_first = sorted([keep, *dups], key=lambda x: x.created, reverse=True)
            target.due = next((d.due for d in newest_first if d.due), target.due)
            removed.update(d.id for d in dups)
        self._save([e for e in entries if e.id not in removed])
        return len(removed)

    def list(self, kind: str | None = None, include_done: bool = False) -> list[Entry]:
        return [e for e in self._load()
                if (kind is None or e.kind == kind) and (include_done or not e.done)]  # fmt: skip

    def complete(self, entry_id: str) -> bool:
        entries = self._load()
        for e in entries:
            if e.id == entry_id and e.kind == "task" and not e.done:
                e.done = True
                self._save(entries)
                return True
        return False

    def delete(self, entry_id: str) -> bool:
        entries = self._load()
        kept = [e for e in entries if e.id != entry_id]
        if len(kept) == len(entries):
            return False
        self._save(kept)
        return True

    def clear(self) -> int:
        n = len(self._load())
        self._save([])
        return n

    def search(self, query: str, kind: str | None = "note") -> list[Entry]:
        words = {w for w in _WORD.findall(query.lower()) if w not in _STOP}
        scored = []
        for e in self.list(kind=kind):
            score = len(words & set(_WORD.findall(e.text.lower())))
            if score:
                scored.append((score, e))
        return [e for _, e in sorted(scored, key=lambda x: -x[0])]
