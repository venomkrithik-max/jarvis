"""Personal memory: notes and tasks in data/memory.json (gitignored, local only).

Writes are refused when the text contains sensitive data (see sensitive.py). Entries are never
sent to an LLM by this module; personal mode renders them locally.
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

__all__ = ["KINDS", "Entry", "MemoryStore", "SensitiveDataError"]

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
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        text = text.strip()
        if not text:
            raise ValueError("nothing to save")
        check_safe_to_store(text)
        entry = Entry(
            id=uuid.uuid4().hex[:6], kind=kind, text=text[:500],
            created=self.clock.now().isoformat(timespec="seconds"),
            due=due.isoformat(timespec="minutes") if due else None,
        )  # fmt: skip
        self._save([*self._load(), entry])
        return entry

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
