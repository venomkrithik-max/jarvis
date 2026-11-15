"""Personal memory store (data/memory.json): notes and tasks, local only."""

import json
from datetime import datetime

import pytest

from jarvis.clock import IST
from jarvis.memory import MemoryStore, SensitiveDataError
from jarvis.tools.reminders import ReminderStore


@pytest.fixture
def mem(tmp_path, clock):
    return MemoryStore(tmp_path / "memory.json", clock)


def test_add_list_delete_clear(mem, tmp_path):
    note = mem.add("note", "lab exam is in room 204")
    task = mem.add("task", "finish DBMS record", due=datetime(2026, 11, 16, 9, tzinfo=IST))
    assert [e.text for e in mem.list()] == ["lab exam is in room 204", "finish DBMS record"]
    assert [e.id for e in mem.list(kind="task")] == [task.id]
    data = json.loads((tmp_path / "memory.json").read_text())
    assert {e["kind"] for e in data["entries"]} == {"note", "task"}
    assert mem.delete(note.id) and not mem.delete(note.id)
    assert mem.clear() == 1 and mem.list() == []


def test_complete_task_hides_it_unless_asked(mem):
    t = mem.add("task", "pay hostel fee")
    assert mem.complete(t.id) and not mem.complete(t.id)
    assert mem.list(kind="task") == [] and mem.list(kind="task", include_done=True)[0].done


def test_notes_cannot_be_completed(mem):
    n = mem.add("note", "x")
    assert not mem.complete(n.id)


def test_search_is_local_keyword_match(mem):
    mem.add("note", "lab exam is in room 204")
    mem.add("note", "hostel wifi resets at midnight")
    assert [e.text for e in mem.search("where is the lab exam")] == ["lab exam is in room 204"]


def test_sensitive_text_is_refused_and_nothing_written(mem, tmp_path):
    with pytest.raises(SensitiveDataError, match="USN"):
        mem.add("note", "my USN is 1VV21AI001")
    assert not (tmp_path / "memory.json").exists()


def test_empty_and_bad_kind_rejected(mem):
    with pytest.raises(ValueError):
        mem.add("note", "   ")
    with pytest.raises(ValueError):
        mem.add("password", "x")


def test_reminders_also_refuse_sensitive_text(tmp_path, clock):
    store = ReminderStore(tmp_path / "r.json", clock)
    with pytest.raises(SensitiveDataError, match="card"):
        store.add("pay with 4111 1111 1111 1111", "2026-11-20")
    assert store.list() == []
