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


# ---- step 6: merging duplicate notes ---------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("lab exam is in room 204", "The lab exam is in room 204.", True),
        ("Buy milk", "buy milk!", True),
        ("meeting with Asha moved to Friday", "meeting with Asha is moved to Friday", True),
        ("lab exam is in room 204", "lab exam is in room 206", False),  # different number
        ("lab exam is in room 204", "lab exam is not in room 204", False),  # negation
        ("buy milk", "buy oat milk", False),
        ("hostel wifi resets at midnight", "hostel wifi resets at midnight on weekends", False),
    ],
)
def test_near_duplicate(a, b, same):
    from jarvis.memory import near_duplicate

    assert near_duplicate(a, b) is same
    assert near_duplicate(b, a) is same


def test_saving_a_duplicate_updates_the_existing_note(mem, clock):
    first = mem.add("note", "meeting with Asha moved to Friday")
    clock.advance(minutes=5)
    entry, merged = mem.save("note", "Meeting with Asha is moved to Friday")
    assert merged and entry.id == first.id
    assert [e.text for e in mem.list()] == ["Meeting with Asha is moved to Friday"]


def test_notes_and_tasks_do_not_merge_with_each_other(mem):
    mem.add("note", "renew bus pass")
    _, merged = mem.save("task", "renew bus pass")
    assert not merged and len(mem.list()) == 2


def test_a_duplicate_task_keeps_one_entry_and_takes_the_new_due(mem):
    t = mem.add("task", "renew bus pass")
    entry, merged = mem.save("task", "Renew bus pass", due=datetime(2026, 11, 20, 9, tzinfo=IST))
    assert merged and entry.id == t.id and entry.due.startswith("2026-11-20")
    assert len(mem.list(kind="task")) == 1


def test_completed_tasks_are_not_merge_targets(mem):
    t = mem.add("task", "pay hostel fee")
    mem.complete(t.id)
    _, merged = mem.save("task", "pay hostel fee")
    assert not merged and len(mem.list(kind="task")) == 1


def test_find_exact_duplicate(mem):
    n = mem.add("note", "lab exam is in room 204")
    assert mem.find_duplicate("note", "The lab exam is in room 204.", exact=True).id == n.id
    assert mem.find_duplicate("note", "lab exam is in room 204 at 10am", exact=True) is None


def test_dedupe_merges_existing_duplicates_keeping_the_oldest_id(mem, tmp_path, clock):
    import json as _json

    path = tmp_path / "memory.json"
    a = mem.add("note", "lab exam is in room 204")
    mem.add("note", "something else entirely")
    # Duplicates written before merging existed (straight into the file):
    data = _json.loads(path.read_text())
    dup = {"id": "dup001", "text": "The lab exam is in room 204.",
           "created": "2026-11-15T11:00:00+05:30"}  # fmt: skip
    data["entries"].append({**data["entries"][0], **dup})
    path.write_text(_json.dumps(data))
    plan = mem.plan_dedupe()
    assert [(keep.id, [d.id for d in dups]) for keep, dups in plan] == [(a.id, ["dup001"])]
    assert mem.dedupe() == 1
    assert [e.id for e in mem.list()] == [a.id, mem.list()[1].id] and len(mem.list()) == 2
    assert mem.list()[0].text == "The lab exam is in room 204."  # newest wording kept
