"""`jarvis watch`: a macOS notification when a reminder is due, once per reminder."""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from jarvis.tools.reminders import ReminderStore
from jarvis.watch import AlreadyRunningError, NotifyError, Watcher, macos_notify, single_instance


class Notes:
    def __init__(self, fail=False):
        self.sent: list[tuple[str, str]] = []
        self.fail = fail

    def __call__(self, title, body):
        if self.fail:
            raise NotifyError("osascript failed")
        self.sent.append((title, body))


@pytest.fixture
def store(tmp_path, clock):
    return ReminderStore(tmp_path / "reminders.json", clock)


def make(store, clock, notify=None, out=None):
    out = out if out is not None else []
    return Watcher(store, clock, notify or Notes(), print_fn=out.append), out


def test_due_reminder_is_notified_once_and_remembered(store, clock, tmp_path):
    r = store.add("call home", "2026-11-15T10:30")
    w, out = make(store, clock, notes := Notes())
    assert w.tick() == []  # not due yet
    clock.advance(minutes=30)
    assert [x.id for x in w.tick()] == [r.id]
    assert notes.sent == [("Jarvis reminder", "call home")]
    assert w.tick() == [] and len(notes.sent) == 1
    again, _ = make(ReminderStore(tmp_path / "reminders.json", clock), clock, notes)
    assert again.tick() == []  # a restarted watcher doesn't repeat it
    assert any("call home" in line for line in out)


def test_late_reminder_says_when_it_was_due(store, clock):
    store.add("pay exam fee", "2026-11-15T11:00")
    clock.advance(hours=3)  # e.g. the Mac was asleep
    w, _ = make(store, clock, notes := Notes())
    w.tick()
    assert notes.sent == [("Jarvis reminder", "pay exam fee (was due 15 Nov 11:00)")]


def test_done_reminders_are_never_notified(store, clock):
    r = store.add("old", "2026-11-15T10:05")
    store.mark_done(r.id)
    clock.advance(hours=1)
    w, _ = make(store, clock, notes := Notes())
    assert w.tick() == [] and notes.sent == []


def test_failed_notification_is_retried_and_not_marked(store, clock):
    store.add("call home", "2026-11-15T10:05")
    clock.advance(minutes=10)
    w, out = make(store, clock, Notes(fail=True))
    assert w.tick() == []
    assert any("couldn't show" in line.lower() for line in out)
    w.notify = notes = Notes()
    assert len(w.tick()) == 1 and notes.sent


def test_next_wait_sleeps_until_the_next_reminder_capped(store, clock):
    w, _ = make(store, clock)
    assert w.next_wait() == 60.0  # nothing pending
    store.add("soon", "2026-11-15T10:00:20")
    assert w.next_wait() == pytest.approx(20.0)
    clock.advance(seconds=19.5)
    assert w.next_wait() == 1.0  # never busy-loops
    store2_far = store.add("later", "2026-11-15T18:00")
    assert store2_far and w.next_wait() == 1.0


def test_run_ticks_and_sleeps(store, clock):
    store.add("call home", "2026-11-15T10:00:30")
    naps: list[float] = []

    def sleep(seconds):
        naps.append(seconds)
        clock.advance(seconds=seconds)

    w, _ = make(store, clock, notes := Notes())
    w.run(sleep=sleep, max_ticks=3)
    assert naps[0] == pytest.approx(30.0) and len(notes.sent) == 1


def test_macos_notify_passes_text_as_arguments_not_script():
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    body = 'quote " backslash \\ and "end tell" -e do shell script "rm -rf ~"'
    macos_notify("Jarvis reminder", body, run=run)
    [argv] = calls
    assert argv[0] == "/usr/bin/osascript"
    scripts = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert all(body not in s and "rm -rf" not in s for s in scripts)
    assert argv[-2:] == ["Jarvis reminder", body]


def test_macos_notify_failure_is_a_notify_error():
    def run(argv, **kw):
        return SimpleNamespace(returncode=1, stdout="", stderr="execution error")

    with pytest.raises(NotifyError, match="execution error"):
        macos_notify("t", "b", run=run)


def test_only_one_watcher_at_a_time(tmp_path):
    lock = tmp_path / "watch.lock"
    with single_instance(lock), pytest.raises(AlreadyRunningError), single_instance(lock):
        pass
    with single_instance(lock):  # released after the first one ends
        pass


def test_stored_reminders_without_the_new_field_still_load(tmp_path, clock):
    import json

    path = tmp_path / "reminders.json"
    path.write_text(json.dumps({"reminders": [{
        "id": "abc", "text": "legacy", "due": "2026-11-15T09:00:00+05:30",
        "created": "2026-11-14T09:00:00+05:30", "done": False, "source": ""}]}))  # fmt: skip
    w, _ = make(ReminderStore(path, clock), clock, notes := Notes())
    w.tick()
    assert notes.sent == [("Jarvis reminder", "legacy (was due 15 Nov 09:00)")]


def test_cli_watch_once(tmp_path, monkeypatch, capsys):
    from jarvis import cli
    from jarvis.clock import SystemClock

    data = tmp_path / "data"
    monkeypatch.setenv("JARVIS_DATA_DIR", str(data))
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    store = ReminderStore(data / "reminders.json", SystemClock())
    r = store.add("stretch", (SystemClock().now() + timedelta(seconds=2)).isoformat())
    items = store._load()
    items[0].due = (SystemClock().now() - timedelta(minutes=1)).isoformat()
    store._save(items)
    sent = []
    monkeypatch.setattr("jarvis.watch.macos_notify", lambda t, b: sent.append((t, b)))
    assert cli.main(["watch", "--once"]) == 0
    assert sent == [("Jarvis reminder", "stretch")]
    assert "stretch" in capsys.readouterr().out
    assert ReminderStore(data / "reminders.json", SystemClock()).list()[0].notified
    assert r.id


# ---- step 4: repeating reminders and snooze -------------------------------------------------


def test_repeating_reminder_fires_then_moves_to_the_next_occurrence(store, clock):
    r = store.add("stretch", "2026-11-15T10:30", repeat="daily")
    w, out = make(store, clock, notes := Notes())
    clock.advance(minutes=30)
    w.tick()
    [again] = store.list()
    assert notes.sent == [("Jarvis reminder", "stretch")]
    assert again.id == r.id and again.due_at.isoformat() == "2026-11-16T10:30:00+05:30"
    assert any("next" in line and "Mon 16 Nov 10:30" in line for line in out)
    assert w.tick() == []
    clock.advance(days=1)
    assert len(w.tick()) == 1 and len(notes.sent) == 2


def test_missed_occurrences_give_one_notification_not_a_pile(store, clock):
    store.add("stretch", "2026-11-15T10:30", repeat="daily")
    clock.advance(days=3, hours=4)  # Wed 14:00; three occurrences missed
    w, _ = make(store, clock, notes := Notes())
    w.tick()
    assert len(notes.sent) == 1 and "was due" in notes.sent[0][1]
    assert store.list()[0].due_at.isoformat() == "2026-11-19T10:30:00+05:30"


def test_snoozed_reminder_comes_back_at_the_snooze_time(store, clock):
    r = store.add("call home", "2026-11-15T10:05")
    w, _ = make(store, clock, notes := Notes())
    clock.advance(minutes=5)
    w.tick()
    snoozed = store.snooze(r.id, clock.now().replace(minute=20))
    assert snoozed.due_at.strftime("%H:%M") == "10:20"
    assert w.tick() == []
    clock.advance(minutes=15)
    assert len(w.tick()) == 1 and len(notes.sent) == 2


def test_snoozing_a_repeating_reminder_moves_only_this_time(store, clock):
    r = store.add("stretch", "2026-11-15T10:30", repeat="daily")
    w, notes = make(store, clock, Notes())[0], None
    clock.advance(minutes=30)
    w.tick()  # fired; series moved to tomorrow 10:30
    store.snooze(r.id, clock.now().replace(hour=11, minute=0))
    clock.advance(minutes=30)
    assert len(w.tick()) == 1
    assert store.list()[0].due_at.isoformat() == "2026-11-16T10:30:00+05:30"  # series intact
    assert notes is None


# ---- catch-up after sleep ----------------------------------------------------------------------


def test_several_missed_reminders_come_back_as_one_catch_up(store, clock):
    for i, t in enumerate(["11:00", "11:30", "12:00", "12:30", "13:00"]):
        store.add(f"task {i}", f"2026-11-15T{t}")
    clock.advance(hours=4)  # Mac asleep 10:00-14:00
    w, out = make(store, clock, notes := Notes())
    assert len(w.tick()) == 5
    [(title, body)] = notes.sent
    assert title == "Jarvis: 5 missed reminders"
    assert body.startswith("task 0 (15 Nov 11:00); task 1") and "+2 more" in body
    assert sum("missed (was due" in line for line in out) == 5  # the terminal lists each
    assert w.tick() == [] and len(notes.sent) == 1  # all marked: no repeat


def test_catch_up_and_an_on_time_reminder_are_separate(store, clock):
    store.add("late a", "2026-11-15T10:10")
    store.add("late b", "2026-11-15T10:20")
    store.add("now", "2026-11-15T11:00")
    clock.advance(minutes=61)  # 11:01: "now" is on time, the others are late
    w, _ = make(store, clock, notes := Notes())
    w.tick()
    assert notes.sent[0][0] == "Jarvis: 2 missed reminders"
    assert notes.sent[1] == ("Jarvis reminder", "now")


def test_a_failed_catch_up_marks_nothing_and_retries(store, clock):
    store.add("a", "2026-11-15T10:10")
    store.add("b", "2026-11-15T10:20")
    clock.advance(hours=2)
    w, out = make(store, clock, Notes(fail=True))
    assert w.tick() == [] and any("catch-up" in line for line in out)
    w2, _ = make(store, clock, notes := Notes())
    assert len(w2.tick()) == 2 and notes.sent[0][0] == "Jarvis: 2 missed reminders"


def test_a_repeating_reminder_missed_many_times_counts_once(store, clock):
    store.add("drink water", "2026-11-15T10:30", repeat="every 1 hours")
    store.add("stretch", "2026-11-15T11:00")
    clock.advance(hours=6)  # missed 6 occurrences of the repeat
    w, _ = make(store, clock, notes := Notes())
    w.tick()
    assert notes.sent[0][0] == "Jarvis: 2 missed reminders"
    water = next(r for r in store.list() if r.text == "drink water")
    assert water.due_at > clock.now()  # moved on to its next time, not replayed 6 times
