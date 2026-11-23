"""`jarvis watch`: show a macOS notification when a reminder is due.

- A foreground loop: it sleeps until the next reminder is due (never more than 60 s, so
  clock changes and sleep/wake are picked up), then notifies. Ctrl-C stops it.
- Each reminder is notified once. The time is saved in reminders.json, so a restarted watcher
  doesn't repeat it. One that came due while nothing was watching (Mac asleep, watcher off)
  is shown on the next tick with the time it was due. **Several** missed ones come back as one
  catch-up notification ("3 missed reminders: ..."), not a burst; the terminal lists each. A
  repeating reminder missed several times counts once and moves on to its next time.
- A failed notification isn't marked, so it's tried again on the next tick.
- Notifications go through /usr/bin/osascript with the title and text passed as arguments to
  a fixed script, never spliced into it, so reminder text can't change what runs.
- Only one watcher runs at a time (a lock file next to the data).
- Local only: nothing is sent anywhere and no LLM is called.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path

from jarvis.clock import Clock
from jarvis.tools.reminders import Reminder, ReminderStore

TITLE = "Jarvis reminder"
CATCH_UP_TITLE = "Jarvis: {n} missed reminders"
CATCH_UP_SHOWN = 3  # reminders named in the catch-up notification; the rest are "+N more"
LATE_AFTER = timedelta(minutes=2)
OSASCRIPT = "/usr/bin/osascript"
_SCRIPT = [
    "on run argv",
    'display notification (item 2 of argv) with title (item 1 of argv) sound name "default"',
    "end run",
]

Notifier = Callable[[str, str], None]


class NotifyError(RuntimeError):
    pass


class AlreadyRunningError(RuntimeError):
    pass


def macos_notify(title: str, body: str, *, run: Callable = subprocess.run) -> None:
    argv = [OSASCRIPT]
    for line in _SCRIPT:
        argv += ["-e", line]
    argv += [title, body]
    try:
        r = run(argv, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise NotifyError(f"couldn't run osascript ({type(exc).__name__})") from None
    if r.returncode != 0:
        raise NotifyError((r.stderr or "").strip() or f"osascript exit {r.returncode}")


def print_notify(title: str, body: str) -> None:
    """Fallback off macOS: the terminal line is the notification."""


def default_notifier() -> Notifier:
    # Looked up at call time so tests can replace macos_notify.
    if sys.platform == "darwin":
        return lambda title, body: macos_notify(title, body)
    return print_notify


@contextlib.contextmanager
def single_instance(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AlreadyRunningError(f"another `jarvis watch` is running ({lock_path})") from None
        yield
    finally:
        os.close(fd)  # closing releases the lock


class Watcher:
    def __init__(
        self,
        reminders: ReminderStore,
        clock: Clock,
        notify: Notifier,
        *,
        print_fn: Callable[[str], None] = print,
        max_sleep: float = 60.0,
    ) -> None:
        self.reminders = reminders
        self.clock = clock
        self.notify = notify
        self.print_fn = print_fn
        self.max_sleep = max_sleep

    def _body(self, r: Reminder) -> str:
        late = self.clock.now() - r.due_at > LATE_AFTER
        return f"{r.text} (was due {r.due_at:%d %b %H:%M})" if late else r.text

    def _late(self, r: Reminder) -> bool:
        return self.clock.now() - r.due_at > LATE_AFTER

    def _mark(self, r: Reminder, missed: bool = False) -> None:
        updated = self.reminders.mark_notified(r.id)
        nxt = (f"; {updated.repeat_label}, next {updated.due_at:%a %d %b %H:%M}"
               if updated and updated.repeat else "")  # fmt: skip
        what = f"missed (was due {r.due_at:%d %b %H:%M})" if missed else "reminder"
        self.print_fn(f"[{self.clock.now():%H:%M}] {what}: {r.text}  (id {r.id}{nxt})")

    def catch_up_body(self, late: list[Reminder]) -> str:
        named = [f"{r.text} ({r.due_at:%d %b %H:%M})" for r in late[:CATCH_UP_SHOWN]]
        more = len(late) - CATCH_UP_SHOWN
        return "; ".join(named) + (f"; +{more} more (see the terminal)" if more > 0 else "")

    def tick(self) -> list[Reminder]:
        pending = self.reminders.pending_notifications()
        late = sorted((r for r in pending if self._late(r)), key=lambda r: r.due_at)
        shown = []
        if len(late) >= 2:  # one catch-up instead of a burst after sleep
            try:
                self.notify(CATCH_UP_TITLE.format(n=len(late)), self.catch_up_body(late))
            except NotifyError as exc:
                self.print_fn(f"Couldn't show the catch-up notification: {exc}. Will retry.")
            else:
                for r in late:
                    self._mark(r, missed=True)
                shown += late
        for r in pending:
            if len(late) >= 2 and r in late:
                continue
            try:
                self.notify(TITLE, self._body(r))
            except NotifyError as exc:
                self.print_fn(f"Couldn't show the notification for {r.id}: {exc}. Will retry.")
                continue
            self._mark(r)
            shown.append(r)
        return shown

    def next_wait(self) -> float:
        nxt = self.reminders.next_unnotified()
        if nxt is None:
            return self.max_sleep
        seconds = (nxt.due_at - self.clock.now()).total_seconds()
        return min(self.max_sleep, max(1.0, seconds))

    def run(self, *, sleep: Callable[[float], None] = time.sleep,
            max_ticks: int | None = None) -> None:  # fmt: skip
        ticks = 0
        while True:
            self.tick()
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                return
            sleep(self.next_wait())
