"""Turns modifier-key changes into companion gestures. Pure logic: no PyObjC, fully tested.

Fed by the listen-only key tap with: the modifier state (ctrl, alt, cmd, shift), "some other
key went down" (never which one), and a clock tick. Emits:

- TALK_START: Ctrl+Alt held, nothing else, for HOLD_DELAY (so a quick Ctrl+Alt+key shortcut
  never starts listening).
- TALK_END: either key released after TALK_START.
- TALK_CANCEL: another key or modifier joined in after TALK_START.
- TYPE_BOX: Option+Command pressed and released within TAP_MAX with no other key.
- ESCAPE: Esc pressed (the tap reports it separately; it stops speech).
- SCREEN: Control+Option+Command pressed and released within TAP_MAX with no other key
  (screen explain; does nothing unless JARVIS_SCREEN_EXPLAIN=1, and then it asks first).
"""

from __future__ import annotations

from dataclasses import dataclass

TALK_START, TALK_END, TALK_CANCEL, TYPE_BOX, ESCAPE, SCREEN = (
    "talk_start", "talk_end", "talk_cancel", "type_box", "escape", "screen",
)  # fmt: skip
HOLD_DELAY = 0.25  # seconds Ctrl+Alt must be held alone before listening starts
TAP_MAX = 0.45  # Option+Command must be released within this to count as a tap


@dataclass(frozen=True)
class Mods:
    ctrl: bool = False
    alt: bool = False
    cmd: bool = False
    shift: bool = False

    @property
    def talk_chord(self) -> bool:
        return self.ctrl and self.alt and not self.cmd and not self.shift

    @property
    def type_chord(self) -> bool:
        return self.alt and self.cmd and not self.ctrl and not self.shift

    @property
    def screen_chord(self) -> bool:
        return self.ctrl and self.alt and self.cmd and not self.shift

    @property
    def none(self) -> bool:
        return not (self.ctrl or self.alt or self.cmd or self.shift)


class GestureDetector:
    def __init__(self, hold_delay: float = HOLD_DELAY, tap_max: float = TAP_MAX) -> None:
        self.hold_delay, self.tap_max = hold_delay, tap_max
        self.mods = Mods()
        self.talking = False
        self._chord_since: float | None = None  # talk chord down, waiting for HOLD_DELAY
        self._chord_spoiled = False  # another key joined: no talk until both are released
        self._type_since: float | None = None
        self._type_spoiled = False
        self._screen_since: float | None = None
        self._screen_spoiled = False

    def flags(self, mods: Mods, t: float) -> list[str]:
        out: list[str] = []
        prev, self.mods = self.mods, mods
        # ---- talk: hold Ctrl+Alt ---------------------------------------------------------
        if self.talking and not mods.talk_chord:
            self.talking = False
            released = not (mods.ctrl and mods.alt)
            out.append(TALK_END if released and not (mods.cmd or mods.shift) else TALK_CANCEL)
        if mods.talk_chord and not prev.talk_chord and not self._chord_spoiled:
            self._chord_since = t
        if not mods.talk_chord:
            self._chord_since = None
        if not (mods.ctrl or mods.alt):
            self._chord_spoiled = False
        # ---- screen explain: tap Control+Option+Command --------------------------------------
        if mods.screen_chord and not prev.screen_chord:
            self._screen_since, self._screen_spoiled = t, False
            self._type_since = None  # not a typed-box tap
        elif self._screen_since is not None and mods.none:
            if not self._screen_spoiled and t - self._screen_since <= self.tap_max:
                out.append(SCREEN)
            self._screen_since = None
        elif self._screen_since is not None and mods.shift:
            self._screen_spoiled = True
        # ---- typed box: tap Option+Command -------------------------------------------------
        if (mods.type_chord and not prev.type_chord and not (prev.ctrl or prev.shift)
                and self._screen_since is None):  # fmt: skip
            self._type_since, self._type_spoiled = t, False
        elif self._type_since is not None and not mods.type_chord:
            if mods.none and not self._type_spoiled and t - self._type_since <= self.tap_max:
                out.append(TYPE_BOX)
            if mods.none or mods.ctrl or mods.shift:
                self._type_since = None
        return out

    def key(self, t: float, escape: bool = False) -> list[str]:
        """Some non-modifier key went down (we never learn which, except Esc)."""
        out: list[str] = []
        if self.talking:
            self.talking = False
            out.append(TALK_CANCEL)
        if self.mods.ctrl or self.mods.alt:
            self._chord_spoiled = True
            self._chord_since = None
        if self._type_since is not None:
            self._type_spoiled = True
        if self._screen_since is not None:
            self._screen_spoiled = True
        if escape:
            out.append(ESCAPE)
        return out

    def tick(self, t: float) -> list[str]:
        if (self._chord_since is not None and not self.talking and not self._chord_spoiled
                and t - self._chord_since >= self.hold_delay):  # fmt: skip
            self.talking = True
            self._chord_since = None
            return [TALK_START]
        return []
