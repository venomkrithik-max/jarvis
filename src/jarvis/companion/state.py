"""The orb's state and how it looks. Pure logic: the PyObjC view only paints what this says.

States: idle (dim), listening (your voice drives the ripple), thinking (a slow pulse),
speaking (Jarvis's voice drives the ripple), error (a short red flash, then idle).
Levels come from audio RMS and are smoothed (fast attack, slow release) so the ripple follows
speech without flicker. Colours and geometry are our own simple design (no borrowed art).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

IDLE, LISTENING, THINKING, SPEAKING, ERROR = "idle", "listening", "thinking", "speaking", "error"
STATES = (IDLE, LISTENING, THINKING, SPEAKING, ERROR)
ERROR_SECONDS = 1.5

# (r, g, b) per state, 0-1. Our own palette.
COLOURS = {
    IDLE: (0.55, 0.62, 0.75),
    LISTENING: (0.25, 0.80, 1.00),
    THINKING: (1.00, 0.72, 0.25),
    SPEAKING: (0.35, 0.95, 0.65),
    ERROR: (1.00, 0.35, 0.35),
}


def level_from_rms(rms: float) -> float:
    """Map audio RMS (float samples, -1..1) to 0..1 on a log scale: quiet speech still shows."""
    if rms <= 1e-5:
        return 0.0
    db = 20 * math.log10(rms)  # about -60 dB (silence) to 0 dB (full scale)
    return max(0.0, min(1.0, (db + 55) / 45))


@dataclass
class Ring:
    radius: float
    alpha: float


class OrbModel:
    """Shared between the audio/worker threads (writers) and the UI timer (reader)."""

    def __init__(self, attack: float = 0.6, release: float = 0.12) -> None:
        self._lock = threading.Lock()
        self.state = IDLE
        self.level = 0.0
        self._target = 0.0
        self.attack, self.release = attack, release
        self._error_until = 0.0

    def set_state(self, state: str, now: float = 0.0) -> None:
        if state not in STATES:
            raise ValueError(f"unknown orb state {state!r}")
        with self._lock:
            self.state = state
            if state == ERROR:
                self._error_until = now + ERROR_SECONDS
            if state in (IDLE, THINKING, ERROR):
                self._target = 0.0

    def feed(self, rms: float) -> None:
        with self._lock:
            self._target = level_from_rms(rms)

    def step(self, now: float) -> tuple[str, float]:
        """Advance one frame; returns (state, smoothed level)."""
        with self._lock:
            if self.state == ERROR and now >= self._error_until:
                self.state = IDLE
            k = self.attack if self._target > self.level else self.release
            self.level += (self._target - self.level) * k
            return self.state, self.level


def rings(state: str, level: float, t: float, base: float) -> list[Ring]:
    """Ripple rings around a core of radius `base` (points) at time t (seconds)."""
    if state in (LISTENING, SPEAKING):
        out = []
        for i in range(3):
            phase = (t * 1.2 + i / 3) % 1.0
            out.append(
                Ring(base * (1 + phase * (0.25 + 0.9 * level)), (1 - phase) * (0.15 + 0.6 * level))
            )
        return out
    if state == THINKING:
        pulse = 0.5 + 0.5 * math.sin(t * 3.0)
        return [Ring(base * (1.08 + 0.12 * pulse), 0.25 + 0.25 * pulse)]
    if state == ERROR:
        return [Ring(base * 1.15, 0.6)]
    return []


def core_scale(state: str, level: float) -> float:
    return 1.0 + (0.18 * level if state in (LISTENING, SPEAKING) else 0.0)
