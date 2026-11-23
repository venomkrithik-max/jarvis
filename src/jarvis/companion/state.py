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


# ---- the look: a glowing sphere with a soft halo -------------------------------------------
# Our own design, drawn with plain gradients. Everything is a fraction of the orb's half-width,
# so the Default and Small sizes are the same picture at two scales.

SIZES = {"default": 120, "small": 72}  # points (the panel is square)
EASE_SECONDS = 0.28  # time constant for blending between states

# Per state: (core radius, core glow, halo radius, halo alpha, voice-driven ripple weight).
_TARGETS = {
    IDLE: (0.34, 0.45, 0.58, 0.16, 0.0),
    LISTENING: (0.36, 0.85, 0.66, 0.30, 1.0),
    THINKING: (0.35, 0.72, 0.62, 0.26, 0.0),
    SPEAKING: (0.36, 0.90, 0.64, 0.30, 1.0),
    ERROR: (0.34, 0.95, 0.62, 0.40, 0.0),
}


@dataclass
class Look:
    rgb: tuple[float, float, float]
    core: float  # sphere radius / half-width
    glow: float  # 0..1: how bright the sphere's lit side is
    halo: float  # halo radius / half-width
    halo_alpha: float
    ripples: list[Ring]  # radius / half-width, alpha


class Animator:
    """Eases colour and shape between states, frame by frame (exponential smoothing)."""

    def __init__(self, ease: float = EASE_SECONDS) -> None:
        self.ease = ease
        self.rgb = COLOURS[IDLE]
        self.params = list(_TARGETS[IDLE])
        self.last: float | None = None

    def frame(self, state: str, level: float, t: float) -> Look:
        dt = 0.0 if self.last is None else max(0.0, min(0.2, t - self.last))
        self.last = t
        k = 1.0 - math.exp(-dt / self.ease) if dt else 0.0
        core, glow, halo, halo_a, voice = _TARGETS[state]
        breath = math.sin(t * 1.3)  # slow idle breathing
        if state == IDLE:
            halo_a += 0.04 * breath
        elif state == THINKING:  # a gentle, slightly faster pulse
            pulse = math.sin(t * 2.6)
            glow += 0.15 * pulse
            halo += 0.04 * pulse
            halo_a += 0.10 * pulse
        elif state in (LISTENING, SPEAKING):  # loudness swells the sphere and the halo
            core += 0.08 * level
            halo += 0.28 * level
            halo_a += 0.32 * level
        target = (core, glow, halo, halo_a, voice)
        self.params = [p + (q - p) * k for p, q in zip(self.params, target, strict=True)]
        goal = COLOURS[state]
        self.rgb = tuple(c + (g - c) * k for c, g in zip(self.rgb, goal, strict=True))
        core, glow, halo, halo_a, voice = self.params
        ripples = []
        if voice > 0.02:
            reach = min(0.12 + 0.5 * level, 0.96 - core)  # louder: further, inside the panel
            for i in range(3):
                phase = (t * (0.7 + 0.8 * level) + i / 3) % 1.0
                alpha = (1 - phase) * (0.08 + 0.5 * level) * voice
                ripples.append(Ring(core + phase * reach, alpha))
        return Look(self.rgb, core, max(0.0, min(1.0, glow)), halo,
                    max(0.0, min(1.0, halo_a)), ripples)  # fmt: skip
