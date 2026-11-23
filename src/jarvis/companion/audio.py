"""Microphone in and speech out, with live levels for the orb.

- StreamRecorder: starts/stops the default microphone on demand (push-to-talk), keeps the
  samples **in memory** only, and reports each block's RMS for the ripple.
- WavSpeaker: macOS `say` renders the reply to a WAV in a private temp folder (0700), which is
  read into memory and **deleted at once** (it holds only Jarvis's spoken reply, which is on
  screen anyway); then it plays through sounddevice, reporting levels, and stops at once when
  asked (Esc, or you start talking). Text goes to `say` on stdin, never as arguments.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from jarvis.voice import MIC_HINT, SAMPLE_RATE, VoiceSetupError

MAX_SECONDS = 60
BLOCK = 1024


def _sd():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise VoiceSetupError("Voice packages missing: pip install -e '.[voice]'") from exc
    return sd


class StreamRecorder:
    def __init__(self, max_seconds: int = MAX_SECONDS) -> None:
        self.max_samples = max_seconds * SAMPLE_RATE
        self._chunks: list[np.ndarray] = []
        self._stream = None
        self._lock = threading.Lock()

    def start(self, on_level: Callable[[float], None]) -> None:
        sd = _sd()
        self._chunks = []

        def callback(indata, frames, time_info, status) -> None:
            block = indata[:, 0]
            on_level(float(np.sqrt(np.mean(block**2))) if len(block) else 0.0)
            with self._lock:
                if sum(len(c) for c in self._chunks) < self.max_samples:
                    self._chunks.append(block.copy())

        try:
            self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                          blocksize=BLOCK // 2, callback=callback)  # fmt: skip
            self._stream.start()
        except sd.PortAudioError as exc:
            self._stream = None
            raise VoiceSetupError(f"Couldn't open the microphone ({exc}). {MIC_HINT}") from exc

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)[: self.max_samples]


def render_speech(text: str, run: Callable = subprocess.run,
                  voice: str | None = None) -> tuple[np.ndarray, int]:  # fmt: skip
    """`say` -> (float32 mono samples, rate). The temp WAV is deleted before returning."""
    if not shutil.which("say"):
        raise VoiceSetupError("macOS `say` isn't available.")
    folder = Path(tempfile.mkdtemp(prefix="jarvis-say-"))  # 0700, only this user
    wav = folder / "reply.wav"
    try:
        from jarvis.voices import say_args

        argv = ["say", *say_args(voice), "-o", str(wav), "--file-format=WAVE",
                "--data-format=LEI16@22050"]  # fmt: skip
        run(argv, input=text, text=True, check=True, timeout=180, capture_output=True)
        with wave.open(str(wav), "rb") as w:
            rate, frames = w.getframerate(), w.readframes(w.getnframes())
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, rate


class WavSpeaker:
    def __init__(self, render: Callable[[str], tuple[np.ndarray, int]] | None = None,
                 voice: str | None = None) -> None:  # fmt: skip
        self.render = render or (lambda text: render_speech(text, voice=voice))

    def say(self, text: str, on_level: Callable[[float], None], stop: threading.Event) -> None:
        if not text:
            return
        samples, rate = self.render(text)
        if stop.is_set() or samples.size == 0:
            return
        sd = _sd()
        pos = 0
        done = threading.Event()

        def callback(outdata, frames, time_info, status) -> None:
            nonlocal pos
            if stop.is_set():
                outdata[:] = 0
                raise sd.CallbackStop
            chunk = samples[pos : pos + frames]
            pos += frames
            on_level(float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0)
            outdata[: len(chunk), 0] = chunk
            outdata[len(chunk) :] = 0
            if len(chunk) < frames:
                raise sd.CallbackStop

        with sd.OutputStream(samplerate=rate, channels=1, dtype="float32", blocksize=BLOCK,
                             callback=callback, finished_callback=done.set):  # fmt: skip
            while not done.wait(0.05):
                if stop.is_set():
                    break
        on_level(0.0)
