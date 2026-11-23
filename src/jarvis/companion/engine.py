"""The companion's loop: listen -> transcribe -> answer -> speak, off the UI thread.

Everything it touches is injected (recorder, transcriber, assistant, speaker, output, confirm
and the worker), so tests run it with fakes and an inline worker. One job at a time: a new
question while Jarvis is thinking is ignored (the orb shows it's busy); talking while it
speaks stops the speech first.

Same rules as `jarvis voice`: the transcript goes through the normal Assistant (router,
privacy gate, tools, safety), audio stays in memory, and the speaking text is `speakable()`
prose only.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Protocol

import numpy as np

from jarvis.companion.state import ERROR, IDLE, LISTENING, SPEAKING, THINKING, OrbModel
from jarvis.llm.base import ProviderError

MIN_SECONDS = 0.35  # shorter than this is an accidental press, not speech
SAMPLE_RATE = 16_000
SILENCE_RMS = 1e-3


class StreamingRecorder(Protocol):
    def start(self, on_level: Callable[[float], None]) -> None: ...
    def stop(self) -> np.ndarray: ...


class LevelSpeaker(Protocol):
    def say(self, text: str, on_level: Callable[[float], None], stop: threading.Event) -> None: ...


class Inline(Executor):
    """Runs submitted work immediately (tests)."""

    def submit(self, fn, /, *args, **kwargs):  # type: ignore[override]
        from concurrent.futures import Future

        f: Future = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - delivered through the future
            f.set_exception(exc)
        return f


class Engine:
    def __init__(
        self,
        *,
        orb: OrbModel,
        recorder: StreamingRecorder,
        transcriber,
        assistant,
        speaker: LevelSpeaker | None,
        out: Callable[[str], None] = print,
        render: Callable[[object], str] | None = None,
        speakable: Callable[[str], str] | None = None,
        explain: Callable[[BaseException], str] = str,
        worker: Executor | None = None,
        clock: Callable[[], float] = time.monotonic,
        visualize: Callable[[str, object], object] | None = None,
        show_visual: Callable[[object], None] | None = None,
    ) -> None:
        self.orb, self.recorder, self.transcriber = orb, recorder, transcriber
        self.assistant, self.speaker, self.out = assistant, speaker, out
        self.render = render or (lambda reply: reply.render())
        self.speakable = speakable or (lambda text: text)
        self.explain = explain
        self.worker = worker or ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis")
        self.clock = clock
        self.visualize, self.show_visual = visualize, show_visual  # chart/timeline/to-do panel
        self._busy = threading.Lock()  # held while thinking/speaking
        self._listening = False
        self._listen_started = 0.0
        self._stop_speech = threading.Event()

    # ---- called from the UI thread ------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def begin_listening(self) -> bool:
        if self._listening:
            return False
        if self.orb.state == SPEAKING:
            self.stop_speaking()
        if self.busy and self.orb.state != SPEAKING:
            return False  # still thinking: ignore (the orb shows it)
        try:
            self.recorder.start(self.orb.feed)
        except Exception as exc:  # microphone missing / not allowed
            self._fail(exc)
            return False
        self._listening, self._listen_started = True, self.clock()
        self.orb.set_state(LISTENING)
        return True

    def end_listening(self):
        if not self._listening:
            return None
        self._listening = False
        audio = self.recorder.stop()
        if self.clock() - self._listen_started < MIN_SECONDS:
            self.orb.set_state(IDLE)
            return None
        self.orb.set_state(THINKING)
        return self.worker.submit(self._from_audio, audio)

    def cancel_listening(self) -> None:
        if self._listening:
            self._listening = False
            self.recorder.stop()  # discarded: nothing is transcribed
            self.orb.set_state(IDLE)

    def submit_text(self, text: str):
        text = (text or "").strip()
        if not text:
            return None
        if self.orb.state == SPEAKING:
            self.stop_speaking()  # a new question interrupts the old answer
        elif self.busy:
            return None
        self.orb.set_state(THINKING)
        return self.worker.submit(self._answer, text)

    def run_screen(self, job: Callable[[], object]):
        """Screen explain on the worker: `job` returns a screen.Result (it asks first)."""
        if self.busy:
            return None
        self.orb.set_state(THINKING)
        return self.worker.submit(self._screen, job)

    def _screen(self, job) -> None:
        with self._busy:
            try:
                result = job()
            except Exception as exc:
                self._fail(exc)
                return
            self.out(result.text)
            if result.sent and self.speaker is not None:
                self._stop_speech.clear()
                self.orb.set_state(SPEAKING)
                try:
                    self.speaker.say(self.speakable(result.text), self.orb.feed, self._stop_speech)
                except Exception as exc:
                    self._fail(exc)
                    return
            self.orb.set_state(IDLE)

    def stop_speaking(self) -> None:
        self._stop_speech.set()

    # ---- worker thread ------------------------------------------------------------------------

    def _from_audio(self, audio: np.ndarray) -> str | None:
        with self._busy:
            if audio.size == 0 or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
                self.out("(heard only silence; check the microphone permission for this app)")
                self.orb.set_state(IDLE)
                return None
            try:
                text = self.transcriber.transcribe(audio).strip()
            except Exception as exc:
                self._fail(exc)
                return None
            if not text:
                self.out("(didn't catch that)")
                self.orb.set_state(IDLE)
                return None
        return self._answer(text)

    def _answer(self, text: str) -> str | None:
        with self._busy:
            self.out(f"you> {text}")
            try:
                reply = self.assistant.ask(text)
            except ProviderError as exc:
                self._fail(exc)
                return None
            shown = self.render(reply)
            self.out(shown)
            self._visual(text, reply)
            if self.speaker is not None:
                self._stop_speech.clear()
                self.orb.set_state(SPEAKING)
                try:
                    self.speaker.say(self.speakable(shown), self.orb.feed, self._stop_speech)
                except Exception as exc:
                    self._fail(exc)
                    return shown
            self.orb.set_state(IDLE)
            return shown

    def _visual(self, question: str, reply) -> None:
        if self.visualize is None or self.show_visual is None:
            return
        try:
            visual = self.visualize(question, reply)
        except Exception:  # a visual is a bonus; never let it break the answer
            return
        if visual is not None:
            self.show_visual(visual)

    def _fail(self, exc: BaseException) -> None:
        self.out(f"Error: {self.explain(exc)}")
        self.orb.set_state(ERROR, self.clock())
