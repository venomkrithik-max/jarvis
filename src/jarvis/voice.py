"""`jarvis voice`: push-to-talk voice chat on CPU.

Press Enter to start recording and Enter again to stop. Speech-to-text runs locally with
faster-whisper (device="cpu", int8; no GPU). The transcript goes through the same Assistant
(router, tools, safety rules) as `jarvis chat`; replies are printed and spoken with macOS `say`.
Saves are confirmed by voice: "yes" confirms, anything else is no.

Privacy: audio is kept in memory only (a NumPy array handed straight to the model). It is never
written to disk and never sent anywhere; only the transcript may reach the LLM (and only in
docs/general mode; personal mode never calls the LLM).

The speech model is never downloaded implicitly: a missing model is a VoiceSetupError that
points to `jarvis voice-setup`, which shows the size and asks first.
"""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from jarvis.agent.safety import Verdict
from jarvis.llm.base import ProviderError, ToolCall
from jarvis.prompts import GENERAL_LABEL
from jarvis.textfmt import plain_text

SAMPLE_RATE = 16_000
SILENCE_LEVEL = 1e-4
MAX_SPOKEN_CHARS = 600
# Approximate download sizes of the CTranslate2 conversions (Systran/faster-whisper-*).
MODEL_SIZES_MB = {"tiny.en": 75, "base.en": 145, "small.en": 485}
# Words Whisper otherwise mishears. Only a decoding hint for the local model; set your own with
# JARVIS_VOICE_VOCAB (comma-separated names, project words). Keep personal data out of it.
DEFAULT_VOCAB = "Jarvis."
QUIT_WORDS = {"quit", "exit", "stop", "goodbye", "bye", "bye jarvis", "q"}
MIC_HINT = (
    "I heard only silence. If you didn't see a microphone prompt, allow it: System Settings > "
    "Privacy & Security > Microphone > turn on the app you run jarvis from (Terminal, iTerm or "
    "VS Code), then restart that app."
)


class VoiceSetupError(RuntimeError):
    """Voice can't start (missing model, package or microphone); the message says what to do."""


class Recorder(Protocol):
    def record(self) -> np.ndarray: ...


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray) -> str: ...


class Speaker(Protocol):
    def say(self, text: str) -> None: ...


# ---- text helpers ---------------------------------------------------------------------------


def is_yes(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and words[0] == "yes" and "no" not in words


_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_INLINE_CODE = re.compile(r"`([^`\n]*)`")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+")
_CODE_MARK = "\x00CODE\x00"
MAX_INLINE_CODE = 30


def speakable(text: str) -> str:
    """What `say` reads: prose only. The screen still shows everything.

    Dropped: the mode tag, [n] markers, list lines (replaced by "N items are on screen"),
    URLs, code blocks ("The code is on screen"), long inline code, table rows and heading
    marks. A Markdown link reads as its text; short inline code reads without backticks.
    """
    text = re.sub(r"^\[(?:docs|general|personal|explain)(?: -> general)?\]\s*", "", text.strip())
    text = plain_text(text)
    text = text.replace("[Local model] ", "From the local model. ")
    text = text.replace(GENERAL_LABEL, "General answer, not from your documents.")
    text = _FENCE.sub(f"\n{_CODE_MARK}\n", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _INLINE_CODE.sub(lambda m: m[1] if len(m[1]) <= MAX_INLINE_CODE else "", text)
    lines, items = [], 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("|"):
            continue
        if _LIST_ITEM.match(line):
            items += 1
            continue
        if stripped == _CODE_MARK:
            lines.append("The code is on screen.")
            continue
        lines.append(re.sub(r"^(?:#{1,6}|>)\s*", "", stripped))
    if items:
        lines.append(f"{items} items are on screen." if items > 1 else "1 item is on screen.")
    text = " ".join(lines)
    text = re.sub(r"\s*\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
    if not text:
        return "It's on screen."
    if len(text) > MAX_SPOKEN_CHARS:
        cut = text[:MAX_SPOKEN_CHARS]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = (cut[: end + 1] if end > 100 else cut) + " The rest is on screen."
    return text


def describe(call: ToolCall) -> str:
    a = call.arguments
    due = str(a.get("due", "")).replace("T", " ")
    return {
        "set_reminder": f"a reminder to {a.get('text')} at {due}",
        "save_note": f"a note: {a.get('text')}",
        "add_task": f"a task: {a.get('text')}",
        "complete_task": f"task {a.get('id')} as done",
    }.get(call.name, call.name)


# ---- the session ----------------------------------------------------------------------------


class VoiceSession:
    def __init__(
        self,
        recorder: Recorder,
        transcriber: Transcriber,
        speaker: Speaker,
        *,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self.recorder = recorder
        self.transcriber = transcriber
        self.speaker = speaker
        self.input_fn = input_fn
        self.print_fn = print_fn
        self.assistant = None  # set by the caller (needs self.confirm)

    def tell(self, text: str) -> None:
        self.print_fn(text)
        self.speaker.say(speakable(text))

    def listen(self) -> str | None:
        audio = self.recorder.record()
        if audio.size == 0 or float(np.max(np.abs(audio))) < SILENCE_LEVEL:
            self.print_fn(MIC_HINT)
            return None
        text = self.transcriber.transcribe(audio).strip()
        self.print_fn(f"you said: {text}")
        if not text:
            self.speaker.say("Sorry, I didn't catch that.")
            return None
        return text

    def confirm(self, call: ToolCall, verdict: Verdict) -> bool:
        """Spoken y/N for saves: only an answer starting with "yes" confirms."""
        self.tell(f"Should I save {describe(call)}? Press Enter, say yes or no, then press Enter.")
        try:
            self.input_fn("[Enter] to answer: ")
        except (EOFError, KeyboardInterrupt):
            return False
        answer = self.listen()
        return is_yes(answer or "")

    def run(self) -> None:
        self.print_fn("Voice mode. Press Enter, speak, press Enter again. Say or type 'quit'.")
        while True:
            try:
                typed = self.input_fn("[Enter] to talk, or type: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if typed.lower() in QUIT_WORDS:
                return
            question = typed or self.listen()
            if not question:
                continue
            if question.lower().strip(" .!?") in QUIT_WORDS:
                self.speaker.say("Bye.")
                return
            try:
                reply = self.assistant.ask(question)
            except ProviderError as exc:
                from jarvis.errors import explain

                self.tell(f"Error: {explain(exc)}")
                continue
            self.print_fn(f"{reply.label} {plain_text(reply.text)}")
            for c in reply.citations:
                self.print_fn("  " + c.label())
            self.speaker.say(speakable(reply.render()))


# ---- real components (lazy imports: only needed for `jarvis voice`) -------------------------


def model_path(model: str, models_dir: Path) -> Path:
    return models_dir / f"faster-whisper-{model}"


class WhisperTranscriber:
    def __init__(self, model: str, models_dir: Path, cpu_threads: int = 4,
                 vocab: str = DEFAULT_VOCAB) -> None:  # fmt: skip
        self.vocab = vocab
        path = model_path(model, models_dir)
        if not (path / "model.bin").exists():
            size = MODEL_SIZES_MB.get(model)
            raise VoiceSetupError(
                f"Speech model {model!r} isn't downloaded yet. Run `jarvis voice-setup"
                f"{'' if model == 'base.en' else ' --model ' + model}`"
                f"{f' (about {size} MB)' if size else ''}; it asks before downloading."
            )
        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceSetupError("Voice packages missing: pip install -e '.[voice]'") from exc
        ctranslate2.set_log_level(logging.ERROR)  # hide its "try device='mps'" tip; we stay on CPU
        # device="cpu" explicitly: never touch the GPU (MPS is busy with training).
        self.model = WhisperModel(str(path), device="cpu", compute_type="int8",
                                  cpu_threads=cpu_threads)  # fmt: skip

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio, language="en", beam_size=1, vad_filter=True,
            condition_on_previous_text=False, initial_prompt=self.vocab or None,
        )  # fmt: skip
        return " ".join(s.text.strip() for s in segments).strip()


class SoundDeviceRecorder:
    """Records from the default microphone into memory until Enter is pressed."""

    def __init__(self, max_seconds: int = 60, input_fn: Callable[[str], str] = input) -> None:
        self.max_samples = max_seconds * SAMPLE_RATE
        self.input_fn = input_fn

    def record(self) -> np.ndarray:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            raise VoiceSetupError("Voice packages missing: pip install -e '.[voice]'") from exc
        chunks: list[np.ndarray] = []

        def callback(indata, frames, time_info, status) -> None:
            if sum(len(c) for c in chunks) < self.max_samples:
                chunks.append(indata[:, 0].copy())

        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                callback=callback):  # fmt: skip
                self.input_fn("  recording... [Enter] to stop ")
        except sd.PortAudioError as exc:
            raise VoiceSetupError(f"Couldn't open the microphone ({exc}). {MIC_HINT}") from exc
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)[: self.max_samples]


class SaySpeaker:
    """macOS `say`. Text goes in on stdin, so it can never be parsed as command-line options."""

    def __init__(self, voice: str | None = None) -> None:
        self.available = shutil.which("say") is not None
        self.voice = voice  # already checked by jarvis.voices.resolve (None: macOS default)

    def say(self, text: str) -> None:
        from jarvis.voices import say_args

        if self.available and text:
            with contextlib.suppress(subprocess.TimeoutExpired, KeyboardInterrupt):
                subprocess.run(["say", *say_args(self.voice)], input=text, text=True,
                               check=False, timeout=180)  # fmt: skip


class RenderedSpeaker:
    """Speaks rendered audio (Kokoro, or macOS as its fallback) for `jarvis voice`."""

    def __init__(self, render, play=None) -> None:
        from jarvis.tts import play as default_play

        self.render, self.play = render, play or default_play

    def say(self, text: str) -> None:
        if text:
            with contextlib.suppress(KeyboardInterrupt):
                self.play(*self.render(text))


def download_model(model: str, models_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    path = model_path(model, models_dir)
    snapshot_download(
        repo_id=f"Systran/faster-whisper-{model}",
        local_dir=str(path),
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*",
                        "preprocessor_config.json"],
    )  # fmt: skip
    return path
