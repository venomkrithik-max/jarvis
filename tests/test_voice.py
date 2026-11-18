"""Voice mode with fake recorder/transcriber/speaker: no microphone, model or audio files."""

import numpy as np
import pytest

from jarvis.assistant import Assistant
from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider
from jarvis.personal import PersonalAssistant
from jarvis.tools.reminders import ReminderStore
from jarvis.voice import (
    VoiceSession,
    VoiceSetupError,
    WhisperTranscriber,
    is_yes,
    speakable,
)

SPEECH = np.full(16000, 0.1, dtype=np.float32)  # "audio" with signal
SILENCE = np.zeros(16000, dtype=np.float32)


class FakeRecorder:
    def __init__(self, clips=None):
        self.clips = list(clips or [])
        self.calls = 0

    def record(self) -> np.ndarray:
        self.calls += 1
        return self.clips.pop(0) if self.clips else SPEECH


class FakeTranscriber:
    def __init__(self, texts):
        self.texts = list(texts)
        self.seen: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> str:
        assert isinstance(audio, np.ndarray)  # audio stays in memory, never a file path
        self.seen.append(audio)
        return self.texts.pop(0)


class FakeSpeaker:
    def __init__(self):
        self.said: list[str] = []

    def say(self, text: str) -> None:
        self.said.append(text)


@pytest.fixture
def make_session(tools, clock, tmp_path):
    def _make(transcripts, keys, script=None, clips=None):
        keys = iter(keys)
        out: list[str] = []
        rec, stt, spk = FakeRecorder(clips), FakeTranscriber(transcripts), FakeSpeaker()
        session = VoiceSession(rec, stt, spk, input_fn=lambda prompt="": next(keys),
                               print_fn=out.append)  # fmt: skip
        personal = PersonalAssistant(ReminderStore(tmp_path / "reminders.json", clock),
                                     tmp_path / "memory.json", clock)  # fmt: skip
        session.assistant = Assistant(FakeProvider(script=script), tools, personal, clock,
                                      confirm=session.confirm)  # fmt: skip
        return session, rec, stt, spk, out

    return _make


def test_push_to_talk_question_is_answered_printed_and_spoken(make_session):
    s, rec, stt, spk, out = make_session(
        ["What is recursion?"],
        ["", "quit"],
        script=[LLMResponse(text="A function that calls itself [2].")],
    )
    s.run()
    assert rec.calls == 1
    text = "\n".join(out)
    assert "you said: What is recursion?" in text
    assert "[general] [General answer, not from your documents]" in text
    assert spk.said[-1] == ("General answer, not from your documents. "
                            "A function that calls itself.")  # fmt: skip


def test_spoken_yes_confirms_a_save(make_session, tmp_path, clock):
    s, rec, _, spk, out = make_session(
        ["remind me to call home tomorrow at 6pm", "Yes."], ["", "", "quit"]
    )
    s.run()
    assert rec.calls == 2  # the question, then the spoken confirmation
    assert any("say yes or no" in x.lower() for x in spk.said)
    [r] = ReminderStore(tmp_path / "reminders.json", clock).list()
    assert r.text == "call home"


@pytest.mark.parametrize("answer", ["no", "yeah", "sure", ""])
def test_anything_but_yes_is_no(make_session, tmp_path, clock, answer):
    s, _, _, spk, _ = make_session(["note that the lab is in room 204", answer], ["", "", "quit"])
    s.run()
    assert not (tmp_path / "memory.json").exists()
    assert "not saved" in spk.said[-1].lower()


def test_sensitive_save_is_refused_without_asking(make_session, tmp_path):
    s, rec, _, spk, _ = make_session(["note that my USN is 1VV21AI001"], ["", "quit"])
    s.run()
    assert rec.calls == 1 and "won't save" in spk.said[-1]
    assert not (tmp_path / "memory.json").exists()


def test_silence_explains_the_microphone_permission(make_session):
    s, _, stt, spk, out = make_session([], ["", "quit"], clips=[SILENCE])
    s.run()
    assert stt.seen == []  # nothing to transcribe
    assert "Microphone" in "\n".join(out)


def test_empty_transcript_and_spoken_quit(make_session):
    s, rec, _, spk, out = make_session(["", "quit"], ["", ""])
    s.run()
    assert rec.calls == 2 and "didn't catch" in spk.said[0].lower()


def test_typed_quit_and_eof_end_the_session(make_session):
    s, rec, *_ = make_session([], ["quit"])
    s.run()
    assert rec.calls == 0

    def eof(prompt=""):
        raise EOFError

    s.input_fn = eof
    s.run()


@pytest.mark.parametrize(
    ("text", "yes"),
    [("yes", True), ("Yes.", True), ("yes please", True), ("YES!", True),
     ("no", False), ("yeah", False), ("", False), ("I guess yes", False)],
)  # fmt: skip
def test_is_yes(text, yes):
    assert is_yes(text) is yes


def test_speakable_drops_markers_and_mode_tags():
    assert speakable("[docs] Fee due 20 Nov [1][2]. Late fee [3].") == ("Fee due 20 Nov. Late fee.")
    assert speakable("x" * 2000).endswith("The rest is on screen.")


def test_transcriber_never_downloads_a_missing_model(tmp_path):
    with pytest.raises(VoiceSetupError, match="jarvis voice-setup"):
        WhisperTranscriber("base.en", tmp_path / "models")
    assert not (tmp_path / "models").exists()  # nothing was created or fetched


def test_transcriber_uses_cpu_settings_and_the_vocabulary_hint():
    class FakeModel:
        def transcribe(self, audio, **kw):
            self.kw = kw
            return iter([type("Seg", (), {"text": " Veritas checkpoint "})()]), None

    t = WhisperTranscriber.__new__(WhisperTranscriber)
    t.model, t.vocab = FakeModel(), "Jarvis, Veritas."
    assert t.transcribe(SPEECH) == "Veritas checkpoint"
    assert t.model.kw["initial_prompt"] == "Jarvis, Veritas."
    assert t.model.kw["language"] == "en"


def test_vocabulary_hint_is_a_setting_with_a_neutral_default(monkeypatch):
    from jarvis.config import Settings
    from jarvis.voice import DEFAULT_VOCAB

    monkeypatch.delenv("JARVIS_VOICE_VOCAB", raising=False)
    assert Settings.from_env().voice_vocab == DEFAULT_VOCAB == "Jarvis."
    monkeypatch.setenv("JARVIS_VOICE_VOCAB", "Jarvis, Veritas, nanoGPT.")
    assert Settings.from_env().voice_vocab == "Jarvis, Veritas, nanoGPT."


# ---- step 6: speak only prose ---------------------------------------------------------------


def test_lists_are_not_read_out():
    text = (
        "[personal] Your tasks:\n- finish the DBMS record (id 1)\n- buy notebooks (id 2)\n3. third"
    )
    assert speakable(text) == "Your tasks: 3 items are on screen."
    assert speakable("Here it is:\n* one") == "Here it is: 1 item is on screen."


def test_urls_and_link_targets_are_dropped():
    out = speakable("See [the paper](https://arxiv.org/abs/1706.03762) or www.example.org/x now.")
    assert out == "See the paper or now."
    assert "http" not in speakable("Source: https://example.org/a?b=c [1].")


def test_code_is_skipped():
    out = speakable("Run this:\n```python\nprint('hi')\nfor i in range(3): pass\n```\nThen relax.")
    assert out == "Run this: The code is on screen. Then relax."
    assert speakable("Use `jarvis due` daily.") == "Use jarvis due daily."
    long_code = "Call `ReminderStore(settings.reminders_path, SystemClock()).list()` here."
    assert speakable(long_code) == "Call here."


def test_tables_and_heading_marks_are_skipped():
    out = speakable("## Summary\nPlain words here.\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert out == "Summary Plain words here."


def test_nothing_speakable_left():
    assert speakable("- only\n- a\n- list") == "3 items are on screen."
    assert speakable("```\ncode only\n```") == "The code is on screen."


def test_plain_prose_is_unchanged():
    s = "The warmup is 2000 steps. The learning rate peaks at 3e-4."
    assert speakable(s) == s
