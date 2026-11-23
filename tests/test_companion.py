"""Companion Phase 1: gestures, orb state, the answer loop and speech rendering.

Pure logic and fakes only: no window, no microphone, no key tap, no permission prompts.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.companion import gestures as g
from jarvis.companion.engine import Engine, Inline
from jarvis.companion.state import (
    ERROR,
    IDLE,
    LISTENING,
    SIZES,
    SPEAKING,
    THINKING,
    Animator,
    OrbModel,
    level_from_rms,
)
from jarvis.llm.base import ProviderError

CTRL_ALT = g.Mods(ctrl=True, alt=True)
NONE = g.Mods()

# ---- gestures ---------------------------------------------------------------------------------


def test_hold_ctrl_alt_starts_after_the_delay_and_release_sends():
    d = g.GestureDetector(hold_delay=0.25)
    assert d.flags(g.Mods(ctrl=True), 0.0) == []
    assert d.flags(CTRL_ALT, 0.05) == []
    assert d.tick(0.2) == []  # not yet
    assert d.tick(0.31) == [g.TALK_START]
    assert d.tick(0.5) == []  # once
    assert d.flags(g.Mods(ctrl=True), 2.0) == [g.TALK_END]


def test_a_quick_ctrl_alt_shortcut_never_starts_listening():
    d = g.GestureDetector(hold_delay=0.25)
    d.flags(CTRL_ALT, 0.0)
    assert d.key(0.1) == []  # Ctrl+Alt+T in another app
    assert d.tick(0.5) == []  # spoiled until both keys are released
    d.flags(NONE, 0.6)
    d.flags(CTRL_ALT, 1.0)
    assert d.tick(1.3) == [g.TALK_START]  # a fresh hold works again


def test_a_key_or_extra_modifier_while_talking_cancels():
    d = g.GestureDetector(hold_delay=0.0)
    d.flags(CTRL_ALT, 0.0)
    assert d.tick(0.01) == [g.TALK_START]
    assert d.key(0.5) == [g.TALK_CANCEL]
    d2 = g.GestureDetector(hold_delay=0.0)
    d2.flags(CTRL_ALT, 0.0)
    d2.tick(0.01)
    assert d2.flags(g.Mods(ctrl=True, alt=True, cmd=True), 0.5) == [g.TALK_CANCEL]


def test_ctrl_alt_with_shift_or_cmd_is_not_the_talk_chord():
    d = g.GestureDetector(hold_delay=0.0)
    d.flags(g.Mods(ctrl=True, alt=True, shift=True), 0.0)
    assert d.tick(1.0) == []


def test_tap_option_command_opens_the_box():
    d = g.GestureDetector(tap_max=0.45)
    d.flags(g.Mods(alt=True), 0.0)
    d.flags(g.Mods(alt=True, cmd=True), 0.05)
    d.flags(g.Mods(cmd=True), 0.2)
    assert d.flags(NONE, 0.3) == [g.TYPE_BOX]


def test_holding_option_command_or_using_it_as_a_shortcut_does_not():
    d = g.GestureDetector(tap_max=0.45)
    d.flags(g.Mods(alt=True, cmd=True), 0.0)
    assert d.flags(NONE, 1.0) == []  # held too long
    d.flags(g.Mods(alt=True, cmd=True), 2.0)
    d.key(2.1)  # Option+Command+D (Dock) etc.
    assert d.flags(NONE, 2.2) == []


def test_escape_is_reported():
    assert g.GestureDetector().key(0.0, escape=True) == [g.ESCAPE]


# ---- orb state --------------------------------------------------------------------------------


def test_levels_map_quiet_to_zero_and_loud_to_one():
    assert level_from_rms(0.0) == 0.0 and level_from_rms(1e-6) == 0.0
    assert 0.2 < level_from_rms(0.02) < 0.8 and level_from_rms(1.0) == 1.0


def test_orb_smooths_rises_fast_and_falls_slowly():
    orb = OrbModel()
    orb.set_state(LISTENING)
    orb.feed(0.3)
    _, up = orb.step(0.0)
    orb.feed(0.0)
    _, down = orb.step(0.03)
    assert up > 0.4 and down > up * 0.8  # attack 0.6, release 0.12


def test_error_flash_returns_to_idle():
    orb = OrbModel()
    orb.set_state(ERROR, now=10.0)
    assert orb.step(10.5)[0] == ERROR and orb.step(11.6)[0] == IDLE
    with pytest.raises(ValueError):
        orb.set_state("dancing")


def settle(anim, state, level=0.0, start=0.0, seconds=2.0):
    """Run frames at 30 fps; returns the last Look."""
    look, t = None, start
    while t < start + seconds:
        look = anim.frame(state, level, t)
        t += 1 / 30
    return look


def test_states_blend_instead_of_jumping():
    from jarvis.companion.state import COLOURS

    anim = Animator()
    settle(anim, IDLE)
    first = anim.frame(LISTENING, 0.0, 2.0 + 1 / 30)  # one frame after the change
    assert first.rgb != COLOURS[LISTENING] and first.rgb != COLOURS[IDLE]  # in between
    later = settle(anim, LISTENING, start=2.1)
    assert all(abs(a - b) < 0.01 for a, b in zip(later.rgb, COLOURS[LISTENING], strict=True))


def test_louder_voice_means_bigger_halo_and_further_ripples():
    quiet = settle(Animator(), SPEAKING, 0.0)
    loud = settle(Animator(), SPEAKING, 1.0)
    assert loud.halo > quiet.halo and loud.halo_alpha > quiet.halo_alpha and loud.core > quiet.core
    assert max(r.radius for r in loud.ripples) > max(r.radius for r in quiet.ripples)
    assert max(r.alpha for r in loud.ripples) > max(r.alpha for r in quiet.ripples)


def test_ripples_only_for_voice_states_and_fade_out_smoothly():
    anim = Animator()
    assert settle(anim, IDLE).ripples == [] and settle(anim, THINKING, start=3).ripples == []
    settle(anim, SPEAKING, 0.8, start=6)
    fading = anim.frame(IDLE, 0.0, 8.0 + 1 / 30)
    assert fading.ripples and max(r.alpha for r in fading.ripples) > 0  # not cut off
    assert settle(anim, IDLE, start=8.1).ripples == []


def test_thinking_breathes():
    anim = Animator()
    settle(anim, THINKING)
    glows = [anim.frame(THINKING, 0.0, 2.0 + i / 10).glow for i in range(25)]
    assert max(glows) - min(glows) > 0.05


def test_look_stays_inside_the_panel_at_full_volume():
    look = settle(Animator(), SPEAKING, 1.0)
    assert look.halo <= 1.0 and all(r.radius <= 1.0 for r in look.ripples) and 0 <= look.glow <= 1


def test_sizes_and_setting(monkeypatch):
    from jarvis.config import Settings

    assert SIZES["small"] < SIZES["default"]
    monkeypatch.setenv("JARVIS_ORB_SIZE", "small")
    assert Settings.from_env().orb_size == "small"
    monkeypatch.setenv("JARVIS_ORB_SIZE", "huge")
    with pytest.raises(ValueError):
        Settings.from_env()


# ---- the engine -------------------------------------------------------------------------------


class FakeRecorder:
    def __init__(self, audio):
        self.audio, self.started, self.stopped = audio, 0, 0

    def start(self, on_level):
        self.started += 1
        on_level(0.1)

    def stop(self):
        self.stopped += 1
        return self.audio


class FakeSpeaker:
    def __init__(self):
        self.said = []

    def say(self, text, on_level, stop):
        self.said.append(text)
        on_level(0.2)


class FakeAssistant:
    def __init__(self, fail=None):
        self.asked, self.fail = [], fail

    def ask(self, text):
        self.asked.append(text)
        if self.fail:
            raise self.fail
        return SimpleNamespace(render=lambda: f"[general] answer to {text}")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(audio=None, assistant=None, transcript="when is my ML-II test"):
    out, clock = [], Clock()
    speech = np.full(16000, 0.05, dtype=np.float32) if audio is None else audio
    e = Engine(
        orb=OrbModel(), recorder=FakeRecorder(speech),
        transcriber=SimpleNamespace(transcribe=lambda a: transcript),
        assistant=assistant or FakeAssistant(), speaker=FakeSpeaker(), out=out.append,
        worker=Inline(), clock=clock,
    )  # fmt: skip
    return e, out, clock


def test_talk_transcribe_answer_speak_then_idle():
    e, out, clock = make()
    assert e.begin_listening() and e.orb.state == LISTENING
    clock.t = 2.0
    e.end_listening().result()
    assert e.assistant.asked == ["when is my ML-II test"]
    assert out == ["you> when is my ML-II test", "[general] answer to when is my ML-II test"]
    assert e.speaker.said == ["[general] answer to when is my ML-II test"]
    assert e.orb.state == IDLE


def test_an_accidental_tap_is_ignored():
    e, out, clock = make()
    e.begin_listening()
    clock.t = 0.1
    assert e.end_listening() is None and e.assistant.asked == [] and e.orb.state == IDLE


def test_cancel_discards_the_audio():
    e, _, clock = make()
    e.begin_listening()
    clock.t = 3.0
    e.cancel_listening()
    assert e.recorder.stopped == 1 and e.assistant.asked == [] and e.orb.state == IDLE


def test_silence_is_not_sent_anywhere():
    e, out, clock = make(audio=np.zeros(16000, dtype=np.float32))
    e.begin_listening()
    clock.t = 2.0
    e.end_listening().result()
    assert e.assistant.asked == [] and "silence" in out[0]


def test_typed_text_goes_through_the_same_assistant():
    e, out, _ = make()
    e.submit_text("  what tests do I have on Wednesday?  ")
    assert e.assistant.asked == ["what tests do I have on Wednesday?"]
    assert e.submit_text("   ") is None


def test_provider_errors_show_one_line_and_flash_red():
    e, out, _ = make(
        assistant=FakeAssistant(fail=ProviderError("Gemini's daily quota is used up."))
    )
    e.submit_text("hello")
    assert out[-1] == "Error: Gemini's daily quota is used up." and e.orb.state == ERROR


def test_busy_engine_ignores_new_questions_while_thinking():
    e, _, _ = make()
    with e._busy:  # thinking
        e.orb.set_state(THINKING)
        assert e.submit_text("another") is None and not e.begin_listening()


def test_escape_stops_speech():
    e, _, _ = make()
    e.stop_speaking()
    assert e._stop_speech.is_set()


# ---- speech rendering -------------------------------------------------------------------------


def test_render_speech_reads_the_wav_and_deletes_the_temp_folder(tmp_path, monkeypatch):
    import wave

    from jarvis.companion import audio

    made = []

    def fake_say(argv, input, **kw):
        path = argv[argv.index("-o") + 1]
        made.append(path)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes((np.ones(2205, dtype="<i2") * 16384).tobytes())
        assert input == "Hello there." and "Hello" not in " ".join(argv)  # text on stdin only

    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/say")
    samples, rate = audio.render_speech("Hello there.", run=fake_say)
    assert rate == 22050 and samples.size == 2205 and abs(samples[0] - 0.5) < 1e-3
    from pathlib import Path

    assert not Path(made[0]).exists() and not Path(made[0]).parent.exists()


def test_speaker_skips_playback_when_stopped_before_it_starts():
    from jarvis.companion.audio import WavSpeaker

    stop = threading.Event()
    stop.set()
    levels = []
    WavSpeaker(render=lambda t: (np.ones(100, dtype=np.float32), 22050)).say("hi", levels.append,
                                                                              stop)  # fmt: skip
    assert levels == []


# ---- CLI --------------------------------------------------------------------------------------


def test_cli_explains_input_monitoring_without_starting(monkeypatch, tmp_path, capsys):
    pytest.importorskip("Quartz")
    from jarvis import cli
    from jarvis.companion import macos

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(macos, "listen_access", lambda request=False: False)
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    assert cli.main(["companion"]) == 1
    out = capsys.readouterr().out
    assert "Input Monitoring" in out and "never what you type" in out
