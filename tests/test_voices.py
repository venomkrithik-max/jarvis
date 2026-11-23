"""macOS voice choice: listing, quality, JARVIS_VOICE checks, and `say` arguments."""

import contextlib
import subprocess

from jarvis import voices
from jarvis.voices import Voice, installed, quality_of, resolve, say_args

DANIEL = Voice("Daniel", "Daniel (English (UK))", "en_GB", "Compact",
               "com.apple.voice.compact.en-GB.Daniel")  # fmt: skip
SAMPLE = [
    DANIEL,
    DANIEL,
    Voice("Ava", "Ava (Premium)", "en_US", "Premium", "com.apple.voice.premium.en-US.Ava"),
    Voice("Eddy", "Eddy (English (UK))", "en_GB", "Eloquence", "com.apple.eloquence.en-GB.Eddy"),
    Voice("Eddy", "Eddy (English (US))", "en_US", "Eloquence", "com.apple.eloquence.en-US.Eddy"),
    Voice("Zarvox", "Zarvox", "en_US", "Classic", "com.apple.speech.synthesis.voice.Zarvox"),
    Voice("Amélie", "Amélie", "fr_CA", "Compact", "com.apple.voice.compact.fr-CA.Amelie"),
]  # fmt: skip


def test_quality_from_identifier():
    assert quality_of("com.apple.voice.premium.en-US.Ava") == "Premium"
    assert quality_of("com.apple.voice.enhanced.en-GB.Daniel") == "Enhanced"
    assert quality_of("com.apple.voice.compact.en-GB.Daniel") == "Compact"
    assert quality_of("com.apple.eloquence.en-GB.Eddy") == "Eloquence"
    assert quality_of("com.apple.speech.synthesis.voice.Fred") == "Classic"


def test_installed_dedupes_filters_language_and_puts_best_first():
    got = installed("en", source=lambda: SAMPLE)
    assert [v.quality for v in got][:2] == ["Premium", "Compact"]
    assert sum(v.name == "Daniel" for v in got) == 1 and all(v.locale.startswith("en") for v in got)


def test_default_is_daniel(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.delenv("JARVIS_VOICE", raising=False)
    assert Settings.from_env().voice == "Daniel" == voices.DEFAULT_VOICE


def test_resolve_short_and_full_names():
    assert resolve("daniel", SAMPLE) == ("Daniel", "")
    assert resolve("Eddy (English (UK))", SAMPLE) == ("Eddy (English (UK))", "")  # exact pick
    assert resolve("", SAMPLE) == (None, "")


def test_unknown_or_unsafe_names_fall_back_to_the_macos_default():
    name, warning = resolve("Nobody", SAMPLE)
    assert name is None and "isn't installed" in warning
    name, warning = resolve("-o /tmp/x", SAMPLE)  # can't become a `say` option
    assert name is None and "doesn't look like a voice name" in warning


def test_say_args():
    assert say_args("Daniel") == ["-v", "Daniel"] and say_args(None) == []


def test_parsing_say_output_when_appkit_is_missing():
    out = ("Daniel (English (UK)) en_GB    # Hello! My name is Daniel.\n"
           "Ava (Premium)       en_US    # Hello! My name is Ava.\n"
           "Fred                en_US    # Hello! My name is Fred.\n")  # fmt: skip
    got = voices._from_say(run=lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert [(v.name, v.quality) for v in got] == [("Daniel", "?"), ("Ava", "Premium"),
                                                  ("Fred", "?")]  # fmt: skip


def test_speakers_pass_the_voice_to_say(monkeypatch):
    from jarvis.companion import audio
    from jarvis.voice import SaySpeaker

    calls = []
    monkeypatch.setattr("subprocess.run", lambda argv, **kw: calls.append(argv))
    s = SaySpeaker("Daniel")
    s.available = True
    s.say("hello")
    assert calls[-1] == ["say", "-v", "Daniel"]

    def fake(argv, **kw):
        calls.append(argv)
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(audio.shutil, "which", lambda n: "/usr/bin/say")
    with contextlib.suppress(subprocess.CalledProcessError):
        audio.render_speech("hi", run=fake, voice="Daniel")
    assert calls[-1][:3] == ["say", "-v", "Daniel"] and "hi" not in calls[-1]


def test_cli_lists_voices_and_marks_the_choice(monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setattr(voices, "installed", lambda lang="en", source=None: SAMPLE[:1])
    assert cli.main(["voices"]) == 0
    out = capsys.readouterr().out
    assert "Daniel" in out and "<- JARVIS_VOICE" in out and "No Enhanced or Premium" in out
