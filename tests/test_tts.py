"""Speech engines: Kokoro (local neural voice) with a pinned-checksum check and a fallback to
the macOS voice, never to anything online. No real model is loaded here."""

import hashlib

import numpy as np
import pytest

from jarvis import tts


class FakeKokoro:
    def __init__(self, model, voices, fail=False):
        self.model, self.voices, self.fail, self.calls = model, voices, fail, []

    def get_voices(self):
        return ["af_heart", "bm_george", "bm_daniel", "bf_emma"]

    def create(self, text, voice, speed, lang):
        self.calls.append((text, voice, lang))
        if self.fail:
            raise RuntimeError("onnx exploded")
        return np.ones(2400, dtype=np.float32) * 0.1, 24000


@pytest.fixture
def kokoro_files(tmp_path, monkeypatch):
    """Tiny stand-in files with their real hashes pinned in place of the real ones."""
    folder = tmp_path / "models" / "kokoro"
    folder.mkdir(parents=True)
    pinned = []
    for name, body in (("kokoro-v1.0.int8.onnx", b"model"), ("voices-v1.0.bin", b"voices")):
        (folder / name).write_bytes(body)
        pinned.append(tts.ModelFile(name, len(body), hashlib.sha256(body).hexdigest()))
    monkeypatch.setattr(tts, "KOKORO_FILES", tuple(pinned))
    return tmp_path / "models"


def test_real_pins_match_the_downloaded_release_sizes():
    sizes = {f.name: f.size for f in tts.KOKORO_FILES}
    assert sizes == {"kokoro-v1.0.int8.onnx": 92_361_271, "voices-v1.0.bin": 28_214_398}
    assert all(len(f.sha256) == 64 for f in tts.KOKORO_FILES) and tts.KOKORO_MB == 120.6


def test_kokoro_renders_bm_george_in_british_english(kokoro_files):
    engine = {}

    def loader(model, voices):
        engine["k"] = FakeKokoro(model, voices)
        return engine["k"]

    voice = tts.KokoroVoice(kokoro_files, "bm_george", loader=loader)
    samples, rate = voice.render("Your test is on Tuesday.")
    assert rate == 24000 and samples.dtype == np.float32
    assert engine["k"].calls == [("Your test is on Tuesday.", "bm_george", "en-gb")]


def test_missing_files_unknown_voice_and_tampered_files_are_refused(kokoro_files, tmp_path):
    with pytest.raises(tts.TTSUnavailable, match="isn't downloaded"):
        tts.KokoroVoice(tmp_path / "nothing", loader=FakeKokoro)
    with pytest.raises(tts.TTSUnavailable, match="no voice 'zz_nobody'"):
        tts.KokoroVoice(kokoro_files, "zz_nobody", loader=FakeKokoro)
    (kokoro_files / "kokoro" / "voices-v1.0.bin").write_bytes(b"VOICES")  # same size, changed
    with pytest.raises(tts.TTSUnavailable, match="pinned checksum"):
        tts.KokoroVoice(kokoro_files, loader=FakeKokoro)


def test_choose_macos_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "macos_render", lambda voice: ("mac", voice))
    assert tts.choose("macos", tmp_path, macos_voice="Daniel") == ("macos", ("mac", "Daniel"))


def test_unavailable_kokoro_falls_back_to_the_macos_voice_with_a_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "macos_render", lambda voice: f"mac:{voice}")
    warnings = []
    engine, render = tts.choose("kokoro", tmp_path / "none", macos_voice="Daniel",
                                warn=warnings.append)  # fmt: skip
    assert engine == "macos" and render == "mac:Daniel"
    assert "isn't downloaded" in warnings[0] and "macOS voice" in warnings[0]


def test_a_failure_while_speaking_uses_the_macos_voice_once_warned(monkeypatch, kokoro_files):
    real_init = tts.KokoroVoice.__init__

    def init(self, models_dir, voice="bm_george", speed=1.0, loader=None):
        real_init(self, models_dir, voice, speed, loader=lambda m, v: FakeKokoro(m, v, fail=True))

    monkeypatch.setattr(tts.KokoroVoice, "__init__", init)
    mac_calls = []

    def mac(text):
        mac_calls.append(text)
        return np.zeros(1), 22050

    monkeypatch.setattr(tts, "macos_render", lambda voice: mac)
    warnings = []
    engine, render = tts.choose("kokoro", kokoro_files, macos_voice="Daniel", warn=warnings.append)
    assert engine == "kokoro"
    render("one")
    render("two")
    assert mac_calls == ["one", "two"] and len(warnings) == 1  # warned once, never silent


def test_download_verifies_and_keeps_nothing_on_a_bad_file(kokoro_files, tmp_path):
    target = tmp_path / "fresh"
    good = {"kokoro-v1.0.int8.onnx": b"model", "voices-v1.0.bin": b"voices"}
    urls = []

    def fetch(url, dest):
        urls.append(url)
        dest.write_bytes(good[url.rsplit("/", 1)[-1]])

    folder = tts.download_kokoro(target, fetch=fetch)
    assert all(u.startswith("https://github.com/thewh1teagle/kokoro-onnx/") for u in urls)
    tts.check_files(folder)  # verified

    def bad(url, dest):
        dest.write_bytes(b"evil!")

    other = tmp_path / "other"
    with pytest.raises(tts.TTSUnavailable, match="nothing was kept"):
        tts.download_kokoro(other, fetch=bad)
    assert not list((other / "kokoro").iterdir())


def test_engine_settings(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.delenv("JARVIS_VOICE_ENGINE", raising=False)
    s = Settings.from_env()
    assert s.voice_engine == "macos" and s.kokoro_voice == "bm_george"
    monkeypatch.setenv("JARVIS_VOICE_ENGINE", "kokoro")
    assert Settings.from_env().voice_engine == "kokoro"
    monkeypatch.setenv("JARVIS_VOICE_ENGINE", "elevenlabs")  # no cloud engines exist
    with pytest.raises(ValueError):
        Settings.from_env()


def test_rendered_speaker_plays_what_the_engine_renders():
    from jarvis.voice import RenderedSpeaker

    played = []
    RenderedSpeaker(lambda t: (np.ones(3), 24000), play=lambda s, r: played.append(r)).say("hi")
    assert played == [24000]


def test_kokoro_setup_asks_before_downloading(monkeypatch, tmp_path, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(tts, "download_kokoro", lambda d: pytest.fail("downloaded without asking"))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    assert cli.main(["voice-setup", "--kokoro"]) == 0
    assert "Nothing downloaded" in capsys.readouterr().out
