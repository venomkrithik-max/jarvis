""".env holds settings only: secret names in it are ignored, with a warning (step 1)."""

import os
from pathlib import Path

from jarvis.config import load_env_file


def test_settings_load_but_secrets_are_skipped(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_TEST_SETTING", raising=False)
    env = tmp_path / ".env"
    env.write_text("JARVIS_TEST_SETTING=42\nGEMINI_API_KEY=AIzaPLAINTEXT0123456789\n")
    ignored = load_env_file(env)
    assert os.environ["JARVIS_TEST_SETTING"] == "42"
    assert "GEMINI_API_KEY" not in os.environ
    assert ignored == ["GEMINI_API_KEY"]


def test_empty_secret_line_is_not_a_warning(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=\n")
    assert load_env_file(env) == []
    assert "GEMINI_API_KEY" not in os.environ


def test_real_environment_is_not_overridden(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TEST_SETTING", "from-shell")
    env = tmp_path / ".env"
    env.write_text("JARVIS_TEST_SETTING=from-file\n")
    load_env_file(env)
    assert os.environ["JARVIS_TEST_SETTING"] == "from-shell"


def test_missing_file_is_fine(tmp_path):
    assert load_env_file(tmp_path / "nope.env") == []


# ---- notes folder (second brain) ------------------------------------------------------------


def test_notes_dir_defaults_under_the_data_dir(monkeypatch, tmp_path):
    from jarvis.config import Settings

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("JARVIS_NOTES_DIR", raising=False)
    monkeypatch.delenv("JARVIS_COLLECTION", raising=False)
    s = Settings.from_env()
    assert s.notes_dir == tmp_path / "data" / "notes"
    assert s.collection == "notes"
    assert not hasattr(s, "raw_dir")


def test_notes_dir_can_point_anywhere_with_tilde(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.setenv("JARVIS_NOTES_DIR", "~/Documents/vault")
    assert Settings.from_env().notes_dir == Path("~/Documents/vault").expanduser()
