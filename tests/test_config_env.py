""".env holds settings only: secret names in it are ignored, with a warning (step 1)."""

import os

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
