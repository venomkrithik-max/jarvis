"""`jarvis chat` wiring: the interactive confirm callback reaches set_reminder (review fix 5)."""

import json

import pytest

from jarvis import cli


@pytest.fixture
def data_dir(tmp_path, monkeypatch, raw_dir):
    data = tmp_path / "data"
    data.mkdir()
    raw_dir.rename(data / "raw")
    monkeypatch.setenv("JARVIS_DATA_DIR", str(data))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    return data


def _tty(monkeypatch, answer: str | None):
    prompts: list[str] = []
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: answer is not None, raising=False)

    def fake_input(prompt=""):
        prompts.append(prompt)
        return answer

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


QUESTION = "Remind me to pay the exam fee on 2030-01-10"


def reminders(data_dir):
    path = data_dir / "reminders.json"
    return json.loads(path.read_text())["reminders"] if path.exists() else []


def test_chat_asks_and_saves_reminder_on_yes(data_dir, monkeypatch, capsys):
    prompts = _tty(monkeypatch, "y")
    assert cli.main(["chat", QUESTION, "--trace"]) == 0
    assert len(prompts) == 1 and prompts[0].startswith("Allow set_reminder(")
    [saved] = reminders(data_dir)
    assert saved["due"].startswith("2030-01-10T09:00")
    out = capsys.readouterr().out
    assert "Reminder saved" in out and "[ask] ok" in out


def test_chat_does_not_save_on_no(data_dir, monkeypatch, capsys):
    prompts = _tty(monkeypatch, "n")
    cli.main(["chat", QUESTION, "--trace"])
    assert len(prompts) == 1 and reminders(data_dir) == []
    assert "[ask] denied" in capsys.readouterr().out


def test_chat_without_tty_skips_unless_yes(data_dir, monkeypatch, capsys):
    prompts = _tty(monkeypatch, None)
    cli.main(["chat", QUESTION])
    assert prompts == [] and reminders(data_dir) == []
    assert "rerun with --yes" in capsys.readouterr().out
    cli.main(["chat", QUESTION, "--yes"])
    assert prompts == [] and len(reminders(data_dir)) == 1
