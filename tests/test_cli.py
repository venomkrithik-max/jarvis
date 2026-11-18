"""`jarvis chat` wiring: the interactive confirm callback reaches set_reminder (review fix 5)."""

import json

import pytest

from jarvis import cli


@pytest.fixture
def data_dir(tmp_path, monkeypatch, raw_dir):
    data = tmp_path / "data"
    data.mkdir()
    raw_dir.rename(data / "notes")
    monkeypatch.setenv("JARVIS_DATA_DIR", str(data))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("JARVIS_MAX_DISTANCE", "2")  # hash embedder distances aren't calibrated
    monkeypatch.setenv("JARVIS_MORNING_SUMMARY", "0")  # tested in test_morning.py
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


# ---- provider wiring (step A) ---------------------------------------------------------------


def test_provider_errors_print_a_plain_message(data_dir, monkeypatch, capsys):
    from jarvis.llm.base import ProviderError

    def broken(name):
        raise ProviderError("GEMINI_API_KEY is not set. Run `jarvis key set`.")

    monkeypatch.setattr("jarvis.llm.get_provider", broken)
    assert cli.main(["chat", "When is the exam fee due?"]) == 1
    assert cli.main(["ask", "When is the exam fee due?"]) == 1
    out = capsys.readouterr()
    assert out.out.count("LLM provider error: GEMINI_API_KEY is not set") == 2
    assert "Traceback" not in out.out + out.err


def test_unknown_provider_setting_is_rejected(data_dir, monkeypatch):
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "gpt-9")
    with pytest.raises(ValueError, match="fake, gemini"):
        cli.main(["stats"])


def test_llm_check_with_fake_provider(data_dir, capsys):
    assert cli.main(["llm-check"]) == 0
    out = capsys.readouterr().out
    assert "provider=fake" in out and "tool call: ok" in out


def test_llm_check_reports_failure(data_dir, monkeypatch, capsys):
    from jarvis.llm.base import ProviderError

    def broken(name):
        raise ProviderError("Gemini rejected the request (401): check GEMINI_API_KEY in .env.")

    monkeypatch.setattr("jarvis.llm.get_provider", broken)
    assert cli.main(["llm-check"]) == 1
    assert "401" in capsys.readouterr().out


# ---- API key in the Keychain ---------------------------------------------------------------

FAKE_KEY = "AIzaFAKE-key_0123456789abcdefghijkl"


def test_key_set_reads_hidden_input_and_saves_to_keychain(data_dir, monkeypatch, capsys):
    from jarvis import keychain

    asked: list[str] = []
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": asked.append(prompt) or FAKE_KEY)
    assert cli.main(["key", "set"]) == 0
    assert keychain.default_store().get("GEMINI_API_KEY") == FAKE_KEY
    out = capsys.readouterr()
    assert asked and "Keychain" in out.out
    assert FAKE_KEY not in out.out + out.err


def test_key_set_from_piped_stdin(data_dir, monkeypatch):
    import io

    from jarvis import keychain

    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(FAKE_KEY + "\n"))
    assert cli.main(["key", "set"]) == 0
    assert keychain.default_store().get("GEMINI_API_KEY") == FAKE_KEY


def test_key_set_rejects_bad_input_without_echoing_it(data_dir, monkeypatch, capsys):
    from jarvis import keychain

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt="": "not a key 0123456789")
    assert cli.main(["key", "set"]) == 1
    assert keychain.default_store().get("GEMINI_API_KEY") is None
    out = capsys.readouterr()
    assert "0123456789" not in out.out + out.err


def test_key_status_and_clear(data_dir, capsys):
    from jarvis import keychain

    assert cli.main(["key", "status"]) == 0
    assert "not set" in capsys.readouterr().out
    keychain.default_store().set("GEMINI_API_KEY", FAKE_KEY)
    cli.main(["key", "status"])
    out = capsys.readouterr().out
    assert "Keychain" in out and FAKE_KEY not in out
    assert cli.main(["key", "clear"]) == 0
    assert keychain.default_store().get("GEMINI_API_KEY") is None
    assert "Removed" in capsys.readouterr().out
    assert cli.main(["key", "clear"]) == 0
    assert "nothing to remove" in capsys.readouterr().out


def test_llm_check_reports_where_the_key_came_from(data_dir, monkeypatch, capsys):
    from jarvis import keychain

    keychain.default_store().set("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "gemini")
    seen = {}

    def fake_chat(self, system, messages, tools=None):
        from jarvis.llm.base import LLMResponse, ToolCall

        seen["key"] = self._client.headers["x-goog-api-key"]
        if tools:
            return LLMResponse("", [ToolCall("1", "search_docs", {"query": "x"})])
        return LLMResponse("OK", [])

    monkeypatch.setattr("jarvis.llm.gemini.GeminiProvider.chat", fake_chat)
    assert cli.main(["llm-check"]) == 0
    out = capsys.readouterr().out
    assert "key_source='Keychain'" in out and FAKE_KEY not in out
    assert seen["key"] == FAKE_KEY


def test_key_left_in_dotenv_warns_and_is_ignored(data_dir, monkeypatch, tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text(f"GEMINI_API_KEY={FAKE_KEY}\n")
    monkeypatch.setattr("jarvis.config._dotenv_path", lambda: env)
    assert cli.main(["key", "status"]) == 0
    out = capsys.readouterr()
    assert "GEMINI_API_KEY in .env is ignored" in out.err and "jarvis key set" in out.err
    assert "not set" in out.out and FAKE_KEY not in out.out + out.err


# ---- step 1: modes in chat ------------------------------------------------------------------


def test_chat_shows_the_mode_on_every_reply(data_dir, monkeypatch, capsys):
    _tty(monkeypatch, None)
    cli.main(["ingest"])
    cli.main(["chat", "according to my notes, when is the exam fee due?"])
    cli.main(["chat", "What is recursion?"])
    cli.main(["chat", "what are my reminders?"])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[")]
    assert [ln.split("]")[0] + "]" for ln in lines[:3]] == ["[docs]", "[general]", "[personal]"]


def test_chat_mode_flag_accepts_docs_not_student(data_dir, capsys):
    cli.main(["ingest"])
    capsys.readouterr()
    assert cli.main(["chat", "--mode", "docs", "When is the exam fee due?"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("[docs] ") and "20 November 2026" in out and "Sources:" in out
    with pytest.raises(SystemExit):
        cli.main(["chat", "--mode", "student", "When is the exam fee due?"])


def test_chat_general_mode_is_labelled_even_with_the_offline_provider(data_dir, capsys):
    cli.main(["chat", "--mode", "general", "When is the exam fee due?"])
    out = capsys.readouterr().out
    assert out.startswith("[general] [General answer, not from your documents]")
    assert "Sources:" not in out


# ---- step D: memory commands ----------------------------------------------------------------


def _seed_memory(data_dir):
    from jarvis.clock import SystemClock
    from jarvis.memory import MemoryStore

    m = MemoryStore(data_dir / "memory.json", SystemClock())
    return m.add("note", "lab exam in room 204"), m.add("task", "finish DBMS record")


def test_memory_list_delete_clear(data_dir, monkeypatch, capsys):
    note, task = _seed_memory(data_dir)
    assert cli.main(["memory", "list"]) == 0
    out = capsys.readouterr().out
    assert note.id in out and task.id in out and "room 204" in out
    cli.main(["memory", "list", "--kind", "task"])
    assert "room 204" not in capsys.readouterr().out
    assert cli.main(["memory", "delete", note.id]) == 0
    assert cli.main(["memory", "delete", note.id]) == 1
    _tty(monkeypatch, "n")
    cli.main(["memory", "clear"])
    assert "finish DBMS record" in (data_dir / "memory.json").read_text()
    _tty(monkeypatch, "y")
    cli.main(["memory", "clear"])
    assert "finish DBMS record" not in (data_dir / "memory.json").read_text()


def test_memory_clear_without_tty_needs_yes(data_dir, monkeypatch, capsys):
    _seed_memory(data_dir)
    _tty(monkeypatch, None)
    assert cli.main(["memory", "clear"]) == 1
    assert cli.main(["memory", "clear", "--yes"]) == 0


def test_tasks_command(data_dir, capsys):
    _, task = _seed_memory(data_dir)
    cli.main(["tasks"])
    assert "finish DBMS record" in capsys.readouterr().out
    assert cli.main(["tasks", "--done", task.id]) == 0
    cli.main(["tasks"])
    assert "No open tasks" in capsys.readouterr().out


# ---- step 3: interactive chat and daily -----------------------------------------------------


def _session(monkeypatch, lines):
    """Feed lines to input(); records prompts. EOF after the last line."""
    prompts: list[str] = []
    feed = iter(lines)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)

    def fake_input(prompt=""):
        prompts.append(prompt)
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


def test_interactive_chat_loops_until_quit(data_dir, monkeypatch, capsys):
    cli.main(["ingest"])
    prompts = _session(monkeypatch, [
        "/docs When is the exam fee due?", "", "add a task: finish the DBMS record", "y",
        "what are my tasks", "quit", "never reached",
    ])  # fmt: skip
    assert cli.main(["chat"]) == 0
    out = capsys.readouterr().out
    assert "[docs]" in out and "[personal] Task added" in out
    assert "finish the DBMS record" in out.split("[personal] Your tasks:")[1]
    assert prompts.count("you> ") == 5 and any(p.startswith("Allow add_task") for p in prompts)


def test_interactive_chat_ends_on_eof_and_exit(data_dir, monkeypatch, capsys):
    _session(monkeypatch, ["hello"])
    assert cli.main(["chat"]) == 0
    _session(monkeypatch, ["exit"])
    assert cli.main(["chat"]) == 0


def test_slash_general_reasks_the_last_question_in_general_mode(data_dir, monkeypatch, capsys):
    _session(monkeypatch, ["When is the last date for the AICTE Pragati scholarship?",
                           "/general", "quit"])  # fmt: skip
    cli.main(["chat"])
    out = capsys.readouterr().out
    assert "[general] [General answer, not from your documents]" in out


def test_provider_error_in_the_loop_does_not_end_the_session(data_dir, monkeypatch, capsys):
    from jarvis.assistant import Assistant
    from jarvis.llm.base import ProviderError

    calls = []

    def flaky(self, question, mode=None):
        calls.append(question)
        raise ProviderError("Gemini error 503: overloaded")

    monkeypatch.setattr(Assistant, "ask", flaky)
    _session(monkeypatch, ["What is recursion?", "What is a monad?", "quit"])
    assert cli.main(["chat"]) == 0
    assert len(calls) == 2 and "overloaded" in capsys.readouterr().out


def test_daily_command(data_dir, capsys):
    from jarvis.clock import SystemClock
    from jarvis.memory import MemoryStore

    MemoryStore(data_dir / "memory.json", SystemClock()).add("task", "buy notebooks")
    assert cli.main(["daily"]) == 0
    out = capsys.readouterr().out
    assert "1 open task without a date" in out and "buy notebooks" in out


# ---- step V: voice commands -----------------------------------------------------------------


def test_voice_without_a_model_explains_setup_and_downloads_nothing(data_dir, capsys):
    assert cli.main(["voice"]) == 1
    out = capsys.readouterr().out
    assert "jarvis voice-setup" in out and "Traceback" not in out
    assert not (data_dir / "models").exists()


def test_voice_setup_asks_before_downloading(data_dir, monkeypatch, capsys):
    fetched = []
    monkeypatch.setattr("jarvis.voice.download_model",
                        lambda model, d: fetched.append(model) or d / model)  # fmt: skip
    prompts = _tty(monkeypatch, "n")
    assert cli.main(["voice-setup"]) == 0 and fetched == []
    assert "145 MB" in prompts[0] and "base.en" in prompts[0]
    _tty(monkeypatch, "y")
    assert cli.main(["voice-setup", "--model", "tiny.en"]) == 0 and fetched == ["tiny.en"]


def test_voice_setup_without_tty_needs_yes(data_dir, monkeypatch):
    monkeypatch.setattr("jarvis.voice.download_model", lambda model, d: d)
    _tty(monkeypatch, None)
    assert cli.main(["voice-setup"]) == 1
    assert cli.main(["voice-setup", "--yes"]) == 0


# ---- notes folder ---------------------------------------------------------------------------


def test_ingest_reads_the_configured_notes_folder(data_dir, tmp_path, monkeypatch, capsys):
    vault = tmp_path / "vault"
    (vault / ".obsidian").mkdir(parents=True)
    (vault / ".obsidian" / "app.md").write_text("# settings")
    (vault / "veritas.md").write_text("# Veritas\n\nThe warmup is 2000 steps.")
    monkeypatch.setenv("JARVIS_NOTES_DIR", str(vault))
    assert cli.main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert str(vault) in out and "veritas.md" in out and "app.md" not in out
    cli.main(["stats"])
    assert "veritas.md" in capsys.readouterr().out


def test_ingest_explains_a_missing_notes_folder(data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JARVIS_NOTES_DIR", str(tmp_path / "nope"))
    assert cli.main(["ingest"]) == 1
    out = capsys.readouterr().out
    assert "JARVIS_NOTES_DIR" in out and str(tmp_path / "nope") in out


def test_fetch_no_longer_takes_a_doc_type(data_dir):
    with pytest.raises(SystemExit):
        cli.main(["fetch", "https://example.org/x.html", "--doc-type", "circular"])


# ---- step 4: repeating reminders and snooze -------------------------------------------------


def _store(data_dir):
    from jarvis.clock import SystemClock
    from jarvis.tools.reminders import ReminderStore

    return ReminderStore(data_dir / "reminders.json", SystemClock())


def test_due_shows_the_repeat_and_stop_ends_a_series(data_dir, capsys):
    from datetime import timedelta

    from jarvis.clock import SystemClock

    store = _store(data_dir)
    r = store.add("stretch", (SystemClock().now() + timedelta(hours=1)).isoformat(),
                  repeat="weekdays")  # fmt: skip
    cli.main(["due", "--all"])
    assert "every weekday" in capsys.readouterr().out
    assert cli.main(["due", "--done", r.id]) == 0
    assert "next" in capsys.readouterr().out.lower()
    assert cli.main(["due", "--stop", r.id]) == 0
    assert store.list() == []


def test_snooze_command(data_dir, capsys):
    from datetime import timedelta

    from jarvis.clock import SystemClock

    store = _store(data_dir)
    r = store.add("call home", (SystemClock().now() + timedelta(minutes=1)).isoformat())
    assert cli.main(["snooze", "--id", r.id, "30", "minutes"]) == 0
    out = capsys.readouterr().out
    assert "Snoozed" in out and r.id in out
    assert store.list()[0].due_at > SystemClock().now() + timedelta(minutes=25)
    assert cli.main(["snooze", "10m"]) == 1  # nothing fired recently
    assert "nothing to snooze" in capsys.readouterr().out.lower()


def test_memory_dedupe_previews_and_needs_confirmation(data_dir, monkeypatch, capsys):
    import json as _json

    path = data_dir / "memory.json"
    entries = [
        {"id": "aaa111", "kind": "note", "text": "lab exam is in room 204",
         "created": "2026-11-15T10:00:00+05:30"},
        {"id": "bbb222", "kind": "note", "text": "The lab exam is in room 204.",
         "created": "2026-11-15T11:00:00+05:30"},
        {"id": "ccc333", "kind": "note", "text": "bus pass renews in December",
         "created": "2026-11-15T12:00:00+05:30"},
    ]  # fmt: skip
    path.write_text(_json.dumps({"entries": entries}))
    _tty(monkeypatch, None)
    assert cli.main(["memory", "dedupe"]) == 1  # no terminal, no --yes: refuses
    out = capsys.readouterr().out
    assert "keep aaa111" in out and "merge bbb222" in out and "ccc333" not in out
    assert len(_json.loads(path.read_text())["entries"]) == 3
    assert cli.main(["memory", "dedupe", "--yes"]) == 0
    assert "Merged 1" in capsys.readouterr().out
    assert [e["id"] for e in _json.loads(path.read_text())["entries"]] == ["aaa111", "ccc333"]
    assert cli.main(["memory", "dedupe"]) == 0
    assert "No duplicates" in capsys.readouterr().out
