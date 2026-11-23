"""`jarvis guide`: the get-started checklist only looks, names the fix, never shows a key."""

from pathlib import Path

from jarvis.config import Settings
from jarvis.guide import MISSING, OPTIONAL, READY, Probes, check_all, render


def probes(**over):
    base = dict(
        env_file=lambda: Path("/x/.env"), key_source=lambda n: "Keychain",
        which=lambda n: "/opt/homebrew/bin/llama-server",
        server_status=lambda: {"running": True, "key_required": True, "url": "http://127.0.0.1:8080"},
        index=lambda: (16, {"a.md", "b.md"}), notes_files=lambda: ["a.md", "b.md"],
        module=lambda n: True, input_monitoring=lambda: True, kokoro_ready=lambda: None,
    )  # fmt: skip
    base.update(over)
    return Probes(**base)


def settings(tmp_path, monkeypatch, **env):
    notes = tmp_path / "notes"
    notes.mkdir(exist_ok=True)
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_NOTES_DIR", str(notes))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = Settings.from_env()
    gguf = s.data_dir / "models/llm/Qwen3.5-4B-Q4_K_M.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"GGUF")
    whisper = s.models_dir / f"faster-whisper-{s.whisper_model}" / "model.bin"
    whisper.parent.mkdir(parents=True, exist_ok=True)
    whisper.write_bytes(b"x")
    return s


def by_name(steps):
    return {s.name: s for s in steps}


def test_everything_ready(tmp_path, monkeypatch):
    s = settings(tmp_path, monkeypatch, JARVIS_DOCS_PROVIDER="auto")
    steps = check_all(s, probes())
    assert all(st.status == READY for st in steps), [st for st in steps if st.status != READY]
    assert "All set" in render(steps)


def test_missing_pieces_name_their_fix(tmp_path, monkeypatch):
    s = settings(tmp_path, monkeypatch, JARVIS_DOCS_PROVIDER="auto", JARVIS_VOICE_ENGINE="kokoro")
    steps = by_name(check_all(s, probes(
        server_status=lambda: {"running": False},
        index=lambda: (16, {"a.md"}),  # b.md is new
        kokoro_ready=lambda: "kokoro-onnx not installed",
        input_monitoring=lambda: False,
    )))  # fmt: skip
    assert (
        steps["Local model"].status == MISSING and steps["Local model"].fix == "jarvis local start"
    )
    assert steps["Notes"].status == MISSING and "1 new" in steps["Notes"].detail
    assert steps["Notes"].fix == "jarvis ingest"
    assert steps["Spoken voice"].fix == "jarvis voice-setup --kokoro"
    assert steps["Companion"].status == OPTIONAL and "Input Monitoring" in steps["Companion"].fix
    out = render(list(steps.values()))
    assert "Next: jarvis local start" in out and "✗" in out


def test_a_server_without_a_key_is_flagged(tmp_path, monkeypatch):
    s = settings(tmp_path, monkeypatch, JARVIS_DOCS_PROVIDER="auto")
    step = by_name(check_all(s, probes(server_status=lambda: {"running": True,
                                                              "key_required": False})))  # fmt: skip
    assert step["Local model"].status == MISSING and "WITHOUT a key" in step["Local model"].detail


def test_gemini_key_is_optional_when_notes_stay_local_and_never_shown(tmp_path, monkeypatch):
    s = settings(tmp_path, monkeypatch, JARVIS_DOCS_PROVIDER="auto", JARVIS_LLM_PROVIDER="gemini")
    step = by_name(check_all(s, probes(key_source=lambda n: None)))["Gemini key"]
    assert step.status == OPTIONAL and step.fix == "jarvis key set"
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySECRETSECRETSECRETSECRET1234")
    from jarvis.guide import real_probes

    out = render(check_all(s, probes(key_source=real_probes(s).key_source)))
    assert "AIzaSy" not in out and "set (environment)" in out


def test_no_notes_folder_content(tmp_path, monkeypatch):
    s = settings(tmp_path, monkeypatch)
    step = by_name(check_all(s, probes(notes_files=lambda: [], index=lambda: (0, set()))))["Notes"]
    assert step.status == MISSING and "jarvis ingest" in step.fix


def test_bare_jarvis_shows_the_guide(monkeypatch, capsys):
    from jarvis import cli, guide

    monkeypatch.setattr(guide, "real_probes", lambda s: probes())
    assert cli.main([]) == 0
    assert capsys.readouterr().out.startswith("Jarvis: get started")
