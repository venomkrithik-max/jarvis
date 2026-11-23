"""`jarvis guide`: a short "get started" checklist that shows what's ready and what's missing.

Each step checks one thing and, if it isn't ready, names the one command that fixes it. The
checks only *look*: nothing is downloaded, started, asked for or sent. Keys are reported as
"set" or "not set", never shown. macOS permissions are read with the non-prompting check.

Steps: settings file, Gemini key (optional when docs stay local), local model (file, runtime,
server with its key), notes (folder, indexed, anything new to ingest), private-notes mode,
speech-to-text, spoken voice, companion (PyObjC, Input Monitoring).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

READY, MISSING, OPTIONAL = "ready", "missing", "optional"
MARK = {READY: "✓", MISSING: "✗", OPTIONAL: "·"}


@dataclass(frozen=True)
class Step:
    name: str
    status: str  # ready | missing | optional
    detail: str
    fix: str = ""  # the command (or setting) that fixes it


@dataclass
class Probes:
    """Everything a check needs to look at, injectable for tests."""

    env_file: Callable[[], Path | None]
    key_source: Callable[[str], str | None]  # "Keychain" / "environment" / None (never the key)
    which: Callable[[str], str | None]
    server_status: Callable[[], dict]  # LocalServer.status()
    index: Callable[[], tuple[int, set[str]]]  # (chunks, indexed sources)
    notes_files: Callable[[], list[str]]  # files ingest would index
    module: Callable[[str], bool]  # importable?
    input_monitoring: Callable[[], bool | None]  # None: can't tell (no PyObjC)
    kokoro_ready: Callable[[], str | None]  # None if ready, else why not


def check_all(settings, p: Probes) -> list[Step]:
    steps: list[Step] = []
    add = steps.append

    env = p.env_file()
    add(Step("Settings file", READY if env else OPTIONAL,
             f"{env}" if env else "no .env yet (defaults are used)",
             "" if env else "cp .env.example .env"))  # fmt: skip

    source = p.key_source("GEMINI_API_KEY")
    needs_gemini = settings.llm_provider == "gemini"
    if source:
        add(Step("Gemini key", READY, f"set ({source})"))
    else:
        add(Step("Gemini key", MISSING if needs_gemini and settings.docs_provider == "gemini"
                 else OPTIONAL, "not set" + ("" if needs_gemini else " (Gemini isn't used)"),
                 "jarvis key set"))  # fmt: skip

    from jarvis.localserver import DEFAULT_GGUF

    gguf = settings.data_dir / DEFAULT_GGUF
    wants_local = "local" in (settings.general_provider, settings.llm_provider) or (
        settings.docs_provider in ("auto", "local")
    )
    if not gguf.is_file():
        add(Step("Local model", MISSING if wants_local else OPTIONAL,
                 f"no model file at {gguf}", "see README: Local model (llama.cpp)"))  # fmt: skip
    elif not p.which("llama-server"):
        add(Step("Local model", MISSING, "llama.cpp isn't installed", "brew install llama.cpp"))
    else:
        st = p.server_status()
        if st.get("running") and st.get("key_required"):
            add(Step("Local model", READY, f"running at {st.get('url')}, key required"))
        elif st.get("running"):
            add(Step("Local model", MISSING, "running WITHOUT a key",
                     "jarvis local stop && jarvis local start"))  # fmt: skip
        else:
            add(Step("Local model", MISSING if wants_local else OPTIONAL,
                     "model downloaded, server not running", "jarvis local start"))  # fmt: skip

    files = p.notes_files()
    chunks, indexed = p.index()
    new = [f for f in files if f not in indexed]
    if not settings.notes_dir.is_dir() or not files:
        fix = f"put .md/.txt/.pdf files in {settings.notes_dir}, then jarvis ingest"
        add(Step("Notes", MISSING, f"no notes in {settings.notes_dir}", fix))
    elif not chunks or new:
        what = f"{len(new)} new or unindexed file(s)" if chunks else "nothing indexed yet"
        add(Step("Notes", MISSING, f"{len(files)} file(s); {what}", "jarvis ingest"))
    else:
        add(Step("Notes", READY, f"{len(files)} file(s), {chunks} chunks indexed"))

    if settings.docs_provider in ("auto", "local"):
        mode = f"JARVIS_DOCS_PROVIDER={settings.docs_provider}"
        add(Step("Private notes", READY, f"{mode}: private notes stay on this Mac"))
    else:
        add(Step("Private notes", OPTIONAL, "docs answers may send passages to Gemini",
                 "JARVIS_DOCS_PROVIDER=auto in .env"))  # fmt: skip

    from jarvis.voice import model_path

    whisper = model_path(settings.whisper_model, settings.models_dir) / "model.bin"
    if not p.module("faster_whisper"):
        add(Step("Speech-to-text", OPTIONAL, "voice packages not installed",
                 "pip install -e '.[voice]'"))  # fmt: skip
    elif not whisper.is_file():
        add(Step("Speech-to-text", OPTIONAL, f"{settings.whisper_model} model not downloaded",
                 "jarvis voice-setup"))  # fmt: skip
    else:
        add(Step("Speech-to-text", READY, f"{settings.whisper_model}, on the CPU"))

    if settings.voice_engine == "kokoro":
        why = p.kokoro_ready()
        add(Step("Spoken voice", READY if why is None else MISSING,
                 f"Kokoro {settings.kokoro_voice}" if why is None
                 else f"Kokoro not ready ({why}); the macOS voice is used",
                 "" if why is None else "jarvis voice-setup --kokoro"))  # fmt: skip
    else:
        add(Step("Spoken voice", READY, f"macOS voice {settings.voice or 'default'}"))

    if not p.module("Quartz"):
        add(Step("Companion", OPTIONAL, "PyObjC not installed", "pip install -e '.[companion]'"))
    else:
        im = p.input_monitoring()
        add(Step("Companion", READY if im else OPTIONAL,
                 "Input Monitoring allowed" if im else "Input Monitoring not allowed yet",
                 "" if im else "System Settings > Privacy & Security > Input Monitoring > "
                 "your terminal app; then jarvis companion"))  # fmt: skip
    return steps


def render(steps: list[Step]) -> str:
    needed = [s for s in steps if s.status != OPTIONAL]
    ready = sum(s.status == READY for s in needed)
    lines = [f"Jarvis: get started ({ready} of {len(needed)} required steps ready)", ""]
    for i, s in enumerate(steps, 1):
        lines.append(f" {i}. {MARK[s.status]} {s.name}: {s.detail}")
        if s.fix and s.status != READY:
            lines.append(f"      -> {s.fix}")
    todo = [s for s in steps if s.status == MISSING]
    lines.append("")
    lines.append("Next: " + todo[0].fix if todo else "All set. Try: jarvis chat")
    lines.append("(✓ ready  ✗ missing  · optional)")
    return "\n".join(lines)


def real_probes(settings) -> Probes:
    import importlib.util

    def key_source(name: str) -> str | None:
        from jarvis import keychain

        return keychain.resolve_secret(name)[1]

    def server_status() -> dict:
        import os

        from jarvis import keychain
        from jarvis.llm.local import DEFAULT_URL
        from jarvis.localserver import DEFAULT_GGUF, LocalServer

        try:
            server = LocalServer(
                model=settings.data_dir / DEFAULT_GGUF,
                url=os.environ.get("JARVIS_LOCAL_URL", "") or DEFAULT_URL,
                data_dir=settings.data_dir,
                store=keychain.default_store(),
            )
            return server.status()
        except Exception:
            return {"running": False}

    def index() -> tuple[int, set[str]]:
        from jarvis.cli import _store

        try:
            store = _store(settings)
            return store.count(), set(store.source_hashes())
        except Exception:
            return 0, set()

    def notes_files() -> list[str]:
        from jarvis.ingest.pipeline import discover

        root = settings.notes_dir
        if not root.is_dir():
            return []
        return [p.relative_to(root).as_posix() for p in discover(root)]

    def input_monitoring() -> bool | None:
        try:
            import Quartz
        except ImportError:
            return None
        return bool(Quartz.CGPreflightListenEventAccess())  # never prompts

    def kokoro_ready() -> str | None:
        from jarvis import tts

        try:
            tts.check_files(tts.kokoro_dir(settings.models_dir))
        except tts.TTSUnavailable as exc:
            return str(exc).split(" (")[0]
        return None if importlib.util.find_spec("kokoro_onnx") else "kokoro-onnx not installed"

    from jarvis.config import _dotenv_path

    return Probes(
        env_file=_dotenv_path, key_source=key_source, which=shutil.which,
        server_status=server_status, index=index, notes_files=notes_files,
        module=lambda name: importlib.util.find_spec(name) is not None,
        input_monitoring=input_monitoring, kokoro_ready=kokoro_ready,
    )  # fmt: skip
