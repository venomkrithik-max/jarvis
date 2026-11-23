"""Command line: `jarvis chat | daily | tasks | memory | due | ingest | ask | fetch | stats |
llm-check | key`."""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

from jarvis.clock import SystemClock
from jarvis.config import Settings
from jarvis.llm.base import ProviderError


def _store(settings: Settings):
    from jarvis.rag.embeddings import get_embedder
    from jarvis.rag.store import VectorStore

    return VectorStore(settings.chroma_dir, get_embedder(settings.embedder), settings.collection)


def cmd_ingest(args, settings: Settings) -> int:
    from jarvis.ingest.pipeline import ingest_dir

    notes = settings.notes_dir
    if not notes.is_dir():
        print(f"Notes folder {notes} does not exist. Create it and put your .md/.txt/.html/.pdf "
              "files there, or point JARVIS_NOTES_DIR at an existing folder.")  # fmt: skip
        return 1
    store = _store(settings)
    if args.reset:
        store.reset()
    print(f"Indexing {notes}")
    s = ingest_dir(notes, store, settings.chunk_size, settings.chunk_overlap,
                   prune=not args.no_prune)  # fmt: skip
    for label, names in (("added", s.added), ("updated", s.updated), ("removed", s.removed)):
        for name in names:
            print(f"  {label:<7} {name}")
    print(
        f"added={len(s.added)} updated={len(s.updated)} unchanged={len(s.unchanged)} "
        f"removed={len(s.removed)} failed={len(s.failed)} chunks_written={s.chunks_written}"
    )
    print(f"collection now holds {store.count()} chunks")
    for rel, err in s.failed.items():
        print(f"  FAILED {rel}: {err}")
    return 1 if s.failed else 0


def cmd_ask(args, settings: Settings) -> int:
    from jarvis.llm import get_provider
    from jarvis.rag.answer import answer_question

    store = _store(settings)
    if (gate := _docs_gate(settings, store, SystemClock())) is not None:
        return _ask_gated(args, gate, settings)
    ans = answer_question(
        args.question,
        store,
        get_provider(settings.llm_provider),
        k=args.k,
        max_distance=settings.max_distance,
    )
    print(ans.text)
    if ans.citations:
        print("\nSources:")
        for c in ans.citations:
            print("  " + c.label())
    if args.debug:
        print("\nRetrieved:")
        for h in ans.hits:
            print(f"  d={h.distance:.3f}  {h.id}")
    return 0


def _ask_gated(args, gate, settings: Settings) -> int:
    """`jarvis ask` with JARVIS_DOCS_PROVIDER=local|auto: private passages stay on this Mac."""
    from jarvis.llm import get_provider
    from jarvis.prompts import LOCAL_LABEL, NOT_FOUND
    from jarvis.rag.privacy import answer_from_hits

    gate.k = args.k
    hits = gate.retrieve(args.question)
    if not hits:
        print(NOT_FOUND)
        return 0
    if gate.must_stay_local(hits):
        res = gate.answer_locally(args.question, hits)
        label = LOCAL_LABEL + " " if res.stop_reason != "not_found" else ""
    else:
        res = answer_from_hits(args.question, hits, get_provider(settings.llm_provider),
                               gate.clock)  # fmt: skip
        label = ""
    print(label + res.text)
    if res.citations:
        print("\nSources:")
        for c in res.citations:
            print("  " + c.label())
    if args.debug:
        print("\nRetrieved:")
        for h in hits:
            public = "public" if gate.privacy.is_public(h) else "private"
            print(f"  d={h.distance:.3f}  {public:7}  {h.id}")
    return 0


def cmd_fetch(args, settings: Settings) -> int:
    import httpx

    from jarvis.ingest.fetch import FetchRefusedError, fetch_to_notes

    try:
        path = fetch_to_notes(args.url, settings.notes_dir, title=args.title)
    except FetchRefusedError as exc:
        print(f"Refused: {exc}")
        return 2
    except httpx.HTTPError as exc:
        print(f"Fetch failed: {exc}")
        return 1
    print(f"Saved {path} (run `jarvis ingest` next)")
    return 0


def _cli_confirm(auto_yes: bool):
    def confirm(call, verdict) -> bool:
        if auto_yes:
            return True
        if not sys.stdin.isatty():
            print(f"(skipped {call.name}: needs confirmation; rerun with --yes)")
            return False
        try:
            reply = input(f"Allow {call.name}({json.dumps(call.arguments)})? [y/N] ")
        except (EOFError, KeyboardInterrupt):  # Ctrl-D / Ctrl-C at the prompt means no
            print()
            return False
        return reply.strip().lower() in {"y", "yes"}

    return confirm


def build_assistant(settings: Settings, confirm):
    from jarvis.assistant import Assistant
    from jarvis.llm import get_provider
    from jarvis.personal import PersonalAssistant
    from jarvis.router import llm_classifier
    from jarvis.tools import create_tools
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    llm = get_provider(settings.llm_provider)
    store = _store(settings)
    gate = _docs_gate(settings, store, clock)
    tools = create_tools(
        store, clock, reminders_path=settings.reminders_path,
        max_distance=settings.max_distance, allow=gate.allow() if gate else None,
    )  # fmt: skip
    personal = PersonalAssistant(
        ReminderStore(settings.reminders_path, clock), settings.memory_path, clock
    )
    general = settings.general_provider
    general_llm = get_provider(general) if general and general != settings.llm_provider else None
    classifier = llm_classifier(llm) if settings.llm_provider != "fake" else None
    if gate is not None and general == "local":  # keep even the question text on this Mac
        classifier = llm_classifier(general_llm or llm)
    subjects = None
    if gate is not None:  # private notes stay local, so naming a subject may route to docs
        from jarvis.rag.subjects import NoteSubjects

        subjects = NoteSubjects.from_chunks(store.all_chunks()).match
    return Assistant(llm, tools, personal, clock, confirm=confirm, general_llm=general_llm,
                     classifier=classifier, max_turns=settings.max_turns,
                     docs_gate=gate, subjects=subjects)  # fmt: skip


def _docs_gate(settings: Settings, store, clock):
    """JARVIS_DOCS_PROVIDER=local|auto: retrieval and the private/public check (rag/privacy.py)."""
    if settings.docs_provider == "gemini":
        return None
    from jarvis.llm import get_provider
    from jarvis.rag.privacy import DocsGate, NotePrivacy

    local = get_provider("local") if settings.llm_provider != "fake" else get_provider("fake")
    return DocsGate(settings.docs_provider, store, NotePrivacy(settings.notes_dir), local, clock,
                    max_distance=settings.max_distance, ctx=settings.local_ctx)  # fmt: skip


def format_reply(reply, trace: bool = False) -> str:
    from jarvis.textfmt import plain_text

    lines = [f"{reply.label} {plain_text(reply.text)}"]  # label after: a bullet stays a bullet
    shown = reply.citations or (
        reply.sources if reply.stop_reason in ("unverified", "unsure") else []
    )
    if shown:
        lines.append("\nSources:" if reply.citations else "\nRetrieved (unverified):")
        lines += ["  " + c.label() for c in shown]
    if trace:
        lines.append(f"\nRoute: {reply.route.mode} via {reply.route.stage} ({reply.route.reason}); "
                     f"stop={reply.stop_reason}")  # fmt: skip
        if getattr(reply, "detail", ""):
            lines.append(f"Docs: {reply.detail}")
        for t in reply.trace:
            lines.append(f"  -> {t.name}({json.dumps(t.arguments)})  [{t.decision}] {t.outcome}")
    return "\n".join(lines)


def print_reply(reply, trace: bool = False) -> None:
    print(format_reply(reply, trace))


CHAT_HELP = """Type a question. Commands:
  /docs <text>      search your notes for <text> (cited); /docs alone re-asks the last question
  /general <text>   ask <text> as a general answer (not from your notes); /general alone re-asks
  /new              forget this conversation (follow-ups start fresh)
  /help             this help
  quit              leave (also: exit, q, Ctrl-D)"""
QUIT_WORDS = {"quit", "exit", "q", "bye jarvis"}


def show_error(exc: BaseException, data_dir=None, where: str = "") -> None:
    """One plain line on screen; the full error in data/errors.log."""
    from jarvis.errors import explain, log_error

    logged = log_error(data_dir, exc, where) if data_dir is not None else None
    print(f"Error: {explain(exc)}" + (f"  (details: {logged})" if logged else ""))


def chat_loop(assistant, trace: bool = False, data_dir=None) -> int:
    from jarvis.router import Mode

    print("Jarvis: ask me anything. Type /help for commands, quit to leave.")
    last = ""
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.lower() in QUIT_WORDS:
            return 0
        if line == "/help":
            print(CHAT_HELP)
            continue
        if line == "/new":
            assistant.clear_history()
            last = ""
            print("Started a new conversation.")
            continue
        mode = None
        for command, forced in (("/general", Mode.GENERAL), ("/docs", Mode.DOCS)):
            if line == command or line.startswith(command + " "):
                line, mode = (line[len(command) :].strip() or last), forced
                break
        if mode is not None and not line:
            print("Nothing to re-ask yet.")
            continue
        try:
            print_reply(assistant.ask(line, mode=mode), trace=trace)
        except ProviderError as exc:  # keep the session alive
            show_error(exc, data_dir, "chat")
        last = line
        print()


def show_morning_summary(settings: Settings) -> str | None:
    """`jarvis daily` before the first chat of the day (local, no LLM)."""
    from jarvis.morning import morning_summary
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    text = morning_summary(
        _memory(settings), ReminderStore(settings.reminders_path, clock), clock,
        settings.state_path, enabled=settings.morning_summary,
    )  # fmt: skip
    if text:
        print(text + "\n")
    return text


def cmd_chat(args, settings: Settings) -> int:
    from jarvis.router import Mode

    assistant = build_assistant(settings, _cli_confirm(args.yes))
    show_morning_summary(settings)
    if not args.question:
        return chat_loop(assistant, trace=args.trace, data_dir=settings.data_dir)
    mode = Mode(args.mode) if args.mode else None
    print_reply(assistant.ask(args.question, mode=mode), trace=args.trace)
    return 0


def cmd_explain(args, settings: Settings) -> int:
    """Short exam-style steps: your notes first (cited), then the local model. Never Gemini."""
    from jarvis.router import Mode

    assistant = build_assistant(settings, _cli_confirm(False))
    print_reply(assistant.ask(" ".join(args.topic), mode=Mode.EXPLAIN), trace=args.trace)
    return 0


def cmd_voice(args, settings: Settings) -> int:
    from jarvis.voice import (
        RenderedSpeaker,
        SaySpeaker,
        SoundDeviceRecorder,
        VoiceSession,
        VoiceSetupError,
        WhisperTranscriber,
    )

    try:
        transcriber = WhisperTranscriber(
            settings.whisper_model, settings.models_dir, vocab=settings.voice_vocab
        )
        engine, render = _speech(settings)
        speaker = SaySpeaker(_voice(settings)) if engine == "macos" else RenderedSpeaker(render)
        session = VoiceSession(SoundDeviceRecorder(), transcriber, speaker)
        session.assistant = build_assistant(settings, session.confirm)
        show_morning_summary(settings)
        session.run()
    except VoiceSetupError as exc:
        print(exc)
        return 1
    return 0


def cmd_companion(args, settings: Settings) -> int:
    """Push-to-talk from anywhere (hold Ctrl+Alt), an orb, and a typed box (tap Option+Command)."""
    if sys.platform != "darwin":
        print("jarvis companion runs on macOS only.")
        return 1
    try:
        from jarvis.companion import macos
    except ImportError:
        print("The companion needs PyObjC: pip install -e '.[companion]'")
        return 1
    from jarvis.companion.audio import StreamRecorder, WavSpeaker
    from jarvis.companion.engine import Engine
    from jarvis.companion.state import OrbModel
    from jarvis.errors import explain
    from jarvis.voice import VoiceSetupError, WhisperTranscriber, describe, speakable

    if not macos.listen_access(request=True):
        print(
            "Jarvis needs Input Monitoring to hear Ctrl+Alt from any app.\n"
            "  1. System Settings > Privacy & Security > Input Monitoring: turn on the app you\n"
            "     run Jarvis from (Terminal, iTerm or VS Code). macOS may have just added it.\n"
            "  2. Quit and reopen that app, then run `jarvis companion` again.\n"
            'The listener is listen-only: it sees modifier keys and "a key was pressed", never '
            "what you type."
        )
        return 1
    try:
        transcriber = WhisperTranscriber(settings.whisper_model, settings.models_dir,
                                         vocab=settings.voice_vocab)  # fmt: skip
    except VoiceSetupError as exc:
        print(exc)
        return 1
    holder: dict = {}

    def confirm(call, verdict) -> bool:  # a dialog, answered on screen
        return holder["controller"].confirm(f"Save {describe(call)}?")

    orb = OrbModel()
    engine = Engine(
        orb=orb, recorder=StreamRecorder(), transcriber=transcriber,
        assistant=build_assistant(settings, confirm),
        speaker=None if args.no_speak else WavSpeaker(render=_speech(settings)[1]),
        render=lambda reply: format_reply(reply, args.trace), speakable=speakable,
        explain=explain,
        visualize=_visualizer(settings) if settings.visuals else None,
        show_visual=lambda v: holder["controller"].showVisual(v),
    )  # fmt: skip
    controller = macos.make_controller(engine, orb, settings.orb_size)
    holder["controller"] = controller
    if settings.screen_explain:  # opt-in; still asks before anything is sent
        from jarvis.llm.local import LocalProvider
        from jarvis.screen import explain_screen

        vision = LocalProvider.from_env()
        controller.on_screen = lambda: engine.run_screen(lambda: explain_screen(
            enabled=True, vision=vision, confirm=controller.confirm_image))  # fmt: skip
    show_morning_summary(settings)
    print("Jarvis companion is running. Hold Ctrl+Alt to talk, tap Option+Command to type, Esc "
          "stops speech. Ctrl-C here to quit.\nThe first time you talk, macOS asks for the "
          "Microphone for this app.")  # fmt: skip
    try:
        macos.run_controller(controller)
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


def _speech(settings: Settings):
    """(engine used, render): JARVIS_VOICE_ENGINE, with Kokoro falling back to macOS."""
    from jarvis import tts

    return tts.choose(settings.voice_engine, settings.models_dir, macos_voice=_voice(settings),
                      kokoro_voice=settings.kokoro_voice)  # fmt: skip


def _voice(settings: Settings) -> str | None:
    """JARVIS_VOICE checked against the installed macOS voices (unknown -> macOS default)."""
    from jarvis import voices

    name, warning = voices.resolve(settings.voice, voices.installed())
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    return name


def cmd_voices(args, settings: Settings) -> int:
    from jarvis import voices

    found = voices.installed(args.lang)
    if not found:
        print("No voices found (is `say` available?).")
        return 1
    current, warning = voices.resolve(settings.voice, found)
    if args.compare:
        return _compare_voices(settings, args.compare)
    print(f"{'Voice':<12} {'Locale':<7} {'Quality':<10} Full name")
    for v in found:
        mark = "  <- JARVIS_VOICE" if v.name == current else ""
        print(f"{v.name:<12} {v.locale:<7} {v.quality:<10} {v.full_name}{mark}")
    best = {v.quality for v in found}
    if not best & {"Premium", "Enhanced"}:
        print("\nNo Enhanced or Premium voices are installed. Add them (free, from Apple) in "
              "System Settings > Accessibility > Spoken Content > System voice > Manage "
              "Voices.")  # fmt: skip
    if warning:
        print(f"\nwarning: {warning}")
    return 0


def _compare_voices(settings: Settings, text: str) -> int:
    """Speak the same sentence with the macOS voice, then Kokoro (both local)."""
    from jarvis import tts

    mac = _voice(settings)
    print(f"1/2 macOS voice: {mac or 'system default'}")
    tts.play(*tts.macos_render(mac)(text))
    try:
        kokoro = tts.KokoroVoice(settings.models_dir, settings.kokoro_voice)
    except tts.TTSUnavailable as exc:
        print(f"2/2 Kokoro isn't available: {exc}")
        return 1
    print(f"2/2 Kokoro: {settings.kokoro_voice}")
    tts.play(*kokoro.render(text))
    return 0


def _visualizer(settings: Settings):
    """(question, reply) -> Visual or None: cited notes, the reply's numbers, your to-dos."""
    from jarvis.tools.reminders import ReminderStore
    from jarvis.visuals import visual_for

    def visualize(question, reply):
        tasks = [e for e in _memory(settings).list() if e.kind == "task"]
        reminders = ReminderStore(settings.reminders_path, SystemClock()).list()
        return visual_for(question, reply, settings.notes_dir, tasks, reminders)

    return visualize


def cmd_show(args, settings: Settings) -> int:
    """Draw a chart, timeline or to-do list to a PNG (local; nothing is opened or sent)."""
    try:
        from jarvis.companion.visual_view import render_png
    except ImportError:
        print("Drawing needs PyObjC: pip install -e '.[companion]'")
        return 1
    from jarvis.tools.reminders import ReminderStore
    from jarvis.visuals import chart_from_text, timeline_from_text, todo_list

    visual = None
    if args.kind == "tasks":
        tasks = [e for e in _memory(settings).list() if e.kind == "task"]
        visual = todo_list(tasks, ReminderStore(settings.reminders_path, SystemClock()).list())
    else:
        if not args.source:
            print(f"jarvis show {args.kind} needs a note (path in your notes folder) or text.")
            return 2
        source = " ".join(args.source)
        path = (settings.notes_dir / source).resolve()
        inside = path.is_relative_to(settings.notes_dir.resolve()) and path.is_file()
        text = path.read_text(errors="replace") if inside else "\n".join(args.source)
        title = path.stem.replace("-", " ") if inside else args.kind.title()
        visual = (timeline_from_text(text, title) if args.kind == "timeline"
                  else chart_from_text(text, title))  # fmt: skip
    if visual is None:
        print("No open tasks or reminders to show." if args.kind == "tasks"
              else f"Nothing to draw as a {args.kind} there.")  # fmt: skip
        return 1
    out = Path(args.out) if args.out else settings.data_dir / "visuals" / f"{args.kind}.png"
    print(f"Saved {render_png(visual, out)}")
    return 0


def cmd_screen_explain(args, settings: Settings) -> int:
    """Opt-in: one screenshot after a short delay, previewed and confirmed, local model only."""
    from jarvis.screen import OFF, explain_screen

    if not settings.screen_explain:
        print(OFF)
        return 1
    from jarvis.llm.local import LocalProvider

    def confirm(png: bytes) -> bool:
        try:
            from jarvis.companion.macos import ask_image
        except ImportError:  # no PyObjC: no preview, so describe it and ask in the terminal
            reply = input(f"A screenshot ({len(png) // 1024} KB) was taken. Send it to the local "
                          "model? [y/N] ")  # fmt: skip
            return reply.strip().lower() in ("y", "yes")
        return ask_image(png)

    def capture() -> bytes:
        from jarvis.screen import capture_png

        if args.delay:
            print(f"Capturing the main display in {args.delay} s; switch to what you want "
                  "explained...")  # fmt: skip
            time.sleep(args.delay)
        return capture_png()

    result = explain_screen(enabled=True, vision=LocalProvider.from_env(), capture=capture,
                            confirm=confirm)  # fmt: skip
    print(result.text)
    return 0 if result.sent or "discarded" in result.text else 1


def cmd_voice_setup(args, settings: Settings) -> int:
    from jarvis import voice

    if args.kokoro:
        return _kokoro_setup(args, settings)

    model = args.model or settings.whisper_model
    size = voice.MODEL_SIZES_MB.get(model, "?")
    target = voice.model_path(model, settings.models_dir)
    if (target / "model.bin").exists():
        print(f"Speech model {model} is already at {target}.")
        return 0
    answer = _yes_no(
        f"Download the faster-whisper speech model {model} (about {size} MB, from Hugging Face "
        f"Systran/faster-whisper-{model}) into {target}? [y/N] ", args.yes,
    )  # fmt: skip
    if answer is None:
        print("Refusing to download without confirmation; rerun with --yes.")
        return 1
    if not answer:
        print("Nothing downloaded.")
        return 0
    path = voice.download_model(model, settings.models_dir)
    print(f"Saved to {path}. Now run: jarvis voice")
    return 0


def _kokoro_setup(args, settings: Settings) -> int:
    from jarvis import tts

    folder = tts.kokoro_dir(settings.models_dir)
    try:
        tts.check_files(folder)
        print(f"Kokoro is already in {folder} (checksums match).")
        return 0
    except tts.TTSUnavailable:
        pass
    answer = _yes_no(
        f"Download the Kokoro voice ({tts.KOKORO_MB} MB: int8 model + voices, from GitHub "
        f"thewh1teagle/kokoro-onnx, model-files-v1.0) into {folder}? [y/N] ", args.yes,
    )  # fmt: skip
    if answer is None:
        print("Refusing to download without confirmation; rerun with --yes.")
        return 1
    if not answer:
        print("Nothing downloaded.")
        return 0
    try:
        tts.download_kokoro(settings.models_dir)
    except (tts.TTSUnavailable, OSError, subprocess.SubprocessError) as exc:
        print(f"Kokoro download failed: {exc}")
        return 1
    print(f"Saved to {folder} (checksums verified). Set JARVIS_VOICE_ENGINE=kokoro in .env.")
    return 0


def cmd_daily(args, settings: Settings) -> int:
    from jarvis.daily import daily_summary
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    print(daily_summary(_memory(settings), ReminderStore(settings.reminders_path, clock), clock))
    return 0


def cmd_due(args, settings: Settings) -> int:
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    store = ReminderStore(settings.reminders_path, clock)
    if args.stop:
        ok = store.stop(args.stop)
        print(f"Reminder {args.stop} stopped." if ok else f"No open reminder {args.stop}.")
        return 0 if ok else 1
    if args.done:
        before = store.get(args.done)
        ok = store.mark_done(args.done)
        if not ok:
            print(f"No open reminder {args.done}.")
            return 1
        if before and before.repeat:
            nxt = store.get(args.done)
            print(f"Ticked off this time. It repeats {before.repeat_label}; next "
                  f"{nxt.due_at:%a %d %b %H:%M}. Use --stop to end it.")  # fmt: skip
        else:
            print(f"Reminder {args.done} marked done.")
        return 0
    items = store.list() if args.all else store.due(timedelta(days=args.within))
    if not items:
        print("Nothing due." if not args.all else "No open reminders.")
        return 0
    now = clock.now()
    for r in items:
        delta = r.due_at - now
        if delta.total_seconds() < 0:
            when = "OVERDUE"
        elif delta.days == 0:
            when = "due today" if r.due_at.date() == now.date() else "in <1 day"
        else:
            when = f"in {delta.days} days"
        src = f"  [{r.source}]" if r.source else ""
        rep = f"  ({r.repeat_label})" if r.repeat else ""
        print(f"{r.id}  {r.due_at:%Y-%m-%d %H:%M}  {when:<10}  {r.text}{rep}{src}")
    return 0


def cmd_snooze(args, settings: Settings) -> int:
    from jarvis.snooze import parse_snooze
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    store = ReminderStore(settings.reminders_path, clock)
    target = store.get(args.id) if args.id else store.last_fired()
    if target is None:
        nothing = "Nothing to snooze: no reminder went off in the last 2 hours. Use --id ID."
        print(f"No open reminder {args.id}." if args.id else nothing)
        return 1
    until = parse_snooze(" ".join(args.when), clock.now(), target.due_at)
    if until is None:
        print(
            "When? e.g. `jarvis snooze 10m`, `jarvis snooze until 6pm`, `jarvis snooze tomorrow`."
        )
        return 2
    r = store.snooze(target.id, until)
    print(f"Snoozed {r.text} until {r.due_at:%a %d %b %H:%M} (id {r.id}).")
    return 0


def cmd_llm_check(args, settings: Settings) -> int:
    """Two tiny calls to confirm the key, model and tool calling work. Runs no tools."""
    from jarvis.llm import Message, ToolSpec, get_provider

    llm = get_provider(settings.llm_provider)
    print(f"provider={settings.llm_provider} {llm!r}")
    t0 = time.monotonic()
    text = llm.chat("Reply with the single word OK.", [Message("user", "ping")]).text
    print(f"text reply: {'ok' if text.strip() else 'EMPTY'} ({time.monotonic() - t0:.1f}s)")
    if getattr(llm, "name", "") == "local":
        print("tool call: skipped (the local provider is text-only in Jarvis)")
        return 0 if text.strip() else 1
    probe = ToolSpec("search_docs", "Search the indexed documents.", {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
    })  # fmt: skip
    t0 = time.monotonic()
    resp = llm.chat(
        "Always use the search_docs tool first.",
        [Message("user", "Search the documents for the exam fee last date.")],
        [probe],
    )
    ok = any(c.name == "search_docs" for c in resp.tool_calls)
    print(f"tool call: {'ok' if ok else 'NOT MADE'} ({time.monotonic() - t0:.1f}s)")
    return 0 if ok and text.strip() else 1


def _read_secret() -> str:
    """Hidden prompt on a terminal, else one line from stdin (`pbpaste | jarvis key set`)."""
    if sys.stdin.isatty():
        return getpass.getpass("Paste your Gemini API key (input hidden): ")
    return sys.stdin.readline()


def cmd_key(args, settings: Settings) -> int:
    """Manage the Gemini API key in the macOS Keychain. The key is never printed."""
    from jarvis import keychain

    name = "GEMINI_API_KEY"
    store = keychain.default_store()
    try:
        if args.action == "set":
            try:
                value = keychain.validate_secret(_read_secret())
            except ValueError as exc:
                print(f"Not saved: {exc}")
                return 1
            store.set(name, value)
            print(f"Saved {name} to the macOS Keychain (service '{keychain.SERVICE}').")
            print("Next: set JARVIS_LLM_PROVIDER=gemini in .env, then run `jarvis llm-check`.")
            return 0
        if args.action == "clear":
            removed = store.delete(name)
            print(f"Removed {name} from the Keychain." if removed else
                  f"{name} wasn't in the Keychain; nothing to remove.")  # fmt: skip
            return 0
        for secret, hint in ((name, "run `jarvis key set`"),
                             ("JARVIS_LOCAL_API_KEY", "made by `jarvis local start`")):  # fmt: skip
            _, source = keychain.resolve_secret(secret, store=store)
            print(f"{secret}: {'set (' + source + ')' if source else 'not set (' + hint + ')'}")
        return 0
    except keychain.KeychainError as exc:
        print(f"Keychain error: {exc}")
        return 1


def cmd_local(args, settings: Settings) -> int:
    """Start/stop/check llama-server with an API key from the Keychain (never printed)."""
    import os
    from pathlib import Path

    from jarvis import keychain
    from jarvis.llm.local import DEFAULT_URL
    from jarvis.localserver import DEFAULT_GGUF, LocalServer, LocalServerError

    gguf = os.environ.get("JARVIS_LOCAL_GGUF", "").strip()
    try:
        server = LocalServer(
            model=Path(gguf).expanduser() if gguf else settings.data_dir / DEFAULT_GGUF,
            url=os.environ.get("JARVIS_LOCAL_URL", "").strip() or DEFAULT_URL,
            data_dir=settings.data_dir, store=keychain.default_store(),
            cpu_only=getattr(args, "cpu", False), ctx=settings.local_ctx,
        )  # fmt: skip
        if args.action == "start":
            print(server.start())
        elif args.action == "stop":
            print(server.stop())
        else:
            st = server.status()
            if st["running"]:
                req = "key required" if st["key_required"] else "WARNING: answers without a key"
                print(f"llama-server running (pid {st['pid']}) at {st['url']}, {req}.")
            elif st["foreign"]:
                print(f"llama-server not started by Jarvis, but something serves {st['url']}.")
            else:
                print(f"llama-server is not running ({st['url']}). Start: `jarvis local start`.")
    except (LocalServerError, keychain.KeychainError) as exc:
        print(exc)
        return 1
    return 0


def cmd_watch(args, settings: Settings) -> int:
    from jarvis import watch
    from jarvis.tools.reminders import ReminderStore

    clock = SystemClock()
    watcher = watch.Watcher(ReminderStore(settings.reminders_path, clock), clock,
                            watch.default_notifier())  # fmt: skip
    try:
        with watch.single_instance(settings.data_dir / "watch.lock"):
            if args.once:
                watcher.tick()
                return 0
            print("Watching reminders (macOS notifications). Ctrl-C to stop.")
            watcher.run()
    except watch.AlreadyRunningError as exc:
        print(exc)
        return 1
    except KeyboardInterrupt:
        print("\nStopped watching.")
    return 0


def _provider_list(value: str) -> list[str]:
    from jarvis.llm.base import PROVIDERS

    names = [n.strip().lower() for n in value.split(",") if n.strip()]
    bad = [n for n in names if n not in PROVIDERS]
    if not names or bad:
        raise argparse.ArgumentTypeError(f"providers must be from {', '.join(PROVIDERS)}")
    return names


def cmd_eval(args, settings: Settings) -> int:
    import tempfile
    from pathlib import Path

    from jarvis.evals import EvalNotesError, check_eval_notes, format_table, load_items, run_eval
    from jarvis.llm import get_provider

    path = Path(args.file)
    if not path.exists():
        print(f"No eval file at {path}. Run from the repo folder or pass --file.")
        return 1
    items = load_items(path)
    eval_notes = None
    if any(i.mode == "docs" for i in items):
        try:  # before any provider is built: never index personal notes for an eval
            eval_notes = check_eval_notes(args.eval_notes, [settings.notes_dir, settings.data_dir])
        except EvalNotesError as exc:
            print(exc)
            return 1
    providers = {}
    for name in args.providers:
        try:
            providers[name] = get_provider(name)
        except ProviderError as exc:
            print(f"Skipping {name}: {exc}")
    if not providers:
        return 1
    clock = SystemClock()
    out = Path(args.out_dir) / f"eval-{clock.now():%Y%m%d-%H%M%S}.json"
    # The eval index and the personal folder are throwaway: built fresh, deleted afterwards.
    with tempfile.TemporaryDirectory(prefix="jarvis-eval-") as tmp:
        tmp_path = Path(tmp)
        docs_store = None
        if eval_notes is not None:
            from jarvis.ingest.pipeline import ingest_dir
            from jarvis.rag.embeddings import get_embedder
            from jarvis.rag.store import VectorStore

            docs_store = VectorStore(tmp_path / "chroma", get_embedder(settings.embedder),
                                     "evalnotes")  # fmt: skip
            stats = ingest_dir(eval_notes, docs_store, settings.chunk_size, settings.chunk_overlap)
            print(f"Eval notes: {eval_notes} ({len(stats.added)} files, "
                  f"{docs_store.count()} chunks, temporary index)")  # fmt: skip
        counter = iter(range(1_000_000))

        def personal_factory():
            from jarvis.personal import PersonalAssistant
            from jarvis.tools.reminders import ReminderStore

            d = tmp_path / f"personal-{next(counter)}"
            d.mkdir()
            return PersonalAssistant(ReminderStore(d / "reminders.json", clock), d / "memory.json",
                                     clock)  # fmt: skip

        report = run_eval(items, providers, clock, out_path=out, docs_store=docs_store,
                          personal_factory=personal_factory, max_distance=settings.max_distance,
                          eval_notes=eval_notes, delay=args.delay)  # fmt: skip
    print(format_table(report))
    print(f"\nReport: {out}")
    return 0


def _memory(settings: Settings):
    from jarvis.memory import MemoryStore

    return MemoryStore(settings.memory_path, SystemClock())


def _yes_no(prompt: str, auto_yes: bool) -> bool | None:
    """True/False from the user; None when there's no terminal to ask (and no --yes)."""
    if auto_yes:
        return True
    if not sys.stdin.isatty():
        return None
    return input(prompt).strip().lower() in {"y", "yes"}


def cmd_memory(args, settings: Settings) -> int:
    store = _memory(settings)
    if args.action == "list":
        entries = store.list(kind=args.kind, include_done=args.all)
        if not entries:
            print("Memory is empty." if not args.kind else f"No {args.kind}s.")
            return 0
        for e in entries:
            due = f"  due {e.due_at:%Y-%m-%d %H:%M}" if e.due_at else ""
            done = "  [done]" if e.done else ""
            print(f"{e.id}  {e.kind:<4}  {e.text}{due}{done}")
        return 0
    if args.action == "dedupe":
        plan = store.plan_dedupe()
        if not plan:
            print("No duplicates found.")
            return 0
        for keep, dups in plan:
            print(f"keep {keep.id} {keep.kind}: {keep.text}")
            for d in dups:
                print(f"  merge {d.id}: {d.text}")
        n = sum(len(dups) for _, dups in plan)
        answer = _yes_no(f"Merge {n} duplicate(s)? [y/N] ", args.yes)
        if answer is None:
            print("Not merged: rerun with --yes to confirm without a terminal.")
            return 1
        if not answer:
            print("Nothing changed.")
            return 0
        print(f"Merged {store.dedupe()} duplicate(s).")
        return 0
    if args.action == "delete":
        if not args.id:
            print("Usage: jarvis memory delete <id>")
            return 2
        ok = store.delete(args.id)
        print(f"Deleted {args.id}." if ok else f"No entry {args.id}.")
        return 0 if ok else 1
    n = len(store.list(include_done=True))
    answer = _yes_no(f"Delete all {n} memory entries? [y/N] ", args.yes)
    if answer is None:
        print("Refusing to clear without confirmation; rerun with --yes.")
        return 1
    if not answer:
        print("Nothing deleted.")
        return 0
    print(f"Deleted {store.clear()} entries.")
    return 0


def cmd_tasks(args, settings: Settings) -> int:
    store = _memory(settings)
    if args.done:
        ok = store.complete(args.done)
        print(f"Task {args.done} marked done." if ok else f"No open task {args.done}.")
        return 0 if ok else 1
    tasks = sorted(store.list(kind="task", include_done=args.all),
                   key=lambda e: (e.due_at is None, e.due or ""))  # fmt: skip
    if not tasks:
        print("No open tasks.")
        return 0
    for e in tasks:
        due = f"{e.due_at:%Y-%m-%d %H:%M}" if e.due_at else "no date"
        print(f"{e.id}  {due:<16}  {e.text}{'  [done]' if e.done else ''}")
    return 0


def cmd_guide(args, settings: Settings) -> int:
    """The get-started checklist: what's ready, what's missing, the command that fixes it."""
    from jarvis.guide import check_all, real_probes, render

    print(render(check_all(settings, real_probes(settings))))
    return 0


def cmd_stats(args, settings: Settings) -> int:
    store = _store(settings)
    sources = store.source_hashes()
    print(f"{store.count()} chunks from {len(sources)} sources (embedder={store.embedder.name})")
    for s in sorted(sources):
        print(f"  {s}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Personal assistant and second brain over your own notes"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd")  # no command: the get-started guide

    p = sub.add_parser(
        "ingest", help="index your notes folder (JARVIS_NOTES_DIR, default data/notes)"
    )
    p.add_argument("--reset", action="store_true", help="drop the collection first")
    p.add_argument("--no-prune", action="store_true", help="keep chunks of deleted files")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--debug", action="store_true", help="show retrieved chunks + distances")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("fetch", help="save one web page or PDF into your notes folder")
    p.add_argument("url")
    p.add_argument("--title", default="")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("chat", help="talk to Jarvis (interactive without a question)")
    p.add_argument("question", nargs="?", help="ask once and exit; omit for an interactive chat")
    p.add_argument("--yes", action="store_true", help="auto-approve tools that need confirmation")
    p.add_argument("--trace", action="store_true", help="show tool calls and safety decisions")
    p.add_argument("--mode", choices=["docs", "general", "personal"],
                   help="skip the router and use this mode")  # fmt: skip
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("due", help="show reminders that are due/overdue")
    p.add_argument("--within", type=int, default=7, help="days ahead to include (default 7)")
    p.add_argument("--all", action="store_true", help="list every open reminder")
    p.add_argument(
        "--done", metavar="ID", help="mark done (a repeating one moves to its next time)"
    )
    p.add_argument("--stop", metavar="ID", help="end a reminder, including a repeating series")
    p.set_defaults(func=cmd_due)

    p = sub.add_parser("snooze", help="bring the reminder that just went off back later")
    p.add_argument("when", nargs="*", help="e.g. 10m, 1 hour, until 6pm, tomorrow (default 10m)")
    p.add_argument("--id", help="which reminder (default: the one that went off last)")
    p.set_defaults(func=cmd_snooze)

    p = sub.add_parser("memory", help="list/delete/clear/dedupe saved notes and tasks (local only)")
    p.add_argument("action", choices=["list", "delete", "clear", "dedupe"])
    p.add_argument("id", nargs="?", help="entry id (for delete)")
    p.add_argument("--kind", choices=["note", "task"])
    p.add_argument("--all", action="store_true", help="include completed tasks")
    p.add_argument("--yes", action="store_true", help="don't ask before clear")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("voice", help="push-to-talk voice chat (CPU speech-to-text, macOS say)")
    p.set_defaults(func=cmd_voice)

    p = sub.add_parser("voice-setup", help="download the speech model (asks first)")
    p.add_argument("--model", choices=["tiny.en", "base.en", "small.en"])
    p.add_argument("--kokoro", action="store_true", help="the Kokoro neural voice (~121 MB)")
    p.add_argument("--yes", action="store_true", help="don't ask before downloading")
    p.set_defaults(func=cmd_voice_setup)

    p = sub.add_parser("watch", help="notify (macOS) when a reminder is due; Ctrl-C to stop")
    p.add_argument("--once", action="store_true", help="check once and exit")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("daily", help="today's tasks, due reminders and a one-line summary")
    p.set_defaults(func=cmd_daily)

    p = sub.add_parser("tasks", help="show open tasks")
    p.add_argument("--all", action="store_true", help="include completed tasks")
    p.add_argument("--done", metavar="ID", help="mark a task done")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("stats", help="show what is indexed")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("llm-check", help="check the LLM provider (key, model, tool calling)")
    p.set_defaults(func=cmd_llm_check)

    p = sub.add_parser("eval", help="ask each provider the same questions; compare")
    p.add_argument("--providers", type=_provider_list, default=["gemini", "local"],
                   help="comma-separated, e.g. gemini,local (default)")  # fmt: skip
    p.add_argument(
        "--file",
        default="evals/general.jsonl",
        help="general.jsonl, or notes.jsonl for docs and personal checks",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="seconds between questions (e.g. 13 for Gemini's free tier)",
    )
    p.add_argument(
        "--eval-notes",
        default="evals/notes",
        help="PUBLIC notes for docs items (never your personal notes folder)",
    )
    p.add_argument("--out-dir", default="evals/results")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("local", help="start/stop/check llama-server (API key from the Keychain)")
    p.add_argument("action", choices=["start", "stop", "status"])
    p.add_argument("--cpu", action="store_true", help="CPU only (-ngl 0)")
    p.set_defaults(func=cmd_local)

    p = sub.add_parser("explain", help="explain a topic in short exam-style steps (local)")
    p.add_argument("topic", nargs="+")
    p.add_argument("--trace", action="store_true", help="show where the answer came from")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser(
        "screen-explain", help="opt-in: explain one screenshot with the local model (asks first)"
    )
    p.add_argument("--delay", type=int, default=3, help="seconds before the capture (default 3)")
    p.set_defaults(func=cmd_screen_explain)

    p = sub.add_parser("guide", help="get started: check what's ready and what's missing")
    p.set_defaults(func=cmd_guide)

    p = sub.add_parser("show", help="draw a timeline, chart or to-do list to a PNG")
    p.add_argument("kind", choices=["timeline", "chart", "tasks"])
    p.add_argument("source", nargs="*", help="a note in your notes folder, or text")
    p.add_argument("--out", help="PNG path (default data/visuals/<kind>.png)")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("voices", help="list macOS voices (JARVIS_VOICE picks one)")
    p.add_argument("--lang", default="en", help="language prefix, default en")
    p.add_argument("--compare", metavar="TEXT", help="speak TEXT with the macOS voice, then Kokoro")
    p.set_defaults(func=cmd_voices)

    p = sub.add_parser(
        "companion", help="hold Ctrl+Alt to talk from any app; orb; tap Option+Command to type"
    )
    p.add_argument("--no-speak", action="store_true", help="print replies without speaking")
    p.add_argument("--trace", action="store_true", help="show routes and tool calls")
    p.set_defaults(func=cmd_companion)

    p = sub.add_parser("key", help="save/check/remove the Gemini API key in the macOS Keychain")
    p.add_argument("action", choices=["set", "status", "clear"])
    p.set_defaults(func=cmd_key)

    args = parser.parse_args(argv)
    if args.cmd is None:
        args.func = cmd_guide
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = Settings.from_env()
    for name in settings.ignored_secrets:
        print(f"warning: {name} in .env is ignored. Save it with `jarvis key set`, then delete "
              f"that line from .env.", file=sys.stderr)  # fmt: skip
    try:
        return args.func(args, settings)
    except ProviderError as exc:  # plain message, no traceback
        show_error(exc, settings.data_dir, getattr(args.func, "__name__", ""))
        return 1


if __name__ == "__main__":
    sys.exit(main())
