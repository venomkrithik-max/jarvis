"""`jarvis companion`: push-to-talk from anywhere, a small orb that shows what Jarvis is doing,
and a quick typed box. macOS only, run from Terminal (Phase 1).

- **Hold Ctrl+Alt** (no other key) to talk; let go to send. Pressing any other key while
  holding cancels, so Ctrl+Alt shortcuts in other apps keep working.
- **Tap Option+Command** (press both, release, no other key) for the typed box. Enter sends,
  Esc closes.
- **Esc** while Jarvis is speaking stops it.
- The orb (bottom-right, always on top, clicks pass through it) shows idle / listening /
  thinking / speaking, and ripples with your voice and with Jarvis's.

Same assistant, same rules as `jarvis chat` and `jarvis voice`: private notes stay on this Mac,
nothing is remembered unless you confirm it, saves are confirmed in a dialog, no silent switch
to Gemini. Speech-to-text is local (faster-whisper on the CPU); audio stays in memory.

It never clicks, types or reads other apps: the key listener is listen-only (it can't block or
change keys) and only looks at modifier keys plus "a key was pressed" (never which character).

Permissions (asked for when needed, for the app you run Jarvis from, e.g. Terminal):
Input Monitoring (the global Ctrl+Alt listener) and Microphone (talking).

Layout: gestures.py and state.py are pure logic (unit-tested); engine.py runs the
listen -> transcribe -> answer -> speak loop with injected parts; audio.py streams the mic and
plays speech with live levels; macos.py is the thin PyObjC layer (event tap, windows).
"""
