"""Screen explain (opt-in): one screenshot, only when you ask, confirmed, sent to the local model.

    JARVIS_SCREEN_EXPLAIN=1          # off by default
    jarvis screen-explain            # or, in the companion: tap Control+Option+Command

The steps, in order, each able to stop the rest:
1. **Off unless enabled.** With JARVIS_SCREEN_EXPLAIN unset, nothing happens but a message.
2. **Local vision model present?** Asked first (llama-server /props), so the screen is never
   captured for nothing. Not present -> "unavailable", no capture.
3. **One screenshot** of the main display with macOS `screencapture`, into a private temp
   folder (0700), resized, read into memory and **deleted at once**. No background capture,
   no second shot, nothing saved.
4. **You confirm, every time**, looking at a preview of exactly that image. No -> discarded.
5. **Sent to the local model only** (loopback URL, Jarvis's server key). Never Gemini; there
   is no fallback. The image is then dropped.

macOS asks for **Screen Recording** permission (for the app you run Jarvis from) the first
time; without it the capture is refused and Jarvis says how to allow it.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

MAX_SIDE = 1600  # pixels: enough to read text, small enough for a 4-8B vision model
PROMPT = ("Explain what is on this screen in short exam-style steps: one line saying what it "
          "is, then 3-6 numbered points, then 'Key point:'. If there is an error, say what it "
          "means and how to fix it. Don't guess at text you can't read.")  # fmt: skip
OFF = "Screen explain is off. Set JARVIS_SCREEN_EXPLAIN=1 in .env to allow it (it asks each time)."
UNAVAILABLE = ("Screen explain is unavailable: the local model can't see images (start "
               "llama-server with a vision model and its --mmproj file). Nothing was captured "
               "or sent.")  # fmt: skip
DECLINED = "Okay, the screenshot was discarded. Nothing was sent."
NO_PERMISSION = ("macOS didn't allow the screenshot. Allow Screen Recording for this app in System "
                 "Settings > Privacy & Security > Screen & System Audio Recording, then reopen "
                 "it.")  # fmt: skip


@dataclass
class Result:
    text: str
    sent: bool = False
    captured: bool = False


def capture_png(run: Callable = subprocess.run) -> bytes:
    """One screenshot of the main display, resized, as PNG bytes. The file is deleted at once."""
    if not shutil.which("screencapture"):
        raise PermissionError("screencapture isn't available")
    folder = Path(tempfile.mkdtemp(prefix="jarvis-screen-"))  # 0700, only this user
    shot = folder / "screen.png"
    try:
        run(["screencapture", "-x", "-m", "-t", "png", str(shot)], check=False, timeout=20,
            capture_output=True)  # fmt: skip
        if not shot.is_file() or shot.stat().st_size == 0:
            raise PermissionError(NO_PERMISSION)
        if shutil.which("sips"):
            run(["sips", "-Z", str(MAX_SIDE), str(shot)], check=False, timeout=20,
                capture_output=True)  # fmt: skip
        return shot.read_bytes()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def explain_screen(
    *,
    enabled: bool,
    vision,  # LocalProvider-like: sees_images(), chat_image(system, text, png)
    capture: Callable[[], bytes] = capture_png,
    confirm: Callable[[bytes], bool],
) -> Result:
    if not enabled:
        return Result(OFF)
    if vision is None or not vision.sees_images():
        return Result(UNAVAILABLE)
    try:
        png = capture()
    except PermissionError as exc:
        return Result(str(exc) if str(exc) else NO_PERMISSION)
    try:
        if not confirm(png):
            return Result(DECLINED, captured=True)
        answer = vision.chat_image("You explain screenshots for a student, briefly.", PROMPT, png)
        return Result(f"[Local model] {answer.text}", sent=True, captured=True)
    finally:
        del png  # nothing keeps the image
