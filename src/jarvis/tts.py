"""Speech engines for spoken replies. Both run on this Mac; there is no cloud voice.

    JARVIS_VOICE_ENGINE=macos     # default: macOS `say` with JARVIS_VOICE (Daniel)
    JARVIS_VOICE_ENGINE=kokoro    # Kokoro-82M neural voice, JARVIS_KOKORO_VOICE (bm_george)

Kokoro (model weights Apache-2.0; kokoro-onnx MIT; its phonemizer and espeak-ng are GPL-3.0)
runs with onnxruntime on the CPU. Its two files live in data/models/kokoro/ and are fetched only
by `jarvis voice-setup --kokoro`, which shows the size and asks first. Each file is checked
against a pinned SHA-256 before use, so a swapped or corrupted file is refused.

**Fallback:** if Kokoro isn't usable (package or files missing, a hash mismatch, a failure
while speaking), Jarvis says why once and uses the macOS voice. It never falls back to
anything online. Kokoro renders straight into memory: no audio file is written.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENGINES = ("macos", "kokoro")
DEFAULT_KOKORO_VOICE = "bm_george"
KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


KOKORO_FILES = (
    ModelFile("kokoro-v1.0.int8.onnx", 92_361_271,
              "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"),
    ModelFile("voices-v1.0.bin", 28_214_398,
              "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
)  # fmt: skip
KOKORO_MB = round(sum(f.size for f in KOKORO_FILES) / 1e6, 1)

Render = Callable[[str], tuple[np.ndarray, int]]


class TTSUnavailable(RuntimeError):
    """Kokoro can't be used; the message says why, in plain words."""


def kokoro_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "kokoro"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(folder: Path) -> list[Path]:
    """The verified Kokoro files, or TTSUnavailable naming what's wrong."""
    paths = []
    for f in KOKORO_FILES:
        p = Path(folder) / f.name
        if not p.is_file():
            raise TTSUnavailable(f"Kokoro file {f.name} isn't downloaded (run `jarvis voice-setup "
                                 f"--kokoro`, about {KOKORO_MB} MB).")  # fmt: skip
        if p.stat().st_size != f.size or sha256_of(p) != f.sha256:
            raise TTSUnavailable(
                f"Kokoro file {f.name} doesn't match its pinned checksum; delete it and run "
                "`jarvis voice-setup --kokoro` again."
            )
        paths.append(p)
    return paths


class KokoroVoice:
    def __init__(self, models_dir: Path, voice: str = DEFAULT_KOKORO_VOICE, speed: float = 1.0,
                 loader: Callable | None = None) -> None:  # fmt: skip
        model, voices = check_files(kokoro_dir(models_dir))
        if loader is None:
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:
                raise TTSUnavailable("Kokoro isn't installed: pip install -e '.[kokoro]'") from exc
            loader = Kokoro
        try:
            self.engine = loader(str(model), str(voices))
        except Exception as exc:  # a broken install, an onnxruntime error
            raise TTSUnavailable(f"Kokoro couldn't start ({type(exc).__name__}).") from exc
        names = list(self.engine.get_voices())
        if voice not in names:
            english = ", ".join(n for n in names if n[:2] in ("bm", "bf", "am", "af"))
            raise TTSUnavailable(f"Kokoro has no voice {voice!r}; try one of: {english}")
        self.voice, self.speed = voice, speed
        self.lang = "en-gb" if voice.startswith("b") else "en-us"

    def render(self, text: str) -> tuple[np.ndarray, int]:
        samples, rate = self.engine.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        return np.asarray(samples, dtype=np.float32), int(rate)


def macos_render(voice: str | None) -> Render:
    from jarvis.companion.audio import render_speech

    return lambda text: render_speech(text, voice=voice)


def choose(engine: str, models_dir: Path, *, macos_voice: str | None,
           kokoro_voice: str = DEFAULT_KOKORO_VOICE,
           warn: Callable[[str], None] | None = None) -> tuple[str, Render]:  # fmt: skip
    """(engine actually used, render). Kokoro problems fall back to macOS, never online."""
    warn = warn or (lambda m: print(f"warning: {m}", file=sys.stderr))
    fallback = macos_render(macos_voice)
    if engine != "kokoro":
        return "macos", fallback
    try:
        kokoro = KokoroVoice(models_dir, kokoro_voice)
    except TTSUnavailable as exc:
        warn(f"{exc} Using the macOS voice instead.")
        return "macos", fallback
    warned = []

    def render(text: str) -> tuple[np.ndarray, int]:
        try:
            return kokoro.render(text)
        except Exception as exc:  # one bad sentence must not silence Jarvis
            if not warned:
                warned.append(True)
                warn(f"Kokoro failed ({type(exc).__name__}); using the macOS voice.")
            return fallback(text)

    return "kokoro", render


def play(samples: np.ndarray, rate: int) -> None:
    """Blocking playback (used by `jarvis voice` and the comparison sample)."""
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        return
    sd.play(samples, rate)
    sd.wait()


def download_kokoro(models_dir: Path, fetch: Callable[[str, Path], None] | None = None) -> Path:
    """Fetch the two Kokoro files from the kokoro-onnx GitHub release and verify them."""
    folder = kokoro_dir(models_dir)
    folder.mkdir(parents=True, exist_ok=True)

    def curl(url: str, dest: Path) -> None:
        if not shutil.which("curl"):
            raise TTSUnavailable("curl isn't available to download Kokoro.")
        subprocess.run(["curl", "-sSL", "--fail", "-o", str(dest), url], check=True, timeout=1800)

    fetch = fetch or curl
    for f in KOKORO_FILES:
        dest = folder / f.name
        if dest.is_file() and sha256_of(dest) == f.sha256:
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        fetch(KOKORO_RELEASE + f.name, part)
        if sha256_of(part) != f.sha256:
            part.unlink(missing_ok=True)
            raise TTSUnavailable(f"Downloaded {f.name} doesn't match its pinned checksum; "
                                 "nothing was kept.")  # fmt: skip
        part.replace(dest)
    return folder
