"""macOS voices for spoken replies: choose one in .env, see which are Enhanced or Premium.

    JARVIS_VOICE=Daniel        # default: Daniel (English, UK)
    jarvis voices              # English voices on this Mac, best quality first

Quality comes from the voice identifier macOS reports (needs AppKit, i.e. the companion
extra; without it the list still works, quality shows as "?"):

- Premium / Enhanced: the larger neural-sounding downloads (System Settings > Accessibility >
  Spoken Content > System voice > Manage Voices). Free from Apple, downloaded by you.
- Compact: the standard small voices that ship with macOS.
- Eloquence: older, more robotic voices. Classic / novelty: Fred, Zarvox, Bells...

All of these run on this Mac: `say` sends nothing anywhere. Jarvis has no cloud voice, so
spoken answers from private notes never leave the Mac.

A voice name is checked against the installed list before use (and must look like a name),
so it can never be read by `say` as an option. An unknown name falls back to the macOS
default voice with a warning, never to anything online.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

DEFAULT_VOICE = "Daniel"
_SAFE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 ()'._-]{0,60}$")
_RANK = {"Premium": 0, "Enhanced": 1, "Compact": 2, "Eloquence": 3, "Classic": 4, "?": 5}
_SAY_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<locale>[a-z]{2,3}[_-][A-Za-z0-9]+)\s+#")


@dataclass(frozen=True)
class Voice:
    name: str  # as `say -v` accepts it, e.g. "Daniel"
    full_name: str  # as macOS shows it, e.g. "Daniel (English (UK))"
    locale: str
    quality: str  # Premium | Enhanced | Compact | Eloquence | Classic | ?
    identifier: str = ""


def quality_of(identifier: str) -> str:
    i = identifier.lower()
    if ".premium." in i:
        return "Premium"
    if ".enhanced." in i:
        return "Enhanced"
    if ".compact." in i or i.startswith("com.apple.voice."):
        return "Compact"
    if "eloquence" in i:
        return "Eloquence"
    if "speech.synthesis.voice" in i:
        return "Classic"
    return "?"


def short_name(full: str) -> str:
    return re.sub(r"\s*\(.*\)\s*$", "", full).strip()


def _from_appkit() -> list[Voice] | None:
    try:
        from AppKit import NSSpeechSynthesizer
    except ImportError:
        return None
    out = []
    for vid in NSSpeechSynthesizer.availableVoices():
        a = NSSpeechSynthesizer.attributesForVoice_(vid)
        full = str(a.get("VoiceName", ""))
        out.append(Voice(short_name(full), full, str(a.get("VoiceLocaleIdentifier", "")),
                         quality_of(str(vid)), str(vid)))  # fmt: skip
    return out


def _from_say(run=subprocess.run) -> list[Voice]:
    try:
        text = run(["say", "-v", "?"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in text.splitlines():
        if m := _SAY_LINE.match(line):
            full = m["name"].strip()
            quality = "Premium" if "Premium" in full else "Enhanced" if "Enhanced" in full else "?"
            out.append(Voice(short_name(full), full, m["locale"], quality))
    return out


def installed(lang: str = "en", source=None) -> list[Voice]:
    """Distinct voices for `lang`, best quality first, then by name."""
    voices = source() if source else (_from_appkit() or _from_say())
    seen, out = set(), []
    for v in voices:
        if not v.locale.lower().startswith(lang):
            continue
        key = (v.full_name, v.identifier or v.quality)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return sorted(out, key=lambda v: (_RANK.get(v.quality, 9), v.name, v.locale))


def resolve(name: str, voices: list[Voice]) -> tuple[str | None, str]:
    """(voice for `say -v`, or None for the macOS default; a warning or "")."""
    name = (name or "").strip()
    if not name:
        return None, ""
    if not _SAFE_NAME.match(name):
        return (
            None,
            f"JARVIS_VOICE={name!r} doesn't look like a voice name; using the macOS default.",
        )
    wanted = name.lower()
    for v in voices:  # a full name picks one exactly ("Eddy (English (UK))")
        if wanted == v.full_name.lower():
            return v.full_name, ""
    for v in voices:
        if wanted == v.name.lower():
            return v.name, ""
    return None, (f"Voice {name!r} isn't installed; using the macOS default. See `jarvis voices`, "
                  "or add it in System Settings > Accessibility > Spoken Content.")  # fmt: skip


def say_args(voice: str | None) -> list[str]:
    return ["-v", voice] if voice else []
