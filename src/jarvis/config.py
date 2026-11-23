"""Runtime settings, read from the environment (and an optional .env file).

.env holds settings only. Secret names (keychain.SECRET_NAMES) found there are ignored and
reported, so a plain-text API key is never used; keys live in the macOS Keychain.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, find_dotenv

from jarvis.keychain import SECRET_NAMES
from jarvis.llm.base import PROVIDERS


def _dotenv_path() -> Path | None:
    found = find_dotenv(usecwd=True) or find_dotenv()
    return Path(found) if found else None


def load_env_file(path: Path | None = None) -> list[str]:
    """Load .env into os.environ without overriding real env vars, skipping secrets.

    Returns the secret names that were present with a value (and ignored), for a warning.
    """
    path = path if path is not None else _dotenv_path()
    if path is None or not Path(path).is_file():
        return []
    ignored: list[str] = []
    for key, value in dotenv_values(path).items():
        if key in SECRET_NAMES:
            if (value or "").strip():
                ignored.append(key)
            continue
        if value is not None and key not in os.environ:
            os.environ[key] = value
    return ignored


def _choice(name: str, allowed: tuple[str, ...], default: str) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    return value


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    notes_dir: Path  # the folder `jarvis ingest` indexes (JARVIS_NOTES_DIR, default data/notes)
    embedder: str
    llm_provider: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    max_distance: float
    max_turns: int
    mcp_confirm: str
    whisper_model: str = "base.en"
    voice_vocab: str = "Jarvis."
    voice: str = "Daniel"  # macOS voice for spoken replies (jarvis voices lists them)
    voice_engine: str = "macos"  # macos | kokoro (local neural voice; falls back to macos)
    kokoro_voice: str = "bm_george"
    orb_size: str = "default"  # companion orb: default | small
    visuals: bool = True  # companion: chart / timeline / to-do panel after an answer
    screen_explain: bool = False  # opt-in: one screenshot on request, confirmed, local model only
    morning_summary: bool = True
    general_provider: str = ""  # "" = same as llm_provider; e.g. "local" for general answers
    docs_provider: str = "gemini"  # gemini (main provider) | local | auto (see rag/privacy.py)
    local_ctx: int = 8192  # llama-server's window (-c); requests are fitted to half of it
    ignored_secrets: tuple[str, ...] = ()

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def reminders_path(self) -> Path:
        return self.data_dir / "reminders.json"

    @property
    def memory_path(self) -> Path:
        return self.data_dir / "memory.json"

    @property
    def state_path(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @classmethod
    def from_env(cls) -> Settings:
        ignored = tuple(load_env_file())
        env = os.environ.get
        data_dir = Path(env("JARVIS_DATA_DIR", "data"))
        notes = env("JARVIS_NOTES_DIR", "").strip()
        return cls(
            data_dir=data_dir,
            notes_dir=Path(notes).expanduser() if notes else data_dir / "notes",
            embedder=env("JARVIS_EMBEDDER", "minilm"),
            llm_provider=_choice("JARVIS_LLM_PROVIDER", PROVIDERS, "fake"),
            collection=env("JARVIS_COLLECTION", "notes"),
            chunk_size=int(env("JARVIS_CHUNK_SIZE", "800")),
            chunk_overlap=int(env("JARVIS_CHUNK_OVERLAP", "120")),
            max_distance=float(env("JARVIS_MAX_DISTANCE", "0.8")),
            max_turns=int(env("JARVIS_MAX_TURNS", "8")),
            mcp_confirm=_choice("JARVIS_MCP_CONFIRM", ("elicit", "client", "deny"), "elicit"),
            whisper_model=_choice(
                "JARVIS_WHISPER_MODEL", ("tiny.en", "base.en", "small.en"), "base.en"
            ),  # fmt: skip
            voice_vocab=env("JARVIS_VOICE_VOCAB", "Jarvis."),
            voice=env("JARVIS_VOICE", "Daniel").strip(),
            voice_engine=_choice("JARVIS_VOICE_ENGINE", ("macos", "kokoro"), "macos"),
            kokoro_voice=env("JARVIS_KOKORO_VOICE", "bm_george").strip() or "bm_george",
            orb_size=_choice("JARVIS_ORB_SIZE", ("default", "small"), "default"),
            visuals=env("JARVIS_VISUALS", "1").strip().lower() not in ("0", "false", "no", "off"),
            screen_explain=env("JARVIS_SCREEN_EXPLAIN", "0").strip().lower()
            in ("1", "true", "yes", "on"),
            morning_summary=env("JARVIS_MORNING_SUMMARY", "1").strip().lower()
            not in ("0", "false", "no", "off"),
            general_provider=_choice("JARVIS_GENERAL_PROVIDER", ("", *PROVIDERS), ""),
            local_ctx=max(1024, int(env("JARVIS_LOCAL_CTX", "8192") or 8192)),
            docs_provider=_choice("JARVIS_DOCS_PROVIDER", ("gemini", "local", "auto"), "gemini"),
            ignored_secrets=ignored,
        )
