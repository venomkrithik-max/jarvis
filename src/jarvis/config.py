"""Runtime settings, read from the environment (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from jarvis.llm.base import PROVIDERS


def _choice(name: str, allowed: tuple[str, ...], default: str) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    return value


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    embedder: str
    llm_provider: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    max_distance: float
    max_turns: int
    mcp_confirm: str
    whisper_model: str = "base.en"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "profile.json"

    @property
    def reminders_path(self) -> Path:
        return self.data_dir / "reminders.json"

    @property
    def memory_path(self) -> Path:
        return self.data_dir / "memory.json"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        env = os.environ.get
        return cls(
            data_dir=Path(env("JARVIS_DATA_DIR", "data")),
            embedder=env("JARVIS_EMBEDDER", "minilm"),
            llm_provider=_choice("JARVIS_LLM_PROVIDER", PROVIDERS, "fake"),
            collection=env("JARVIS_COLLECTION", "student_docs"),
            chunk_size=int(env("JARVIS_CHUNK_SIZE", "800")),
            chunk_overlap=int(env("JARVIS_CHUNK_OVERLAP", "120")),
            max_distance=float(env("JARVIS_MAX_DISTANCE", "0.8")),
            max_turns=int(env("JARVIS_MAX_TURNS", "8")),
            mcp_confirm=_choice("JARVIS_MCP_CONFIRM", ("elicit", "client", "deny"), "elicit"),
            whisper_model=_choice(
                "JARVIS_WHISPER_MODEL", ("tiny.en", "base.en", "small.en"), "base.en"
            ),  # fmt: skip
        )
