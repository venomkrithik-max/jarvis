"""Core data types shared by loaders, the chunker and the store."""

from __future__ import annotations

from dataclasses import dataclass, field

Metadata = dict[str, str | int | float | bool]


@dataclass
class Document:
    """A unit of loaded text: a whole HTML/text file, or one PDF page."""

    text: str
    metadata: Metadata = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    text: str
    metadata: Metadata


def clean_metadata(meta: dict) -> Metadata:
    """Chroma only accepts scalar, non-None metadata values."""
    return {k: v for k, v in meta.items() if isinstance(v, str | int | float | bool)}
