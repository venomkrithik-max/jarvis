"""Notes folder -> load -> chunk -> embed -> Chroma. Incremental and idempotent.

Anything hidden is skipped: dot-files and everything under a dot-folder (.obsidian, .trash,
.git ...), so app settings and deleted notes never reach the index.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from jarvis.ingest.chunker import chunk_text
from jarvis.ingest.documents import Chunk, clean_metadata
from jarvis.ingest.loaders import SUPPORTED_SUFFIXES, load_file
from jarvis.ingest.manifest import load_manifest
from jarvis.rag.store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks_written: int = 0


def discover(root: Path) -> list[Path]:
    def hidden(p: Path) -> bool:
        return any(part.startswith(".") for part in p.relative_to(root).parts)

    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not hidden(p)
    )


def build_chunks(path: Path, rel: str, entry: dict, size: int, overlap: int) -> list[Chunk]:
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    chunks: list[Chunk] = []
    for doc in load_file(path):
        # Manifest values win over what we scraped from the file itself.
        base = {**doc.metadata, **entry, "source": rel, "content_hash": content_hash}
        if not base.get("title"):
            base["title"] = path.stem.replace("_", " ").replace("-", " ")
        page = base.get("page", 0)
        for i, text in enumerate(chunk_text(doc.text, size, overlap)):
            meta = clean_metadata({**base, "chunk": i})
            chunks.append(Chunk(id=f"{rel}::p{page}::c{i}", text=text, metadata=meta))
    return chunks


def ingest_dir(
    notes_dir: Path,
    store: VectorStore,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    prune: bool = True,
) -> IngestStats:
    stats = IngestStats()
    manifest = load_manifest(notes_dir)
    indexed = store.source_hashes()
    seen: set[str] = set()

    for path in discover(notes_dir):
        rel = path.relative_to(notes_dir).as_posix()
        seen.add(rel)
        try:
            new_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            if indexed.get(rel) == new_hash:
                stats.unchanged.append(rel)
                continue
            chunks = build_chunks(path, rel, manifest.get(rel, {}), chunk_size, chunk_overlap)
            if rel in indexed:
                store.delete_source(rel)
                stats.updated.append(rel)
            else:
                stats.added.append(rel)
            if chunks:
                store.add(chunks)
                stats.chunks_written += len(chunks)
            else:
                log.warning("No text extracted from %s", rel)
        except Exception as exc:  # one bad file must not abort the whole run
            log.exception("Failed to ingest %s", rel)
            stats.failed[rel] = f"{type(exc).__name__}: {exc}"

    if prune:
        for rel in sorted(set(indexed) - seen):
            store.delete_source(rel)
            stats.removed.append(rel)
    return stats
