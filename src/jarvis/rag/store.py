"""Thin wrapper over a persistent local Chroma collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from jarvis.ingest.documents import Chunk, Metadata
from jarvis.rag.embeddings import Embedder


@dataclass
class Hit:
    id: str
    text: str
    metadata: Metadata
    distance: float


class EmbedderMismatchError(RuntimeError):
    pass


class VectorStore:
    def __init__(self, path: Path, embedder: Embedder, collection: str = "student_docs") -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._col = self._client.get_or_create_collection(
            name=collection,
            embedding_function=None,  # we always pass embeddings explicitly
            metadata={"embedder": embedder.name},
            configuration={"hnsw": {"space": "cosine"}},
        )
        stored = (self._col.metadata or {}).get("embedder")
        if stored and stored != embedder.name:
            raise EmbedderMismatchError(
                f"Collection {collection!r} was built with {stored!r}, not {embedder.name!r}. "
                "Re-ingest with --reset or switch JARVIS_EMBEDDER back."
            )

    def count(self) -> int:
        return self._col.count()

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._col.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
                embeddings=self.embedder.embed_documents([c.text for c in batch]),
            )

    def source_hashes(self) -> dict[str, str]:
        """Map of source path -> content hash for everything currently indexed."""
        res = self._col.get(include=["metadatas"])
        return {
            str(m["source"]): str(m.get("content_hash", ""))
            for m in res["metadatas"] or []
            if m and "source" in m
        }

    def all_chunks(self) -> list[Hit]:
        res = self._col.get(include=["documents", "metadatas"])
        return [
            Hit(id=i, text=d, metadata=dict(m or {}), distance=0.0)
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
        ]

    def get_source_chunks(self, source: str) -> list[Hit]:
        """All chunks of one document, in reading order (page, then chunk)."""
        res = self._col.get(where={"source": source}, include=["documents", "metadatas"])
        hits = [
            Hit(id=i, text=d, metadata=dict(m or {}), distance=0.0)
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
        ]
        return sorted(hits, key=lambda h: (h.metadata.get("page", 0), h.metadata.get("chunk", 0)))

    def delete_source(self, source: str) -> None:
        self._col.delete(where={"source": source})

    def query(self, text: str, k: int = 5, where: dict | None = None) -> list[Hit]:
        if self.count() == 0:
            return []
        res = self._col.query(
            query_embeddings=[self.embedder.embed_query(text)],
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(id=i, text=d, metadata=dict(m or {}), distance=float(dist))
            for i, d, m, dist in zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
                strict=True,
            )
        ]

    def reset(self) -> None:
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.create_collection(
            name=name,
            embedding_function=None,
            metadata={"embedder": self.embedder.name},
            configuration={"hnsw": {"space": "cosine"}},
        )
