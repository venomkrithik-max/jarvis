"""Byte-level BPE, trained from scratch in pure Python.

- Starts from the 256 byte values, so any text round-trips exactly (no unknown tokens).
- Text is first split into word-like pieces; merges never cross a piece boundary.
- The last id is <|endoftext|>, which `prepare` puts between documents. `encode` never
  produces it from text, and `decode` skips it.
- Training is O(merges x distinct pieces): fine for a few MB of notes, not for web-scale data.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_PIECE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|_+|\s+(?!\S)|\s+", re.UNICODE
)
MIN_VOCAB = 258  # 256 bytes + at least one merge + end-of-text


def pieces(text: str) -> list[str]:
    """Split into pieces that join back to exactly `text` (gaps are kept as their own pieces)."""
    out, pos = [], 0
    for m in _PIECE.finditer(text):
        if m.start() > pos:
            out.append(text[pos : m.start()])
        out.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        out.append(text[pos:])
    return out


def _merge(seq: tuple[int, ...], pair: tuple[int, int], new: int) -> tuple[int, ...]:
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPE:
    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + 1

    @property
    def eot(self) -> int:
        return self.vocab_size - 1

    # ---- training -------------------------------------------------------------------------

    @classmethod
    def train(cls, text: str, vocab_size: int) -> ByteBPE:
        if vocab_size < MIN_VOCAB:
            raise ValueError(f"vocab_size must be at least {MIN_VOCAB}, got {vocab_size}")
        words = Counter(tuple(p.encode("utf-8")) for p in pieces(text))
        merges: list[tuple[int, int]] = []
        for i in range(vocab_size - 257):
            pairs: Counter[tuple[int, int]] = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:], strict=False):
                    pairs[pair] += count
            if not pairs:
                break
            # Most frequent pair; ties go to the smallest pair, so training is deterministic.
            pair, count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < 2:
                break
            new = 256 + i
            merges.append(pair)
            words = Counter({_merge(w, pair, new): c for w, c in words.items()})
        return cls(merges)

    # ---- encode / decode ------------------------------------------------------------------

    def _encode_piece(self, piece: str) -> list[int]:
        if (hit := self._cache.get(piece)) is not None:
            return hit
        seq = tuple(piece.encode("utf-8"))
        while len(seq) > 1:
            best = min(zip(seq, seq[1:], strict=False), key=lambda p: self.ranks.get(p, 1 << 30))
            if best not in self.ranks:
                break
            seq = _merge(seq, best, 256 + self.ranks[best])
        ids = list(seq)
        if len(self._cache) < 100_000:
            self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for p in pieces(text) for i in self._encode_piece(p)]

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids if i != self.eot)
        return data.decode("utf-8", errors="replace")

    # ---- persistence ----------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"type": "byte-bpe", "version": 1, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, data: dict) -> ByteBPE:
        if data.get("type") != "byte-bpe":
            raise ValueError("not a tinygpt byte-bpe tokenizer")
        return cls([tuple(m) for m in data["merges"]])

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> ByteBPE:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
