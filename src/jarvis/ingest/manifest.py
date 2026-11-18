"""Optional manifest.json at the root of the notes folder: per-file provenance.

Format:
{
  "files": {
    "papers/attention.pdf": {
      "url": "https://arxiv.org/abs/...",
      "title": "Attention Is All You Need",
      "published": "2017-06-12",
      "retrieved": "2026-11-18"
    }
  }
}
Keys are paths relative to the notes folder, using forward slashes. `jarvis fetch` adds entries;
everything else is optional, and any extra field is stored as chunk metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

MANIFEST_NAME = "manifest.json"


def load_manifest(root: Path) -> dict[str, dict]:
    path = root / MANIFEST_NAME
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("files", {}))


def update_manifest(root: Path, rel_path: str, entry: dict) -> None:
    path = root / MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"files": {}}
    data.setdefault("files", {})[rel_path] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
