"""Optional data/raw/manifest.json: per-file provenance (url, title, doc_type, ...).

Format:
{
  "files": {
    "vtu/exam-fee-circular.pdf": {
      "url": "https://vtu.ac.in/...",
      "title": "Exam fee notification",
      "doc_type": "circular",          # circular | scholarship | opportunity | other
      "publisher": "VTU",
      "published": "2026-10-01",
      "retrieved": "2026-11-15"
    }
  }
}
Keys are paths relative to the raw directory, using forward slashes.
"""

from __future__ import annotations

import json
from pathlib import Path

MANIFEST_NAME = "manifest.json"


def load_manifest(raw_dir: Path) -> dict[str, dict]:
    path = raw_dir / MANIFEST_NAME
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("files", {}))


def update_manifest(raw_dir: Path, rel_path: str, entry: dict) -> None:
    path = raw_dir / MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"files": {}}
    data.setdefault("files", {})[rel_path] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
