"""Student profile (data/profile.json, gitignored).

Only whitelisted fields are loaded. Anything else (name, IDs, phone) is dropped, so it can
never reach a prompt or an LLM provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FIELDS: dict[str, type | tuple[type, ...]] = {
    "course": str,
    "branch": str,
    "semester": int,
    "cgpa": (int, float),
    "annual_family_income": (int, float),
    "domicile_state": str,
    "category": str,
    "gender": str,
    "college": str,
}
_RANGES = {"semester": (1, 10), "cgpa": (0, 10), "annual_family_income": (0, 10**10)}


class ProfileError(ValueError):
    pass


def load_profile(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfileError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ProfileError(f"{path} must contain a JSON object")
    profile: dict[str, Any] = {}
    for key, expected in FIELDS.items():
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, expected):
            raise ProfileError(f"profile field {key!r} has the wrong type: {value!r}")
        if key in _RANGES:
            lo, hi = _RANGES[key]
            if not lo <= value <= hi:
                raise ProfileError(f"profile field {key!r} out of range [{lo}, {hi}]: {value}")
        profile[key] = value
    return profile


def with_derived(profile: dict[str, Any]) -> dict[str, Any]:
    """Add fields computed from others (e.g. year of study from semester)."""
    out = dict(profile)
    if "semester" in out:
        out["year"] = (out["semester"] + 1) // 2
    return out
