"""One place that words every error you see. (Idea from Roamies' errors module; no code copied.)

`explain(exc)` turns whatever went wrong into **one short line**: what happened and what to do.
The full error goes to `data/errors.log` instead of the screen (time, kind and the raw text;
never a key, never a prompt), so a long API message can't push the useful part off the line.

Gemini's 429 is split into the two limits that look alike: the **daily** free quota (resets at
midnight Pacific, about 13:30 IST; nothing to do but wait or use the local model) and the
**per-minute** limit (wait the seconds Gemini asks for).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from jarvis.llm.base import ProviderError

__all__ = ["classify_gemini_429", "explain", "log_error"]

MAX_LINE = 220
_LOG_LIMIT = 4000  # characters of raw detail kept per entry
_SECRETISH = re.compile(r"(?i)(key|token|bearer|authorization)\s*[=:]\s*\S+|AIza[0-9A-Za-z_-]{20,}")


def classify_gemini_429(body: str) -> tuple[str, str]:
    """(kind, line) for a Gemini 429 body: kind is quota_daily, quota_minute or rate_limit."""
    text = body or ""
    retry = ""
    try:
        data = json.loads(text)
        details = (data.get("error") or {}).get("details") or []
    except (ValueError, AttributeError):
        details = []
    ids = []
    for d in details:
        if not isinstance(d, dict):
            continue
        for v in d.get("violations") or []:
            ids.append(str(v.get("quotaId", "")) + " " + str(v.get("quotaMetric", "")))
        if d.get("retryDelay"):
            retry = str(d["retryDelay"])
    hay = " ".join(ids) + " " + text
    if re.search(r"PerDay|per_day|daily", hay, re.I):
        return ("quota_daily", "Gemini's free daily quota is used up. It resets at midnight "
                "Pacific (about 13:30 IST). Until then, general questions can use the local model "
                "(JARVIS_GENERAL_PROVIDER=local).")  # fmt: skip
    if re.search(r"PerMinute|per_minute", hay, re.I):
        wait = f" in {retry}" if retry else " in a minute"
        return ("quota_minute", f"Gemini's per-minute limit was hit. Try again{wait}, or space "
                "questions out (jarvis eval --delay 13).")  # fmt: skip
    return ("rate_limit", "Gemini is rate-limiting requests right now. Wait a minute and try "
            "again.")  # fmt: skip


def explain(exc: BaseException) -> str:
    """The one line shown to the user."""
    if isinstance(exc, ProviderError):
        line = str(exc).strip().splitlines()[0] if str(exc).strip() else "The model failed."
    elif isinstance(exc, KeyboardInterrupt):
        return "Stopped."
    elif isinstance(exc, PermissionError):
        where = exc.filename or "a file"
        line = f"Jarvis wasn't allowed to read or write {where}. Check its permissions."
    elif isinstance(exc, FileNotFoundError):
        line = f"File not found: {exc.filename}."
    elif isinstance(exc, OSError):
        line = f"A system error stopped this ({exc.strerror or type(exc).__name__})."
    else:
        line = f"Something went wrong ({type(exc).__name__}). Details are in data/errors.log."
    return line if len(line) <= MAX_LINE else line[: MAX_LINE - 1].rstrip() + "…"


def log_error(data_dir: Path, exc: BaseException, where: str = "") -> Path | None:
    """Append the full error to data/errors.log (0600). Never raises."""
    path = Path(data_dir) / "errors.log"
    detail = getattr(exc, "detail", "") or str(exc)
    detail = _SECRETISH.sub(lambda m: (m.group(1) or "key") + "=[hidden]", detail)[:_LOG_LIMIT]
    entry = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "where": where,
        "kind": getattr(exc, "kind", "") or type(exc).__name__,
        "detail": detail,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if new:
            path.chmod(0o600)
    except OSError:
        return None
    return path
