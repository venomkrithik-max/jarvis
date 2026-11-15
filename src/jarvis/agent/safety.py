"""Pure policy: may this tool call run (SAFE), run after user confirmation (ASK), or never (BLOCK)?

Defence in depth: the registry already refuses EXTERNAL tools, and this also blocks unknown
tools, names that sound like submitting/sending/paying, and delivery-style arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from jarvis.tools.base import Effect


class Decision(StrEnum):
    SAFE = "safe"
    ASK = "ask"
    BLOCK = "block"


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reason: str


FORBIDDEN_NAME_TOKENS = frozenset({
    "submit", "apply", "send", "email", "mail", "sms", "whatsapp", "telegram", "post", "upload",
    "pay", "payment", "share", "notify", "webhook", "http", "fetch", "request", "register",
    "enroll", "enrol", "login", "signup", "tweet", "message", "call", "publish",
})  # fmt: skip
DELIVERY_ARG_KEYS = frozenset({
    "email", "to", "cc", "recipient", "recipients", "phone", "mobile", "webhook", "url",
    "callback", "endpoint",
})  # fmt: skip


def _name_tokens(name: str) -> set[str]:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    return {t for t in re.split(r"[^a-z0-9]+", snake) if t}


def classify(tool_name: str, effect: Effect | None, args: dict[str, Any]) -> Verdict:
    if effect is None:
        return Verdict(Decision.BLOCK, f"unknown tool {tool_name!r}")
    if bad := sorted(_name_tokens(tool_name) & FORBIDDEN_NAME_TOKENS):
        return Verdict(Decision.BLOCK, f"{tool_name!r} looks like an outbound action ({bad[0]})")
    if effect is Effect.EXTERNAL:
        return Verdict(Decision.BLOCK, f"{tool_name!r} would reach outside this machine")
    if bad := sorted(set(map(str.lower, args)) & DELIVERY_ARG_KEYS):
        return Verdict(Decision.BLOCK, f"argument {bad[0]!r} suggests sending something out")
    if effect is Effect.LOCAL_WRITE:
        return Verdict(Decision.ASK, f"{tool_name!r} changes local data")
    return Verdict(Decision.SAFE, "read-only")
