"""One tool-call pipeline shared by every front end (agent loop, MCP server):
classify (safe/ask/block) -> confirm if needed -> validate args -> run -> contain errors."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jarvis.agent.safety import Decision, Verdict, classify
from jarvis.llm.base import ToolCall
from jarvis.tools.base import ToolArgumentError, ToolContext, ToolRegistry, validate_args

log = logging.getLogger(__name__)

Confirm = Callable[[ToolCall, Verdict], bool]


def deny_all(call: ToolCall, verdict: Verdict) -> bool:
    return False


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    decision: str
    outcome: str  # ok | error | blocked | denied
    result: dict[str, Any]


def execute_tool_call(
    tools: ToolRegistry, call: ToolCall, ctx: ToolContext, confirm: Confirm = deny_all
) -> tuple[dict[str, Any], ToolTrace]:
    tool = tools.get(call.name)
    verdict = classify(call.name, tool.effect if tool else None, call.arguments)

    def done(outcome: str, result: dict) -> tuple[dict, ToolTrace]:
        return result, ToolTrace(call.name, call.arguments, verdict.decision, outcome, result)

    if verdict.decision is Decision.BLOCK:
        return done("blocked", {"blocked": True, "reason": verdict.reason})
    if verdict.decision is Decision.ASK and not confirm(call, verdict):
        return done("denied", {"denied": True, "reason": "The student did not approve this."})
    try:
        args = validate_args(tool.spec.parameters, call.arguments)
    except ToolArgumentError as exc:
        return done("error", {"error": f"invalid arguments: {exc}"})
    try:
        return done("ok", tool.fn(args, ctx))
    except Exception as exc:  # contain tool failures; callers see a message, not a traceback
        log.warning("tool %s failed: %s", call.name, exc)
        return done("error", {"error": f"{type(exc).__name__}: {exc}"})
