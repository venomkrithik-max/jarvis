"""The agent: a bounded tool-calling loop with live state, safety policy and citation checks."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.agent.safety import Decision, Verdict, classify
from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, Message, ToolCall
from jarvis.profile import ProfileError, load_profile, with_derived
from jarvis.prompts import (
    AGENT_SYSTEM_PROMPT,
    CITATION_NUDGE,
    COULDNT_VERIFY,
    NOT_FOUND,
    STEP_LIMIT,
)
from jarvis.rag.citations import Citation, SourceLedger
from jarvis.tools.base import ToolArgumentError, ToolContext, ToolRegistry, validate_args

log = logging.getLogger(__name__)

Confirm = Callable[[ToolCall, Verdict], bool]
_CITE = re.compile(r"\[(\d+)\]")


def deny_all(call: ToolCall, verdict: Verdict) -> bool:
    return False


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    decision: str
    outcome: str  # ok | error | blocked | denied
    result: dict[str, Any]


@dataclass
class AgentResult:
    text: str
    citations: list[Citation]  # valid sources the answer actually cites
    sources: list[Citation]  # everything retrieved during the run
    trace: list[ToolTrace] = field(default_factory=list)
    turns: int = 0
    stop_reason: str = "answer"  # answer | not_found | unverified | max_turns


def live_state(clock: Clock, profile_path: Path) -> str:
    now = clock.now()
    try:
        profile = load_profile(profile_path)
        prof = json.dumps(with_derived(profile)) if profile else f"not set ({profile_path} missing)"
    except ProfileError as exc:
        prof = f"invalid ({exc})"
    return (
        "<live_state>\n"
        f"today: {now:%Y-%m-%d} ({now:%A}), local time {now:%H:%M} IST\n"
        f"student_profile: {prof}\n"
        "</live_state>"
    )


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        clock: Clock,
        profile_path: Path,
        *,
        max_turns: int = 8,
        confirm: Confirm = deny_all,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.provider = provider
        self.tools = tools
        self.clock = clock
        self.profile_path = profile_path
        self.max_turns = max_turns
        self.confirm = confirm

    def run(self, question: str, history: list[Message] | None = None) -> AgentResult:
        ledger = SourceLedger()
        ctx = ToolContext(ledger=ledger)
        messages = [*(history or []), Message("user", question)]
        trace: list[ToolTrace] = []
        nudged = False

        for turn in range(1, self.max_turns + 1):
            # Rebuilt before *every* call so date and profile are never stale.
            system = f"{AGENT_SYSTEM_PROMPT}\n\n{live_state(self.clock, self.profile_path)}"
            resp = self.provider.chat(system, messages, self.tools.specs())

            if resp.tool_calls:
                messages.append(Message("assistant", resp.text, tool_calls=list(resp.tool_calls)))
                for call in resp.tool_calls:
                    result, t = self._execute(call, ctx)
                    trace.append(t)
                    messages.append(Message(
                        "tool", json.dumps(result, ensure_ascii=False, default=str),
                        tool_call_id=call.id, name=call.name,
                    ))  # fmt: skip
                continue

            text = resp.text.strip()
            if text.startswith(NOT_FOUND):
                return AgentResult(text, [], ledger.all(), trace, turn, "not_found")
            markers = {int(n) for n in _CITE.findall(text)}
            valid = [c for n in sorted(markers) if (c := ledger.get(n))]
            if valid or (not ledger and not markers):
                return AgentResult(text, valid, ledger.all(), trace, turn, "answer")
            if not nudged:
                nudged = True
                messages += [Message("assistant", text), Message("user", CITATION_NUDGE)]
                continue
            return AgentResult(COULDNT_VERIFY, [], ledger.all(), trace, turn, "unverified")

        return AgentResult(STEP_LIMIT, [], ledger.all(), trace, self.max_turns, "max_turns")

    def _execute(self, call: ToolCall, ctx: ToolContext) -> tuple[dict, ToolTrace]:
        tool = self.tools.get(call.name)
        verdict = classify(call.name, tool.effect if tool else None, call.arguments)

        def done(outcome: str, result: dict) -> tuple[dict, ToolTrace]:
            return result, ToolTrace(call.name, call.arguments, verdict.decision, outcome, result)

        if verdict.decision is Decision.BLOCK:
            return done("blocked", {"blocked": True, "reason": verdict.reason})
        if verdict.decision is Decision.ASK and not self.confirm(call, verdict):
            return done("denied", {"denied": True, "reason": "The student did not approve this."})
        try:
            args = validate_args(tool.spec.parameters, call.arguments)
        except ToolArgumentError as exc:
            return done("error", {"error": f"invalid arguments: {exc}"})
        try:
            return done("ok", tool.fn(args, ctx))
        except Exception as exc:  # contain tool failures; the model sees the error
            log.warning("tool %s failed: %s", call.name, exc)
            return done("error", {"error": f"{type(exc).__name__}: {exc}"})
