"""The agent: a bounded tool-calling loop with live state, safety policy and citation checks."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from jarvis.agent.executor import Confirm, ToolTrace, deny_all, execute_tool_call
from jarvis.clock import Clock, late_night
from jarvis.llm.base import LLMProvider, Message
from jarvis.prompts import (
    AGENT_SYSTEM_PROMPT,
    CITATION_NUDGE,
    CLAIM_NUDGE,
    COULDNT_VERIFY,
    INVALID_CITATION_NOTE,
    INVALID_CITATION_NUDGE,
    NOT_FOUND,
    NOT_FROM_DOCS_LABEL,
    NOT_SURE,
    SEARCH_NUDGE,
    STEP_LIMIT,
)
from jarvis.rag.citations import (
    Citation,
    SourceLedger,
    cited_numbers,
    format_markers,
    strip_markers,
)
from jarvis.rag.claims import unsupported_facts
from jarvis.tools.base import ToolContext, ToolRegistry

log = logging.getLogger(__name__)

__all__ = [
    "Agent", "AgentResult", "Confirm", "ToolTrace", "deny_all", "live_state", "needs_facts",
]  # fmt: skip

# Greetings, thanks and "what can you do": the only things answered without the documents.
_SMALL_TALK = re.compile(
    r"^\s*(?:hi|hello|hey|hiya|namaste|thanks|thank you|thx|ok|okay|bye|good (?:morning|"
    r"afternoon|evening|night)|who are you|what can you do|what do you do|how are you)"
    r"(?:\s+(?:jarvis|there|so much|a lot|again))?[\s!.?,]*$",
    re.I,
)


def needs_facts(question: str) -> bool:
    """Anything but small talk is treated as needing facts from the documents."""
    return not _SMALL_TALK.match(question)


@dataclass
class AgentResult:
    text: str
    citations: list[Citation]  # valid sources the answer actually cites
    sources: list[Citation]  # everything retrieved during the run
    trace: list[ToolTrace] = field(default_factory=list)
    turns: int = 0
    stop_reason: str = "answer"  # answer | not_found | unverified | unsure | ungrounded | max_turns
    invalid_citations: list[int] = field(default_factory=list)  # [n] markers stripped from text


def live_state(clock: Clock) -> str:
    """Date and time only. No profile, memory or other personal data goes in the prompt."""
    now = clock.now()
    late = ""
    if late_night(now):  # 4 am turnover: at 1 am the user's "tomorrow" is today's date
        late = (
            f'\nnote: it is after midnight, so the user\'s "tomorrow" most likely means '
            f'{now:%A %Y-%m-%d} (today\'s date) and "tonight" means the night now ending'
        )
    return (f"<live_state>\ntoday: {now:%Y-%m-%d} ({now:%A}), local time {now:%H:%M} IST{late}"
            "\n</live_state>")  # fmt: skip


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        clock: Clock,
        *,
        max_turns: int = 8,
        confirm: Confirm = deny_all,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.provider = provider
        self.tools = tools
        self.clock = clock
        self.max_turns = max_turns
        self.confirm = confirm

    def run(self, question: str, history: list[Message] | None = None) -> AgentResult:
        ledger = SourceLedger()
        ctx = ToolContext(ledger=ledger)
        messages = [*(history or []), Message("user", question)]
        trace: list[ToolTrace] = []
        nudged = False  # citation nudge used
        search_nudged = False  # "use the documents" nudge used
        claim_nudged = False  # "that code/date/number isn't in your sources" nudge used

        for turn in range(1, self.max_turns + 1):
            # Rebuilt before *every* call so the date is never stale.
            system = f"{AGENT_SYSTEM_PROMPT}\n\n{live_state(self.clock)}"
            resp = self.provider.chat(system, messages, self.tools.specs())

            if resp.tool_calls:
                messages.append(Message(
                    "assistant", resp.text, tool_calls=list(resp.tool_calls), raw=resp.raw
                ))  # fmt: skip
                for call in resp.tool_calls:
                    result, t = execute_tool_call(self.tools, call, ctx, self.confirm)
                    trace.append(t)
                    messages.append(Message(
                        "tool", json.dumps(result, ensure_ascii=False, default=str),
                        tool_call_id=call.id, name=call.name,
                    ))  # fmt: skip
                continue

            text = resp.text.strip()
            if text.startswith(NOT_FOUND):
                return AgentResult(text, [], ledger.all(), trace, turn, "not_found")
            markers = cited_numbers(text)
            valid = [c for n in sorted(markers) if (c := ledger.get(n))]
            invalid = [n for n in markers if ledger.get(n) is None]

            if not markers and not ledger:
                # Nothing retrieved and nothing cited.
                if not trace and not search_nudged and needs_facts(question):
                    search_nudged = True
                    messages += [
                        Message("assistant", text, raw=resp.raw),
                        Message("user", SEARCH_NUDGE),
                    ]
                    continue
                if search_nudged:  # told to use the documents and still has no sources
                    labelled = f"{NOT_FROM_DOCS_LABEL}\n\n{text}"
                    return AgentResult(labelled, [], [], trace, turn, "ungrounded")
                return AgentResult(text, [], [], trace, turn, "answer")  # small talk / actions

            if valid and not invalid:
                cited = [ledger.text(c.n) for c in valid]
                extra = f"{question}\n{live_state(self.clock)}"
                if not (missing := unsupported_facts(text, cited, extra)):
                    return AgentResult(text, valid, ledger.all(), trace, turn, "answer")
                facts = ", ".join(missing)
                if not claim_nudged:
                    claim_nudged = True
                    messages += [Message("assistant", text, raw=resp.raw),
                                 Message("user", CLAIM_NUDGE.format(facts=facts))]  # fmt: skip
                    continue
                return AgentResult(NOT_SURE.format(facts=facts), [], ledger.all(), trace, turn,
                                   "unsure")  # fmt: skip
            if not nudged:
                nudged = True
                nudge = (
                    INVALID_CITATION_NUDGE.format(markers=format_markers(invalid))
                    if valid else CITATION_NUDGE
                )  # fmt: skip
                messages += [Message("assistant", text, raw=resp.raw), Message("user", nudge)]
                continue
            if valid:  # keep the verified part, strip and flag the rest
                cleaned = strip_markers(text, set(invalid))
                note = INVALID_CITATION_NOTE.format(markers=format_markers(invalid))
                return AgentResult(
                    f"{cleaned}\n\n{note}", valid, ledger.all(), trace, turn, "answer", invalid
                )
            return AgentResult(COULDNT_VERIFY, [], ledger.all(), trace, turn, "unverified")

        return AgentResult(STEP_LIMIT, [], ledger.all(), trace, self.max_turns, "max_turns")
