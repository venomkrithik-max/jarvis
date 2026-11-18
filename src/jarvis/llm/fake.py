"""Deterministic offline provider.

Two modes:
- scripted: FakeProvider(script=[...]) replays LLMResponses (or callables that build one),
  so tests can drive the agent through exact tool-call sequences.
- default: a tiny heuristic "model". It routes a question to a tool, then answers
  extractively from the tool results with [n] citations. Good enough for offline demos.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from jarvis.llm.base import LLMResponse, Message, ToolCall, ToolSpec
from jarvis.prompts import NOT_FOUND, SEARCH_NUDGE, is_nudge

__all__ = ["NOT_FOUND", "OFFLINE_GENERAL", "FakeProvider", "ScriptExhaustedError", "tool_call"]

OFFLINE_GENERAL = (
    "(Offline test provider: no general knowledge. Run `jarvis key set` and set "
    "JARVIS_LLM_PROVIDER=gemini in .env for real answers.)"
)

ScriptStep = LLMResponse | Callable[[str, list[Message], list[ToolSpec]], LLMResponse]

_ids = itertools.count(1)
_SOURCE_BLOCK = re.compile(r"^\[(\d+)\]([^\n]*)\n(.*?)(?=^\[\d+\]|\Z)", re.M | re.S)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {"a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "be",
     "what", "when", "who", "how", "which", "do", "does", "i", "my", "me", "can", "there", "any",
     "tell", "about"}
)  # fmt: skip


def tool_call(name: str, **arguments) -> LLMResponse:
    """Script helper: a response consisting of one tool call."""
    return LLMResponse(
        tool_calls=[ToolCall(id=f"call_{next(_ids)}", name=name, arguments=arguments)]
    )


class ScriptExhaustedError(AssertionError):
    pass


@dataclass
class ChatCall:
    system: str
    messages: list[Message]
    tools: list[ToolSpec]


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def extractive_answer(blocks: list[tuple[int, str, str]], question: str) -> str:
    """Pick the two most question-relevant sentences from (n, header, body) blocks."""
    q = _words(question)
    sentences = [
        (n, _words(header), s.strip())
        for n, header, body in blocks
        for s in re.split(r"(?<=[.!?])\s+|\n+", body)
        if s.strip()
    ]
    # IDF-style weighting: a question word that appears in few sentences is more telling.
    df: dict[str, int] = {}
    for _, _, sent in sentences:
        for w in _words(sent) & q:
            df[w] = df.get(w, 0) + 1
    scored = []
    # Words already in the source title are topic words ("merit scholarship"), not the
    # answer-bearing ones ("income"), so they count for less.
    for n, header, sent in sentences:
        score = sum((0.25 if w in header else 1.0) / df[w] for w in _words(sent) & q)
        if score:
            scored.append((score, -n, sent))
    if not scored:
        return NOT_FOUND
    scored.sort(reverse=True)
    return " ".join(f"{sent} [{-neg}]" for _, neg, sent in scored[:2])


class FakeProvider:
    name = "fake"

    def __init__(self, script: Iterable[ScriptStep] | None = None) -> None:
        self._script = list(script) if script is not None else None
        self.calls: list[ChatCall] = []

    def __repr__(self) -> str:
        return f"FakeProvider({'scripted' if self._script is not None else 'heuristic'})"

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        tools = list(tools or [])
        self.calls.append(ChatCall(system, list(messages), tools))
        if self._script is not None:
            if not self._script:
                raise ScriptExhaustedError(f"script exhausted at call {len(self.calls)}")
            step = self._script.pop(0)
            return step(system, messages, tools) if callable(step) else step
        return self._default(messages, tools)

    # ---- heuristic mode ---------------------------------------------------------------------

    def _default(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        last = messages[-1] if messages else Message("user")
        question = next(
            (m.content for m in reversed(messages)
             if m.role == "user" and not is_nudge(m.content)),
            "",
        )  # fmt: skip
        if last.role == "tool" or (is_nudge(last.content) and last.content != SEARCH_NUDGE):
            return LLMResponse(text=self._answer_from_tools(messages, question))
        names = {t.name for t in tools}
        if names:
            return self._route(question, names)
        if "\nQuestion:" not in last.content:  # general-knowledge request
            return LLMResponse(text=OFFLINE_GENERAL)
        # Plain RAG prompt: "Sources:\n\n[1] ...\n\nQuestion: ..."
        sources, _, q = last.content.rpartition("\nQuestion:")
        blocks = [(int(n), h, b) for n, h, b in _SOURCE_BLOCK.findall(sources)]
        return LLMResponse(text=extractive_answer(blocks, q))

    @staticmethod
    def _route(question: str, names: set[str]) -> LLMResponse:
        q = question.lower()
        if "check_eligibility" in names and re.search(r"eligib|qualify|can i apply", q):
            return tool_call("check_eligibility", scheme=question)
        if "set_reminder" in names and "remind" in q and (d := re.search(r"\d{4}-\d{2}-\d{2}", q)):
            return tool_call("set_reminder", text=question, due=d.group(0))
        if "deadline_tracker" in names and re.search(r"deadline|\bdue\b|last date|upcoming", q):
            return tool_call("deadline_tracker")  # no topic: scan everything
        if "search_docs" in names:
            return tool_call("search_docs", query=question)
        return LLMResponse(text=NOT_FOUND)

    @staticmethod
    def _answer_from_tools(messages: list[Message], question: str) -> str:
        summaries: list[str] = []
        blocks: list[tuple[int, str, str]] = []
        for m in messages:
            if m.role != "tool":
                continue
            data = json.loads(m.content)
            if data.get("summary"):
                summaries.append(data["summary"])
            for r in data.get("results", []):
                blocks.append((r["n"], r.get("title", ""), r["text"]))
            for key in ("blocked", "denied", "error"):
                if data.get(key):
                    summaries.append(f"I couldn't do that: {data.get('reason') or data['error']}")
        if summaries:
            return " ".join(summaries)
        return extractive_answer(blocks, question)
