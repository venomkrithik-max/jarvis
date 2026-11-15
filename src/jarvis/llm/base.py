"""Provider-agnostic LLM interface with tool calling.

Real providers (step 5) translate these types to/from their own wire formats.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant turns
    tool_call_id: str | None = None  # tool turns
    name: str | None = None  # tool turns: which tool produced this


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse: ...


def get_provider(name: str) -> LLMProvider:
    if name == "fake":
        from jarvis.llm.fake import FakeProvider

        return FakeProvider()
    raise ValueError(f"Unknown LLM provider {name!r}. Only 'fake' exists until step 5.")
