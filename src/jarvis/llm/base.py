"""Provider-agnostic LLM interface with tool calling.

Real providers translate these types to/from their own wire formats. `raw` carries a provider's
opaque per-turn state (e.g. Gemini thought signatures) so it can be sent back unchanged.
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
    raw: Any = None  # assistant turns: provider-specific parts to replay verbatim


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider-specific; copy into the assistant Message for the next call


class ProviderError(RuntimeError):
    """A provider failed in a way the user should see as a plain message (no traceback).

    The message is the one line shown; `kind` names the cause (e.g. quota_daily) and `detail`
    holds the raw error for data/errors.log (jarvis.errors), never for the screen."""

    def __init__(self, message: str, *, kind: str = "", detail: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.detail = detail or message


PROVIDERS = ("fake", "gemini", "local")


class LLMProvider(Protocol):
    name: str

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse: ...


def get_provider(name: str) -> LLMProvider:
    if name == "fake":
        from jarvis.llm.fake import FakeProvider

        return FakeProvider()
    if name == "gemini":
        from jarvis.llm.gemini import GeminiProvider

        return GeminiProvider.from_env()
    if name == "local":
        from jarvis.llm.local import LocalProvider

        return LocalProvider.from_env()
    raise ValueError(f"Unknown LLM provider {name!r} (choose one of: {', '.join(PROVIDERS)})")
