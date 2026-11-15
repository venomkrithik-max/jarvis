"""Provider-agnostic LLM interface. Step 1 only needs plain completion;
tool calling is added with the agent in step 2. Real providers come in step 5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, messages: list[Message]) -> str: ...


def get_provider(name: str) -> LLMProvider:
    if name == "fake":
        from jarvis.llm.fake import FakeProvider

        return FakeProvider()
    raise ValueError(f"Unknown LLM provider {name!r}. Only 'fake' exists until step 5.")
