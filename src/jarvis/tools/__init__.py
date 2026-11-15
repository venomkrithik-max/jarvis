"""Tool factory. Everything a tool needs is injected, so tests can swap in fakes."""

from __future__ import annotations

from pathlib import Path

from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider
from jarvis.rag.store import VectorStore
from jarvis.tools.base import ToolRegistry
from jarvis.tools.deadlines import make_deadline_tool
from jarvis.tools.eligibility import make_eligibility_tool
from jarvis.tools.reminders import ReminderStore, make_reminder_tool
from jarvis.tools.search import make_search_tool


def create_tools(
    store: VectorStore,
    clock: Clock,
    llm: LLMProvider | None,
    *,
    profile_path: Path,
    reminders_path: Path,
    max_distance: float | None = 0.8,
) -> ToolRegistry:
    return ToolRegistry([
        make_search_tool(store, max_distance),
        make_eligibility_tool(store, llm, profile_path, max_distance),
        make_deadline_tool(store, clock, max_distance),
        make_reminder_tool(ReminderStore(reminders_path, clock)),
    ])  # fmt: skip
