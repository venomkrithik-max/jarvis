"""Tool factory. Everything a tool needs is injected, so tests can swap in fakes."""

from __future__ import annotations

from pathlib import Path

from jarvis.clock import Clock
from jarvis.rag.store import VectorStore
from jarvis.tools.base import ToolRegistry
from jarvis.tools.reminders import ReminderStore, make_reminder_tool
from jarvis.tools.search import make_search_tool


def create_tools(
    store: VectorStore,
    clock: Clock,
    *,
    reminders_path: Path,
    max_distance: float | None = 0.8,
) -> ToolRegistry:
    return ToolRegistry([
        make_search_tool(store, max_distance),
        make_reminder_tool(ReminderStore(reminders_path, clock)),
    ])  # fmt: skip
