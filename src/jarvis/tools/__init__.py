"""Tool factory. Everything a tool needs is injected, so tests can swap in fakes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from jarvis.clock import Clock
from jarvis.rag.store import Hit, VectorStore
from jarvis.tools.base import ToolRegistry
from jarvis.tools.reminders import ReminderStore, make_reminder_tool
from jarvis.tools.search import make_search_tool


def create_tools(
    store: VectorStore,
    clock: Clock,
    *,
    reminders_path: Path,
    max_distance: float | None = 0.8,
    allow: Callable[[Hit], bool] | None = None,
) -> ToolRegistry:
    return ToolRegistry([
        make_search_tool(store, max_distance, allow),
        make_reminder_tool(ReminderStore(reminders_path, clock)),
    ])  # fmt: skip
