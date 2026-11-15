"""Shared test helpers (importable, unlike conftest)."""

from jarvis.rag.citations import SourceLedger
from jarvis.tools.base import ToolContext, validate_args


def run_tool(registry, name: str, ctx: ToolContext | None = None, **args):
    """Run one tool directly (bypassing the agent) and return (result, ctx)."""
    tool = registry.get(name)
    ctx = ctx or ToolContext(ledger=SourceLedger())
    return tool.fn(validate_args(tool.spec.parameters, args), ctx), ctx
