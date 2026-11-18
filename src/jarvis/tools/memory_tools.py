"""Personal-mode write tools over the memory store. LOCAL_WRITE: the safety policy asks the user
to confirm each one. Not part of create_tools(), so they are never exposed over MCP."""

from __future__ import annotations

from jarvis.llm.base import ToolSpec
from jarvis.memory import MemoryStore
from jarvis.tools.base import Effect, Tool, ToolContext

_TEXT = {"type": "string", "minLength": 1, "maxLength": 500}


def make_memory_tools(store: MemoryStore) -> list[Tool]:
    def save_note(args: dict, ctx: ToolContext) -> dict:
        e, merged = store.save("note", args["text"])
        status = "Updated your existing note" if merged else "Noted"
        return {"ok": True, "id": e.id, "text": e.text, "merged": merged, "status": status}

    def add_task(args: dict, ctx: ToolContext) -> dict:
        from datetime import datetime

        due = datetime.fromisoformat(args["due"]) if args.get("due") else None
        e, merged = store.save("task", args["text"], due=due)
        status = "Updated your existing task" if merged else "Task added"
        return {"ok": True, "id": e.id, "text": e.text, "due": e.due, "merged": merged,
                "status": status}  # fmt: skip

    def complete_task(args: dict, ctx: ToolContext) -> dict:
        if not store.complete(args["id"]):
            raise ValueError(f"no open task with id {args['id']!r}")
        return {"ok": True, "id": args["id"]}

    return [
        Tool(ToolSpec("save_note", "Save a personal note in the local memory file.", {
            "type": "object", "properties": {"text": {**_TEXT, "description": "The note."}},
            "required": ["text"], "additionalProperties": False}),
            Effect.LOCAL_WRITE, save_note),
        Tool(ToolSpec("add_task", "Add a task to the local to-do list.", {
            "type": "object", "properties": {
                "text": {**_TEXT, "description": "The task."},
                "due": {"type": "string", "description": "Optional ISO datetime (IST)."}},
            "required": ["text"], "additionalProperties": False}),
            Effect.LOCAL_WRITE, add_task),
        Tool(ToolSpec("complete_task", "Mark a local task as done.", {
            "type": "object", "properties": {"id": {"type": "string", "minLength": 4,
                                                    "maxLength": 12, "description": "Task id."}},
            "required": ["id"], "additionalProperties": False}),
            Effect.LOCAL_WRITE, complete_task),
    ]  # fmt: skip
