"""Personal-mode write tools over the memory store. LOCAL_WRITE: the safety policy asks the user
to confirm each one. Not part of create_tools(), so they are never exposed over MCP."""

from __future__ import annotations

from jarvis.llm.base import ToolSpec
from jarvis.memory import MemoryStore
from jarvis.tools.base import Effect, Tool, ToolContext

_TEXT = {"type": "string", "minLength": 1, "maxLength": 500}


def make_memory_tools(store: MemoryStore) -> list[Tool]:
    def save_note(args: dict, ctx: ToolContext) -> dict:
        e = store.add("note", args["text"])
        return {"ok": True, "id": e.id, "text": e.text}

    def add_task(args: dict, ctx: ToolContext) -> dict:
        from datetime import datetime

        due = datetime.fromisoformat(args["due"]) if args.get("due") else None
        e = store.add("task", args["text"], due=due)
        return {"ok": True, "id": e.id, "text": e.text, "due": e.due}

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
