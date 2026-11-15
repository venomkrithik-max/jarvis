"""Tool definitions, a minimal JSON-Schema argument validator, and the registry."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from jarvis.llm.base import ToolSpec
from jarvis.rag.citations import SourceLedger


class Effect(StrEnum):
    READ = "read"  # reads local data only
    LOCAL_WRITE = "local_write"  # changes files on this machine
    EXTERNAL = "external"  # would reach outside the machine; never registrable


@dataclass
class ToolContext:
    ledger: SourceLedger


ToolFn = Callable[[dict[str, Any], ToolContext], dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    effect: Effect
    fn: ToolFn

    @property
    def name(self) -> str:
        return self.spec.name


class ToolArgumentError(ValueError):
    pass


_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_args(schema: dict[str, Any], args: Any) -> dict[str, Any]:
    """Validate against the JSON-Schema subset our tools use; return args with defaults applied."""
    if not isinstance(args, dict):
        raise ToolArgumentError("arguments must be a JSON object")
    props: dict[str, dict] = schema.get("properties", {})
    if schema.get("additionalProperties") is False and (extra := sorted(set(args) - set(props))):
        raise ToolArgumentError(f"unexpected argument(s): {', '.join(extra)}")
    if missing := [k for k in schema.get("required", []) if k not in args]:
        raise ToolArgumentError(f"missing required argument(s): {', '.join(missing)}")

    out: dict[str, Any] = {}
    for name, spec in props.items():
        if name not in args:
            if "default" in spec:
                out[name] = spec["default"]
            continue
        value = args[name]
        kind = spec.get("type")
        if kind:
            numeric = kind in ("integer", "number")
            if (numeric and isinstance(value, bool)) or not isinstance(value, _TYPES[kind]):
                raise ToolArgumentError(f"{name} must be of type {kind}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolArgumentError(f"{name} must be one of {spec['enum']}")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolArgumentError(f"{name} must be >= {spec['minimum']}")
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolArgumentError(f"{name} must be <= {spec['maximum']}")
        if "minLength" in spec and len(value) < spec["minLength"]:
            raise ToolArgumentError(f"{name} must be at least {spec['minLength']} characters")
        if "maxLength" in spec and len(value) > spec["maxLength"]:
            raise ToolArgumentError(f"{name} must be at most {spec['maxLength']} characters")
        out[name] = value
    return out


class ToolRegistry:
    def __init__(self, tools: list[Tool] | tuple[Tool, ...] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.effect is Effect.EXTERNAL:
            raise ValueError(f"{tool.name}: tools with external effects are not allowed")
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())
