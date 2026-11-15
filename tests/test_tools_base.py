import pytest

from jarvis.llm.base import ToolSpec
from jarvis.tools.base import Effect, Tool, ToolArgumentError, ToolRegistry, validate_args

SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 2, "maxLength": 20},
        "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "doc_type": {"type": "string", "enum": ["circular", "scholarship"]},
        "flag": {"type": "boolean"},
        "score": {"type": "number"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def test_defaults_applied_and_values_kept():
    assert validate_args(SCHEMA, {"query": "fee", "score": 1}) == {
        "query": "fee",
        "k": 5,
        "score": 1,
    }


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        ({}, "missing"),
        ({"query": "fee", "bogus": 1}, "unexpected"),
        ({"query": 3}, "query"),
        ({"query": "fee", "k": True}, "k"),  # bool is not an integer here
        ({"query": "fee", "k": 2.0}, "k"),
        ({"query": "fee", "k": 0}, "k"),
        ({"query": "fee", "k": 11}, "k"),
        ({"query": "fee", "doc_type": "meme"}, "doc_type"),
        ({"query": "f"}, "query"),
        ({"query": "x" * 21}, "query"),
        ({"query": "fee", "flag": "yes"}, "flag"),
    ],
)
def test_invalid_args(args, msg):
    with pytest.raises(ToolArgumentError, match=msg):
        validate_args(SCHEMA, args)


def test_non_dict_args():
    with pytest.raises(ToolArgumentError):
        validate_args(SCHEMA, ["query"])


def _tool(name, effect):
    return Tool(ToolSpec(name, "d", {"type": "object", "properties": {}}), effect, lambda a, c: {})


def test_registry_refuses_external_tools_and_duplicates():
    with pytest.raises(ValueError, match="external"):
        ToolRegistry([_tool("fetch", Effect.EXTERNAL)])
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([_tool("a", Effect.READ), _tool("a", Effect.READ)])


def test_create_tools_exposes_exactly_the_four_tools(tools):
    assert {t.name: t.effect for t in tools} == {
        "search_docs": Effect.READ,
        "check_eligibility": Effect.READ,
        "deadline_tracker": Effect.READ,
        "set_reminder": Effect.LOCAL_WRITE,
    }
    assert [s.name for s in tools.specs()] == [t.name for t in tools]
    assert tools.get("nope") is None
