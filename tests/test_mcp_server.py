"""MCP server tests over the SDK's in-memory client (offline: FakeProvider + fixture docs)."""

import json

import mcp_types as types
import pytest
from mcp import Client

from jarvis.llm.base import ToolSpec
from jarvis.mcp_server import ConfirmationTokens, build_server
from jarvis.tools import create_tools
from jarvis.tools.base import Effect, Tool, ToolRegistry
from jarvis.tools.reminders import ReminderStore

pytestmark = pytest.mark.anyio

REMINDER = {"text": "Pay exam fee", "due": "2026-11-19"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def call(server, name, args, **client_kw) -> types.CallToolResult:
    async with Client(server, **client_kw) as client:
        return await client.call_tool(name, args)


def payload(res: types.CallToolResult) -> dict:
    assert not res.is_error, res.content[0].text
    data = json.loads(res.content[0].text)
    assert data == res.structured_content  # text mirrors structured content (spec SHOULD)
    return data


def error_text(res: types.CallToolResult) -> str:
    assert res.is_error
    text = res.content[0].text
    assert "Traceback" not in text and 'File "' not in text
    return text


def saved(tmp_path, clock):
    return [r.text for r in ReminderStore(tmp_path / "reminders.json", clock).list()]


def answer(action="accept", confirm=True, log=None):
    async def callback(context, params):
        if log is not None:
            log.append(params.message)
        content = {"confirm": confirm} if action == "accept" else None
        return types.ElicitResult(action=action, content=content)

    return callback


# ---- listing --------------------------------------------------------------------------------


async def test_lists_the_four_tools_with_schemas_from_toolspec(tools):
    async with Client(build_server(tools)) as client:
        listed = {t.name: t for t in (await client.list_tools()).tools}
    assert set(listed) == {"search_docs", "check_eligibility", "deadline_tracker", "set_reminder"}
    for tool in tools:
        assert listed[tool.name].input_schema == tool.spec.parameters
        assert listed[tool.name].description == tool.spec.description
    assert listed["search_docs"].annotations.read_only_hint is True
    assert listed["set_reminder"].annotations.read_only_hint is False
    assert all(t.annotations.open_world_hint is False for t in listed.values())
    assert all(t.annotations.destructive_hint is False for t in listed.values())


async def test_blocked_tools_are_hidden_and_refused():
    sneaky = Tool(
        ToolSpec("submit_form", "Submits a form somewhere.", {"type": "object"}),
        Effect.READ,
        lambda args, ctx: {"submitted": True},
    )
    server = build_server(ToolRegistry([sneaky]))
    async with Client(server) as client:
        assert (await client.list_tools()).tools == []
        res = await client.call_tool("submit_form", {})
    assert "safety policy" in error_text(res)


# ---- one call per tool, with citations ------------------------------------------------------


async def test_search_docs_carries_citations(tools):
    data = payload(await call(build_server(tools), "search_docs", {"query": "examination fee"}))
    top = data["citations"][0]
    assert top["n"] == 1 and top["title"].startswith("SAMPLE CIRCULAR")
    assert top["url"] == "https://example.org/circulars/exam-fee"
    assert top["source"] == "sample_circular.txt" and top["page"] is None
    assert {r["n"] for r in data["results"]} <= {c["n"] for c in data["citations"]}


async def test_pdf_citations_have_page_numbers(tools):
    data = payload(
        await call(
            build_server(tools), "search_docs", {"query": "internship stipend per month", "k": 1}
        )
    )
    assert data["citations"] == [
        {
            "n": 1,
            "title": "Example Summer Research Internship",
            "url": None,
            "source": "sample_internship.pdf",
            "page": 2,
        }
    ]


async def test_check_eligibility(tools):
    data = payload(
        await call(
            build_server(tools), "check_eligibility", {"scheme": "Example Merit Scholarship"}
        )
    )
    assert data["verdict"] == "meets_listed_criteria"
    cited = {c["n"]: c for c in data["citations"]}
    assert all(
        cited[r["cite"]]["url"] == "https://example.org/scholarships/merit-2026"
        for r in data["reasons"]
    )


async def test_deadline_tracker(tools):
    data = payload(await call(build_server(tools), "deadline_tracker", {}))
    assert [d["date"] for d in data["deadlines"]][:2] == ["2026-11-20", "2026-11-27"]
    assert {c["source"] for c in data["citations"]} == {
        "sample_circular.txt",
        "sample_scholarship.html",
        "sample_internship.pdf",
    }


# ---- set_reminder and confirmation ----------------------------------------------------------


async def test_set_reminder_asks_then_writes_locally(tools, tmp_path, clock):
    prompts = []
    data = payload(
        await call(
            build_server(tools), "set_reminder", REMINDER, elicitation_callback=answer(log=prompts)
        )
    )
    assert data["reminder"]["text"] == "Pay exam fee" and data["citations"] == []
    assert len(prompts) == 1 and "set_reminder" in prompts[0] and "Pay exam fee" in prompts[0]
    assert saved(tmp_path, clock) == ["Pay exam fee"]


async def test_legacy_protocol_clients_are_asked_over_the_back_channel(tools, tmp_path, clock):
    res = await call(
        build_server(tools), "set_reminder", REMINDER, elicitation_callback=answer(), mode="legacy"
    )
    payload(res)
    assert saved(tmp_path, clock) == ["Pay exam fee"]


@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize(
    "reply", [answer("decline"), answer("cancel"), answer("accept", confirm=False)]
)
async def test_declined_confirmation_writes_nothing(tools, tmp_path, clock, reply, mode):
    res = await call(
        build_server(tools), "set_reminder", REMINDER, elicitation_callback=reply, mode=mode
    )
    assert "Not confirmed" in error_text(res)
    assert saved(tmp_path, clock) == []


async def test_unanswered_prompt_times_out_and_writes_nothing(tools, tmp_path, clock):
    """A client that advertises elicitation but never shows the prompt must not hang the call."""
    import anyio

    async def never_answers(context, params):
        await anyio.sleep_forever()

    with anyio.fail_after(10):
        res = await call(
            build_server(tools, confirm_timeout_s=0.2), "set_reminder", REMINDER,
            elicitation_callback=never_answers, mode="legacy",
        )  # fmt: skip
    text = error_text(res)
    assert "No answer" in text and "JARVIS_MCP_CONFIRM=client" in text
    assert saved(tmp_path, clock) == []


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_client_without_prompts_gets_a_clear_error(tools, tmp_path, clock, mode):
    res = await call(build_server(tools), "set_reminder", REMINDER, mode=mode)
    assert "JARVIS_MCP_CONFIRM" in error_text(res)
    assert saved(tmp_path, clock) == []


async def test_confirm_mode_client_relies_on_the_clients_own_approval(tools, tmp_path, clock):
    payload(await call(build_server(tools, confirm_mode="client"), "set_reminder", REMINDER))
    assert saved(tmp_path, clock) == ["Pay exam fee"]


async def test_confirm_mode_deny_never_prompts(tools, tmp_path, clock):
    prompts = []
    res = await call(
        build_server(tools, confirm_mode="deny"),
        "set_reminder",
        REMINDER,
        elicitation_callback=answer(log=prompts),
    )
    assert "disabled" in error_text(res) and prompts == []
    assert saved(tmp_path, clock) == []


async def test_forged_confirmation_state_is_rejected(tools, tmp_path, clock):
    prompts = []
    yes = {"confirm": types.ElicitResult(action="accept", content={"confirm": True})}
    async with Client(build_server(tools), elicitation_callback=answer(log=prompts)) as client:
        res = await client.call_tool(
            "set_reminder", REMINDER, input_responses=yes, request_state="forged"
        )
    assert "invalid or expired" in error_text(res) and prompts == []
    assert saved(tmp_path, clock) == []


async def test_invalid_reminder_args_fail_before_prompting(tools):
    prompts = []
    res = await call(
        build_server(tools), "set_reminder", {"text": "x"}, elicitation_callback=answer(log=prompts)
    )
    assert "Invalid arguments" in error_text(res) and prompts == []


def test_confirmation_tokens_bind_tool_args_and_expiry():
    now = [1_000_000.0]
    tokens = ConfirmationTokens(secret=b"k", ttl_s=60, now=lambda: now[0])
    token = tokens.issue("set_reminder", REMINDER)
    assert tokens.verify("set_reminder", REMINDER, token)
    assert not tokens.verify("set_reminder", {**REMINDER, "due": "2026-12-01"}, token)
    assert not tokens.verify("search_docs", REMINDER, token)
    assert not tokens.verify("set_reminder", REMINDER, "garbage")
    assert not ConfirmationTokens(secret=b"other").verify("set_reminder", REMINDER, token)
    now[0] += 61
    assert not tokens.verify("set_reminder", REMINDER, token)


# ---- errors ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "detail"),
    [({}, "missing"), ({"query": "fee", "bogus": 1}, "bogus"), ({"query": "fee", "k": 99}, "k")],
)
async def test_bad_input_gives_clear_errors(tools, args, detail):
    text = error_text(await call(build_server(tools), "search_docs", args))
    assert text.startswith("Invalid arguments for search_docs") and detail in text


async def test_unknown_tool(tools):
    text = error_text(await call(build_server(tools), "launch_rocket", {}))
    assert "Unknown tool" in text and "search_docs" in text


async def test_tool_failure_is_a_message_not_a_traceback(tools):
    res = await call(
        build_server(tools, confirm_mode="client"),
        "set_reminder",
        {"text": "late", "due": "2020-01-01"},
    )
    assert "in the past" in error_text(res)


async def test_no_relevant_chunks(indexed_store, clock, profile_path, tmp_path):
    strict = create_tools(
        indexed_store,
        clock,
        None,
        profile_path=profile_path,
        reminders_path=tmp_path / "r.json",
        max_distance=0.5,
    )
    server = build_server(strict)
    nonsense = "quantum chromodynamics lattice gauge"
    text = error_text(await call(server, "search_docs", {"query": nonsense}))
    assert "No relevant documents" in text and nonsense in text
    text = error_text(await call(server, "check_eligibility", {"scheme": nonsense}))
    assert "No indexed document" in text


async def test_no_fetch_tool_is_ever_exposed(tools):
    async with Client(build_server(tools)) as client:
        names = [t.name for t in (await client.list_tools()).tools]
    assert not any("fetch" in n or "url" in n for n in names)


# ---- the real console script over stdio -----------------------------------------------------


async def test_jarvis_mcp_console_script_over_stdio(raw_dir, tmp_path):
    """Spawn `jarvis-mcp` as a subprocess (hash embedder, fixture docs) and talk stdio to it."""
    import shutil
    import sys
    from pathlib import Path

    from mcp.client.stdio import StdioServerParameters

    from jarvis.ingest.pipeline import ingest_dir
    from jarvis.rag.embeddings import HashEmbedder
    from jarvis.rag.store import VectorStore

    data = tmp_path / "data"
    shutil.copytree(raw_dir, data / "raw")
    ingest_dir(data / "raw", VectorStore(data / "chroma", HashEmbedder(), "student_docs"))

    script = Path(sys.executable).parent / "jarvis-mcp"
    params = StdioServerParameters(
        command=str(script),
        env={
            "JARVIS_DATA_DIR": str(data),
            "JARVIS_EMBEDDER": "hash",
            "JARVIS_MAX_DISTANCE": "2",
            "PATH": "/usr/bin:/bin",
        },
        cwd=str(tmp_path),
    )
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        res = await client.call_tool("search_docs", {"query": "examination fee", "k": 1})
    assert names == {"search_docs", "check_eligibility", "deadline_tracker", "set_reminder"}
    assert payload(res)["citations"][0]["source"] == "sample_circular.txt"


def test_confirm_mode_setting(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.delenv("JARVIS_MCP_CONFIRM", raising=False)
    assert Settings.from_env().mcp_confirm == "elicit"
    monkeypatch.setenv("JARVIS_MCP_CONFIRM", "sometimes")
    with pytest.raises(ValueError, match="JARVIS_MCP_CONFIRM"):
        Settings.from_env()


def test_build_server_rejects_unknown_confirm_mode(tools):
    with pytest.raises(ValueError):
        build_server(tools, confirm_mode="yolo")


def test_startup_errors_are_unwrapped_from_exception_groups():
    from jarvis.llm.base import ProviderError
    from jarvis.mcp_server import startup_error_message

    exc = BaseExceptionGroup("unhandled errors in a TaskGroup", [
        ExceptionGroup("inner", [ProviderError("GEMINI_API_KEY is not set.")])
    ])  # fmt: skip
    assert startup_error_message(exc) == "GEMINI_API_KEY is not set."
    assert startup_error_message(ValueError("plain")) == "plain"


async def test_personal_tools_are_not_exposed_over_mcp(tools):
    async with Client(build_server(tools)) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert not names & {"save_note", "add_task", "complete_task"}
