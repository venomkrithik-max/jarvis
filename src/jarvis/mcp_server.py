"""MCP server (stdio): a thin adapter over the same tools the agent uses.

- Tools and schemas come from create_tools(...) / ToolSpec; execution goes through the shared
  agent.executor pipeline (safety classification, argument validation, error containment).
- Every result carries `citations` (n, title, url, source, page) for the documents it used.
- Errors (bad input, nothing relevant, tool failures, policy refusals) come back as `isError`
  results with a plain message, never a stack trace.
- Tools classified "ask" (set_reminder) need confirmation. JARVIS_MCP_CONFIRM selects how:
    elicit (default): ask the user through the MCP client (form elicitation; on 2026-07-28+
                      connections via an InputRequiredResult round trip). Clients that can't
                      show prompts get a clear error; a prompt left unanswered for
                      confirm_timeout_s (default 120 s) counts as "not confirmed".
    client:           rely on the MCP client's own tool-approval prompt.
    deny:             never run "ask" tools over MCP.
- No fetch/URL tool is exposed: the step-2 policy forbids outbound tools, and `jarvis fetch`
  (SSRF-hardened) stays a CLI-only command.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import sys
import time
import uuid
from collections.abc import Callable
from typing import Any

import anyio
import mcp_types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from jarvis import __version__
from jarvis.agent.executor import execute_tool_call
from jarvis.agent.safety import Decision, classify
from jarvis.llm.base import ToolCall
from jarvis.rag.citations import Citation, SourceLedger
from jarvis.tools.base import Effect, Tool, ToolArgumentError, ToolContext, ToolRegistry
from jarvis.tools.base import validate_args as validate_tool_args

log = logging.getLogger("jarvis.mcp")

CONFIRM_MODES = ("elicit", "client", "deny")
CONFIRM_KEY = "confirm"
CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {
        CONFIRM_KEY: {
            "type": "boolean",
            "title": "Allow this action?",
            "description": "Tick to allow Jarvis to run this tool once.",
        }
    },
    "required": [CONFIRM_KEY],
}

INSTRUCTIONS = """Jarvis answers questions for engineering students in StateX (VTU-affiliated \
colleges) about scholarships, university circulars and opportunities, using locally indexed \
documents. Cite results with the `citations` each tool returns (title, URL, page). \
check_eligibility only covers criteria found in the document. Jarvis cannot submit applications, \
pay fees or send messages; set_reminder only writes a local reminder file."""


class ConfirmationTokens:
    """Signed `request_state` for the confirm round trip: it binds the user's answer to this tool
    and these exact arguments, and expires. Keys are per-process."""

    def __init__(
        self, secret: bytes | None = None, ttl_s: int = 300, now: Callable[[], float] = time.time
    ) -> None:
        self._secret = secret or secrets.token_bytes(32)
        self._ttl = ttl_s
        self._now = now

    def _mac(self, name: str, args: dict[str, Any], exp: int) -> str:
        msg = json.dumps([name, args, exp], sort_keys=True, separators=(",", ":"), default=str)
        return hmac.new(self._secret, msg.encode(), hashlib.sha256).hexdigest()

    def issue(self, name: str, args: dict[str, Any]) -> str:
        exp = int(self._now()) + self._ttl
        return f"{exp}.{self._mac(name, args, exp)}"

    def verify(self, name: str, args: dict[str, Any], token: str) -> bool:
        exp_s, _, mac = token.partition(".")
        if not exp_s.isdigit() or int(exp_s) < self._now():
            return False
        return hmac.compare_digest(mac, self._mac(name, args, int(exp_s)))


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )


def _citation(c: Citation) -> dict[str, Any]:
    return {"n": c.n, "title": c.title, "url": c.url or None, "source": c.source, "page": c.page}


def _annotations(tool: Tool) -> types.ToolAnnotations:
    read_only = tool.effect is Effect.READ
    return types.ToolAnnotations(
        title=tool.name.replace("_", " ").capitalize(),
        read_only_hint=read_only,
        destructive_hint=False,
        idempotent_hint=read_only,
        open_world_hint=False,  # everything is local: index, profile, reminder file
    )


def build_server(
    tools: ToolRegistry,
    *,
    confirm_mode: str = "elicit",
    tokens: ConfirmationTokens | None = None,
    confirm_timeout_s: float = 120.0,
) -> Server:
    if confirm_mode not in CONFIRM_MODES:
        raise ValueError(f"confirm_mode must be one of {CONFIRM_MODES}, got {confirm_mode!r}")
    tokens = tokens or ConfirmationTokens()

    def exposed() -> list[Tool]:
        return [t for t in tools if classify(t.name, t.effect, {}).decision is not Decision.BLOCK]

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=t.name,
                    title=t.name.replace("_", " ").capitalize(),
                    description=t.spec.description,
                    input_schema=t.spec.parameters,
                    annotations=_annotations(t),
                )
                for t in exposed()
            ]
        )

    async def confirm(ctx, params, name: str, args: dict) -> bool | str | types.InputRequiredResult:
        """True = approved; str = refusal message; InputRequiredResult = ask the client first."""
        if confirm_mode == "client":
            return True
        if confirm_mode == "deny":
            return f"{name} is disabled over MCP (JARVIS_MCP_CONFIRM=deny)."
        caps = ctx.session.client_capabilities
        if caps is None or caps.elicitation is None:
            return (
                f"{name} needs your confirmation, but this MCP client cannot show confirmation "
                "prompts (elicitation). To rely on the client's own tool-approval prompt instead, "
                "set JARVIS_MCP_CONFIRM=client in the server's environment."
            )
        message = (
            f"Jarvis wants to run {name} with {json.dumps(args, ensure_ascii=False)}. "
            "This only writes to the local reminder file on this computer. Allow it?"
        )
        if ctx.protocol_version in MODERN_PROTOCOL_VERSIONS:
            responses = params.input_responses or {}
            if CONFIRM_KEY not in responses:
                request = types.ElicitRequest(
                    params=types.ElicitRequestFormParams(
                        message=message, requested_schema=CONFIRM_SCHEMA
                    )
                )
                return types.InputRequiredResult(
                    input_requests={CONFIRM_KEY: request}, request_state=tokens.issue(name, args)
                )
            if not tokens.verify(name, args, params.request_state or ""):
                return "Confirmation was invalid or expired (or the arguments changed). Try again."
            reply = responses[CONFIRM_KEY]
        else:
            try:
                # Some clients advertise elicitation but never render it; don't hang forever.
                with anyio.fail_after(confirm_timeout_s):
                    reply = await ctx.session.elicit_form(
                        message, CONFIRM_SCHEMA, related_request_id=ctx.request_id
                    )
            except TimeoutError:
                return (
                    f"No answer to the confirmation prompt within {confirm_timeout_s:g} s, so "
                    f"{name} was not run. If your client doesn't show these prompts, set "
                    "JARVIS_MCP_CONFIRM=client in the server's environment."
                )
            except Exception as exc:  # client vanished, refused, etc.
                return f"Could not ask for confirmation: {exc}"
        if (
            isinstance(reply, types.ElicitResult)
            and reply.action == "accept"
            and (reply.content or {}).get(CONFIRM_KEY) is True
        ):
            return True
        return f"Not confirmed: {name} was not run."

    async def call_tool(ctx, params) -> types.CallToolResult | types.InputRequiredResult:
        name, args = params.name, dict(params.arguments or {})
        tool = tools.get(name)
        if tool is None:
            available = ", ".join(t.name for t in exposed())
            return _error(f"Unknown tool {name!r}. Available tools: {available}.")
        verdict = classify(name, tool.effect, args)
        if verdict.decision is Decision.BLOCK:
            return _error(f"Refused by Jarvis's safety policy: {verdict.reason}.")

        approved = False
        if verdict.decision is Decision.ASK:
            try:  # don't ask the user to approve a call that can't run anyway
                validate_tool_args(tool.spec.parameters, args)
            except ToolArgumentError as exc:
                return _error(f"Invalid arguments for {name}: {exc}")
            outcome = await confirm(ctx, params, name, args)
            if isinstance(outcome, types.InputRequiredResult):
                return outcome
            if outcome is not True:
                return _error(str(outcome))
            approved = True

        tool_ctx = ToolContext(ledger=SourceLedger())
        call = ToolCall(id=f"mcp_{uuid.uuid4().hex[:8]}", name=name, arguments=args)
        result, trace = await anyio.to_thread.run_sync(
            lambda: execute_tool_call(tools, call, tool_ctx, lambda c, v: approved)
        )
        if trace.outcome == "error":
            msg = str(result.get("error", "unknown error"))
            if msg.startswith("invalid arguments: "):
                return _error(
                    f"Invalid arguments for {name}: {msg.removeprefix('invalid arguments: ')}"
                )
            return _error(f"{name} failed: {msg}")
        if trace.outcome in ("blocked", "denied"):
            return _error(f"{name} was not run: {result.get('reason', trace.outcome)}")
        if result.get("found") is False:
            return _error(str(result.get("message", "Nothing relevant found.")))

        body = {**result, "citations": [_citation(c) for c in tool_ctx.ledger.all()]}
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text", text=json.dumps(body, ensure_ascii=False, indent=2, default=str)
                )
            ],
            structured_content=body,
        )

    return Server(
        "jarvis",
        version=__version__,
        title="Jarvis Student Ops Copilot",
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


# ---- stdio entry point (`jarvis-mcp`) -------------------------------------------------------


def build_from_settings(settings) -> Server:
    """Wire real dependencies. Blocking (loads the index, warms the CPU embedder)."""
    from jarvis.clock import SystemClock
    from jarvis.llm import get_provider
    from jarvis.rag.embeddings import get_embedder
    from jarvis.rag.store import VectorStore
    from jarvis.tools import create_tools

    store = VectorStore(settings.chroma_dir, get_embedder(settings.embedder), settings.collection)
    store.embedder.embed_query("warm up")  # first-use model load happens now, not mid-call
    count = store.count()
    log.info(
        "data dir %s: %d chunks indexed (embedder %s), confirm mode %s",
        settings.data_dir.resolve(),
        count,
        store.embedder.name,
        settings.mcp_confirm,
    )
    if count == 0:
        log.warning(
            "index is empty: put documents in %s and run `jarvis ingest`",
            settings.raw_dir.resolve(),
        )
    tools = create_tools(
        store,
        SystemClock(),
        get_provider(settings.llm_provider),
        profile_path=settings.profile_path,
        reminders_path=settings.reminders_path,
        max_distance=settings.max_distance,
    )
    return build_server(tools, confirm_mode=settings.mcp_confirm)


async def _serve() -> None:
    from jarvis.config import Settings

    # stdio_server() points fd 1 at stderr while serving, so nothing (Chroma, ONNX, prints)
    # can corrupt the protocol stream. Setup happens inside it for the same reason.
    async with stdio_server() as (read_stream, write_stream):
        server = await anyio.to_thread.run_sync(build_from_settings, Settings.from_env())
        await server.run(read_stream, write_stream, server.create_initialization_options())


def startup_error_message(exc: BaseException) -> str:
    """The first real error inside (possibly nested) exception groups."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return str(exc)


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        anyio.run(_serve)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # startup errors: one clear line on stderr, non-zero exit
        log.error("jarvis-mcp failed to start: %s", startup_error_message(exc))
        sys.exit(1)
