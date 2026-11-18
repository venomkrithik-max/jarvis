"""Gemini provider: wire mapping, thought-signature round trip, retries and errors.

All offline via httpx.MockTransport. The one live test is marked `live` and skipped without a key.
"""

import json

import httpx
import pytest

from jarvis.llm.base import LLMResponse, Message, ProviderError, ToolCall, ToolSpec, get_provider
from jarvis.llm.gemini import GeminiProvider, sanitize_schema

KEY = "test-key-not-real-123"
SPEC = ToolSpec(
    "search_docs",
    "Search the docs.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 2, "description": "what"},
            "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)


class Recorder:
    """A MockTransport handler that replays canned responses and records requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self.responses.pop(0)
        if isinstance(body, Exception):
            raise body
        return httpx.Response(status, json=body)

    def body(self, i=-1) -> dict:
        return json.loads(self.requests[i].content)


def reply(*parts, finish="STOP"):
    return 200, {"candidates": [{"content": {"role": "model", "parts": list(parts)},
                                 "finishReason": finish}]}  # fmt: skip


def provider(rec, **kw) -> GeminiProvider:
    return GeminiProvider(
        api_key=KEY, model="gemini-test", transport=httpx.MockTransport(rec),
        sleep=lambda s: None, **kw,
    )  # fmt: skip


# ---- request mapping ------------------------------------------------------------------------


def test_text_request_shape_and_key_only_in_header():
    rec = Recorder(reply({"text": "Hello [1]."}))
    out = provider(rec).chat("SYSTEM", [Message("user", "hi")])
    assert out.text == "Hello [1]." and out.tool_calls == []
    req = rec.requests[0]
    assert req.method == "POST"
    assert req.url.path.endswith("/models/gemini-test:generateContent")
    assert req.headers["x-goog-api-key"] == KEY
    assert KEY not in str(req.url)  # never in the URL (URLs end up in logs)
    body = rec.body()
    assert body["systemInstruction"] == {"parts": [{"text": "SYSTEM"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert "tools" not in body


def test_tools_are_declared_with_a_sanitized_schema():
    rec = Recorder(reply({"text": "ok"}))
    provider(rec).chat("s", [Message("user", "q")], [SPEC])
    [decl] = rec.body()["tools"][0]["functionDeclarations"]
    assert decl["name"] == "search_docs" and decl["description"] == "Search the docs."
    assert "additionalProperties" not in decl["parameters"]
    assert decl["parameters"]["properties"]["query"] == {
        "type": "string", "minLength": 2, "description": "what"
    }  # fmt: skip
    assert decl["parameters"]["required"] == ["query"]


def test_sanitize_schema_drops_unsupported_keys_recursively():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "$schema": "x",
        "properties": {"a": {"type": "array", "items": {"type": "string", "foo": 1}}},
    }
    assert sanitize_schema(schema) == {
        "type": "object",
        "properties": {"a": {"type": "array", "items": {"type": "string"}}},
    }


# ---- tool calls + thought signatures --------------------------------------------------------


def test_function_call_is_parsed_and_raw_parts_are_kept():
    part = {"functionCall": {"name": "search_docs", "args": {"query": "fee"}},
            "thoughtSignature": "SIG-1"}  # fmt: skip
    out = provider(Recorder(reply(part))).chat("s", [Message("user", "q")], [SPEC])
    [call] = out.tool_calls
    assert (call.name, call.arguments) == ("search_docs", {"query": "fee"})
    assert call.id
    assert out.raw == [part]


def test_raw_parts_and_tool_results_are_sent_back_verbatim():
    part = {"functionCall": {"name": "search_docs", "args": {"query": "fee"}},
            "thoughtSignature": "SIG-1"}  # fmt: skip
    rec = Recorder(reply(part), reply({"text": "Due 20 Nov [1]."}))
    p = provider(rec)
    first = p.chat("s", [Message("user", "q")], [SPEC])
    call = first.tool_calls[0]
    history = [
        Message("user", "q"),
        Message("assistant", first.text, tool_calls=first.tool_calls, raw=first.raw),
        Message("tool", json.dumps({"results": [{"n": 1}]}), tool_call_id=call.id,
                name="search_docs"),
    ]  # fmt: skip
    second = p.chat("s", history, [SPEC])
    assert second.text == "Due 20 Nov [1]."
    contents = rec.body()["contents"]
    assert contents[1] == {"role": "model", "parts": [part]}  # signature preserved exactly
    assert contents[2] == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "search_docs",
                                        "response": {"results": [{"n": 1}]}}}],
    }  # fmt: skip


def test_native_function_call_ids_are_echoed_in_responses():
    part = {"functionCall": {"id": "fc-9", "name": "search_docs", "args": {"query": "x"}}}
    rec = Recorder(reply(part), reply({"text": "ok"}))
    p = provider(rec)
    first = p.chat("s", [Message("user", "q")], [SPEC])
    assert first.tool_calls[0].id == "fc-9"
    p.chat("s", [
        Message("user", "q"),
        Message("assistant", "", tool_calls=first.tool_calls, raw=first.raw),
        Message("tool", '{"ok": true}', tool_call_id="fc-9", name="search_docs"),
    ], [SPEC])  # fmt: skip
    fr = rec.body()["contents"][2]["parts"][0]["functionResponse"]
    assert fr == {"id": "fc-9", "name": "search_docs", "response": {"ok": True}}


def test_parallel_tool_results_are_grouped_into_one_turn():
    calls = [
        ToolCall("a", "search_docs", {"query": "x"}),
        ToolCall("b", "search_docs", {"query": "y"}),
    ]
    rec = Recorder(reply({"text": "ok"}))
    provider(rec).chat("s", [
        Message("user", "q"),
        Message("assistant", "", tool_calls=calls),  # no raw: built from tool_calls
        Message("tool", '{"r": 1}', tool_call_id="a", name="search_docs"),
        Message("tool", "not json", tool_call_id="b", name="search_docs"),
    ], [SPEC])  # fmt: skip
    contents = rec.body()["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert [p["functionCall"]["args"] for p in contents[1]["parts"]] == [
        {"query": "x"},
        {"query": "y"},
    ]
    responses = [p["functionResponse"]["response"] for p in contents[2]["parts"]]
    assert responses == [{"r": 1}, {"result": "not json"}]


def test_thought_parts_are_not_shown_as_answer_text():
    out = provider(
        Recorder(reply({"text": "thinking...", "thought": True}, {"text": "Answer."}))
    ).chat("s", [Message("user", "q")])
    assert out.text == "Answer."


# ---- errors and retries ---------------------------------------------------------------------


def test_transient_error_is_retried_once():
    rec = Recorder((503, {"error": {"message": "overloaded"}}), reply({"text": "ok"}))
    assert provider(rec).chat("s", [Message("user", "q")]).text == "ok"
    assert len(rec.requests) == 2


def test_gives_up_after_one_retry_with_a_plain_message():
    rec = Recorder((503, {"error": {"message": "overloaded"}}),
                   (503, {"error": {"message": "overloaded"}}))  # fmt: skip
    with pytest.raises(ProviderError, match="503.*overloaded"):
        provider(rec).chat("s", [Message("user", "q")])
    assert len(rec.requests) == 2


def test_network_error_is_retried_then_reported():
    rec = Recorder((0, httpx.ConnectError("boom")), (0, httpx.ConnectError("boom")))
    with pytest.raises(ProviderError, match="reach Gemini"):
        provider(rec).chat("s", [Message("user", "q")])


@pytest.mark.parametrize(
    ("status", "needle"),
    [(400, "bad field"), (401, "jarvis key set"), (403, "jarvis key set"),
     (404, "JARVIS_GEMINI_MODEL")],
)  # fmt: skip
def test_client_errors_are_not_retried_and_are_explained(status, needle):
    rec = Recorder((status, {"error": {"message": "bad field"}}))
    with pytest.raises(ProviderError, match=needle) as exc:
        provider(rec).chat("s", [Message("user", "q")])
    assert len(rec.requests) == 1 and KEY not in str(exc.value)


def test_blocked_prompt_is_an_error_not_an_empty_answer():
    rec = Recorder((200, {"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(ProviderError, match="SAFETY"):
        provider(rec).chat("s", [Message("user", "q")])


def test_empty_candidate_is_an_error():
    rec = Recorder(reply(finish="MAX_TOKENS"))
    with pytest.raises(ProviderError, match="MAX_TOKENS"):
        provider(rec).chat("s", [Message("user", "q")])


# ---- configuration --------------------------------------------------------------------------


def test_missing_key_points_to_jarvis_key_set():
    with pytest.raises(ProviderError, match="jarvis key set"):
        get_provider("gemini")


def test_get_provider_reads_key_from_keychain_and_model_from_env(monkeypatch):
    from jarvis import keychain

    keychain.default_store().set("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("JARVIS_GEMINI_MODEL", "gemini-x")
    p = get_provider("gemini")
    assert isinstance(p, GeminiProvider) and p.model == "gemini-x"
    assert p.key_source == "Keychain"
    assert KEY not in repr(p) and "Keychain" in repr(p)


def test_exported_env_key_overrides_keychain(monkeypatch):
    from jarvis import keychain

    keychain.default_store().set("GEMINI_API_KEY", "keychain-" + KEY)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    assert get_provider("gemini").key_source == "environment"


def test_key_in_dotenv_is_ignored(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={KEY}\n")
    monkeypatch.setattr("jarvis.config._dotenv_path", lambda: tmp_path / ".env")
    with pytest.raises(ProviderError, match="jarvis key set"):
        get_provider("gemini")


def test_unknown_provider_lists_choices():
    with pytest.raises(ValueError, match="fake, gemini"):
        get_provider("nope")


# ---- integration with the agent -------------------------------------------------------------


def test_agent_runs_end_to_end_on_mocked_gemini(tools, clock, profile_path):
    from jarvis.agent.loop import Agent

    call = {"functionCall": {"name": "search_docs", "args": {"query": "examination fee"}},
            "thoughtSignature": "SIG"}  # fmt: skip
    rec = Recorder(reply(call), reply({"text": "The last date is 20 November 2026 [1]."}))
    res = Agent(provider(rec), tools, clock, profile_path).run("When is the exam fee due?")
    assert res.stop_reason == "answer" and res.citations[0].source == "sample_circular.txt"
    second = rec.body(1)
    assert second["contents"][1]["parts"] == [call]
    assert "today: 2026-11-15" in second["systemInstruction"]["parts"][0]["text"]
    declared = {d["name"] for d in second["tools"][0]["functionDeclarations"]}
    assert declared == {"search_docs", "check_eligibility", "deadline_tracker", "set_reminder"}


# ---- live (opt-in) --------------------------------------------------------------------------


@pytest.mark.live
def test_live_gemini_tool_call_round_trip():
    from jarvis.keychain import resolve_secret

    if resolve_secret("GEMINI_API_KEY")[0] is None:
        pytest.skip("no Gemini key (jarvis key set, or export GEMINI_API_KEY)")
    p = get_provider("gemini")
    first = p.chat("Use the tool.", [Message("user", "Search the docs for 'exam fee'.")], [SPEC])
    assert first.tool_calls and first.tool_calls[0].name == "search_docs"
    call = first.tool_calls[0]
    second = p.chat("Answer briefly, citing [1].", [
        Message("user", "Search the docs for 'exam fee'."),
        Message("assistant", first.text, tool_calls=first.tool_calls, raw=first.raw),
        Message("tool", json.dumps({"results": [{"n": 1, "text": "Exam fee due 20 Nov 2026."}]}),
                tool_call_id=call.id, name="search_docs"),
    ], [SPEC])  # fmt: skip
    assert isinstance(second, LLMResponse) and second.text
