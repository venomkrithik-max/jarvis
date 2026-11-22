"""LocalProvider: a llama.cpp server on this machine (OpenAI-compatible API), text only.

Tested against fake servers only: an httpx.MockTransport and a tiny real HTTP server on
127.0.0.1. No model is downloaded and nothing touches the GPU.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from jarvis.llm.base import Message, ProviderError, ToolSpec, get_provider
from jarvis.llm.local import DEFAULT_URL, LocalProvider


class Recorder:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request):
        self.requests.append(request)
        status, body = self.responses.pop(0)
        if isinstance(body, Exception):
            raise body
        return httpx.Response(status, json=body)

    def body(self, i=-1):
        return json.loads(self.requests[i].content)


def ok(text):
    return 200, {"choices": [{"message": {"role": "assistant", "content": text}}]}


def local(rec, **kw):
    return LocalProvider(model="test-model", transport=httpx.MockTransport(rec),
                         sleep=lambda s: None, **kw)  # fmt: skip


def test_text_request_mapping():
    rec = Recorder(ok("  Recursion is a function calling itself.  "))
    resp = local(rec).chat("Be brief.", [
        Message("user", "What is recursion?"),
        Message("assistant", "A function calling itself."),
        Message("user", "Why does it stop?"),
    ])  # fmt: skip
    assert resp.text == "Recursion is a function calling itself." and resp.tool_calls == []
    body = rec.body()
    assert rec.requests[0].url == "http://127.0.0.1:8080/v1/chat/completions"
    assert body["model"] == "test-model" and body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is recursion?"},
        {"role": "assistant", "content": "A function calling itself."},
        {"role": "user", "content": "Why does it stop?"},
    ]
    assert "tools" not in body


def test_tools_are_refused_text_only():
    rec = Recorder()
    spec = ToolSpec("search_docs", "d", {"type": "object"})
    with pytest.raises(ProviderError, match="text-only"):
        local(rec).chat("s", [Message("user", "q")], [spec])
    with pytest.raises(ProviderError, match="text-only"):
        local(rec).chat("s", [Message("tool", "{}", tool_call_id="1", name="x")])
    assert rec.requests == []


@pytest.mark.parametrize("url", ["http://192.168.1.5:8080/v1", "https://example.com/v1",
                                 "http://10.0.0.2/v1", "http://127.0.0.1.nip.io/v1",
                                 "ftp://127.0.0.1/v1"])  # fmt: skip
def test_only_servers_on_this_machine_are_allowed(url):
    with pytest.raises(ProviderError, match="this machine"):
        LocalProvider(url=url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/v1", "http://localhost:9000/v1",
                                 "http://[::1]:8080/v1", "http://127.0.0.1:8080/v1/"])  # fmt: skip
def test_loopback_urls_are_fine(url):
    assert LocalProvider(url=url).url.endswith("/v1")


def test_server_not_running_explains_how_to_start_it():
    rec = Recorder((0, httpx.ConnectError("refused")), (0, httpx.ConnectError("refused")))
    with pytest.raises(ProviderError) as exc:
        local(rec).chat("s", [Message("user", "q")])
    msg = str(exc.value)
    assert "llama-server" in msg and "127.0.0.1:8080" in msg and "jarvis local start" in msg


def test_thinking_is_switched_off_in_the_request():
    rec = Recorder(ok("fine"))
    local(rec).chat("s", [Message("user", "q")])
    assert rec.body()["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("raw", [
    "<think>\nThe user wants a short answer.\n</think>\n\nParis is the capital.",
    "<think></think>Paris is the capital.",
    "The user wants...\n</think>\nParis is the capital.",  # template opened <think> itself
    "<THINK>hmm</THINK> Paris is the capital.",
])  # fmt: skip
def test_thinking_text_is_hidden_from_the_answer(raw):
    answer = local(Recorder(ok(raw))).chat("s", [Message("user", "q")]).text
    assert answer == "Paris is the capital."


def test_reasoning_field_is_ignored():
    body = {"choices": [{"message": {"role": "assistant", "content": "Paris.",
                                     "reasoning_content": "secret musing"}}]}  # fmt: skip
    assert local(Recorder((200, body))).chat("s", [Message("user", "q")]).text == "Paris."


def test_only_thinking_and_no_answer_is_an_error():
    rec = Recorder(ok("<think>I am still thinking about this when the token limit"))
    with pytest.raises(ProviderError, match="only its reasoning"):
        local(rec).chat("s", [Message("user", "q")])


def test_server_errors_are_retried_once_client_errors_are_not():
    rec = Recorder((503, {"error": "loading"}), ok("fine"))
    assert local(rec).chat("s", [Message("user", "q")]).text == "fine"
    rec = Recorder((400, {"error": {"message": "context too long"}}))
    with pytest.raises(ProviderError, match="context too long"):
        local(rec).chat("s", [Message("user", "q")])
    assert len(rec.requests) == 1


def test_empty_reply_is_an_error():
    with pytest.raises(ProviderError, match="no answer"):
        local(Recorder((200, {"choices": []}))).chat("s", [Message("user", "q")])


def test_from_env_and_repr(monkeypatch):
    monkeypatch.setenv("JARVIS_LOCAL_URL", "http://localhost:9000/v1")
    monkeypatch.setenv("JARVIS_LOCAL_MODEL", "qwen-small")
    p = get_provider("local")
    assert isinstance(p, LocalProvider) and p.model == "qwen-small"
    assert p.url == "http://localhost:9000/v1" and "qwen-small" in repr(p)
    monkeypatch.delenv("JARVIS_LOCAL_URL")
    monkeypatch.delenv("JARVIS_LOCAL_MODEL")
    p = LocalProvider.from_env()
    assert p.url == DEFAULT_URL and p.model == "local"


def test_api_key_is_sent_as_bearer_and_never_shown():
    rec = Recorder(ok("fine"))
    p = local(rec, api_key="s3cret-local-key-0123456789")
    p.chat("s", [Message("user", "q")])
    assert rec.requests[0].headers["authorization"] == "Bearer s3cret-local-key-0123456789"
    assert "s3cret" not in repr(p)
    rec = Recorder(ok("fine"))
    local(rec).chat("s", [Message("user", "q")])
    assert "authorization" not in rec.requests[0].headers


def test_rejected_key_explains_how_to_fix_it_without_echoing_the_key():
    rec = Recorder((401, {"error": {"message": "Invalid API Key"}}))
    with pytest.raises(ProviderError) as exc:
        local(rec, api_key="s3cret-local-key-0123456789").chat("s", [Message("user", "q")])
    msg = str(exc.value)
    assert "jarvis local start" in msg and "s3cret" not in msg
    assert len(rec.requests) == 1  # not retried


def test_from_env_reads_the_local_key_from_the_keychain():
    from jarvis import keychain

    assert LocalProvider.from_env().api_key is None
    keychain.default_store().set("JARVIS_LOCAL_API_KEY", "k" * 40)
    assert LocalProvider.from_env().api_key == "k" * 40


def test_against_a_real_fake_server_on_loopback():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            data = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        p = LocalProvider(url=f"http://127.0.0.1:{server.server_port}/v1", model="m")
        assert p.chat("s", [Message("user", "ping")]).text == "pong"
    finally:
        server.shutdown()
    [(path, body)] = seen
    assert path == "/v1/chat/completions" and body["messages"][-1]["content"] == "ping"


# ---- assistant: local model for general answers only -----------------------------------------


@pytest.fixture
def make_assistant(tools, clock, tmp_path):
    from jarvis.assistant import Assistant
    from jarvis.llm.fake import FakeProvider
    from jarvis.personal import PersonalAssistant
    from jarvis.tools.reminders import ReminderStore

    def _make(main_script, general):
        main = FakeProvider(script=main_script)
        personal = PersonalAssistant(ReminderStore(tmp_path / "r.json", clock),
                                     tmp_path / "memory.json", clock)  # fmt: skip
        return Assistant(main, tools, personal, clock, confirm=lambda c, v: True,
                         general_llm=general), main  # fmt: skip

    return _make


def docs_script():
    from jarvis.llm.base import LLMResponse
    from jarvis.llm.fake import tool_call

    return [tool_call("search_docs", query="exam fee"),
            LLMResponse(text="The last date is 20 November 2026 [1].")]  # fmt: skip


class FakeLocal:
    name = "local"

    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    def chat(self, system, messages, tools=None):
        from jarvis.llm.base import LLMResponse

        assert not tools
        self.calls.append([m.content for m in messages])
        return LLMResponse(self.texts.pop(0))


def test_general_answers_come_from_the_local_model_and_are_labelled(make_assistant):
    from jarvis.prompts import GENERAL_LABEL, LOCAL_LABEL

    loc = FakeLocal("Recursion is a function calling itself [1].")
    a, main = make_assistant([], loc)
    r = a.ask("What is recursion?")
    assert r.render().startswith(f"[general] {LOCAL_LABEL} {GENERAL_LABEL}")
    assert "[1]" not in r.text and main.calls == []
    assert loc.calls == [["What is recursion?"]]


def test_docs_and_personal_never_reach_the_local_model(make_assistant):

    loc = FakeLocal()
    a, main = make_assistant(docs_script(), loc)
    assert a.ask("according to my notes, when is the exam fee due?").mode.value == "docs"
    a.ask("note that the lab exam is in room 204")
    a.ask("remind me to call home tomorrow at 6pm")
    assert loc.calls == [] and len(main.calls) == 2


def test_local_general_follow_up_gets_general_history_only(make_assistant):

    loc = FakeLocal("SSDs store charge.", "Flash cells hold electrons.")
    a, _ = make_assistant(docs_script(), loc)
    a.ask("according to my notes, when is the exam fee due?")
    a.ask("How do SSDs store data?")
    a.ask("why does that work?")
    flat = " ".join(" ".join(c) for c in loc.calls)
    assert "20 November" not in flat and "exam fee" not in flat
    assert loc.calls[1][0] == "How do SSDs store data?"


def test_cli_general_provider_setting(tmp_path, monkeypatch, capsys):
    from jarvis import cli
    from jarvis.llm.base import LLMResponse

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("JARVIS_GENERAL_PROVIDER", "local")
    monkeypatch.setenv("JARVIS_MORNING_SUMMARY", "0")
    monkeypatch.setattr("jarvis.llm.local.LocalProvider.chat",
                        lambda self, s, m, t=None: LLMResponse("Tokyo."))  # fmt: skip
    assert cli.main(["chat", "What is the capital of Japan?"]) == 0
    assert capsys.readouterr().out.startswith("[general] [Local model] ")


def test_general_provider_setting_is_validated(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.setenv("JARVIS_GENERAL_PROVIDER", "gpt-9")
    with pytest.raises(ValueError, match="JARVIS_GENERAL_PROVIDER"):
        Settings.from_env()
    monkeypatch.setenv("JARVIS_GENERAL_PROVIDER", "")
    assert Settings.from_env().general_provider == ""


def test_llm_check_with_the_local_provider_is_text_only(tmp_path, monkeypatch, capsys):
    from jarvis import cli
    from jarvis.llm.base import LLMResponse

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_LLM_PROVIDER", "local")
    monkeypatch.setattr("jarvis.llm.local.LocalProvider.chat",
                        lambda self, s, m, t=None: LLMResponse("OK"))  # fmt: skip
    assert cli.main(["llm-check"]) == 0
    out = capsys.readouterr().out
    assert "text reply: ok" in out and "text-only" in out
