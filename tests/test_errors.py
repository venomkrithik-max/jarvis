"""Plain-language errors: one short line on screen, the full error in data/errors.log."""

import json

import httpx
import pytest

from jarvis.errors import MAX_LINE, classify_gemini_429, explain, log_error
from jarvis.llm.base import ProviderError

DAILY = json.dumps({"error": {"code": 429, "message": "You exceeded your current quota, please "
    "check your plan and billing details. " + "x" * 400, "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
             "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"}]}})  # fmt: skip
MINUTE = DAILY.replace("PerDayPerProject", "PerMinutePerProject")


def test_daily_and_per_minute_quota_are_told_apart():
    kind, line = classify_gemini_429(DAILY)
    assert kind == "quota_daily" and "daily quota" in line and "13:30 IST" in line
    kind, line = classify_gemini_429(MINUTE)
    assert kind == "quota_minute" and "per-minute" in line and "41s" in line
    assert classify_gemini_429("not json")[0] == "rate_limit"


def test_gemini_429_becomes_one_plain_line_with_the_raw_body_kept(monkeypatch):
    from jarvis.llm.gemini import GeminiProvider

    transport = httpx.MockTransport(lambda req: httpx.Response(429, text=DAILY))
    llm = GeminiProvider(api_key="k" * 39, transport=transport, sleep=lambda s: None)
    with pytest.raises(ProviderError) as exc:
        llm.chat("sys", [], [])
    e = exc.value
    assert e.kind == "quota_daily" and str(e).startswith("Gemini's free daily quota is used up")
    assert "GenerateRequestsPerDay" in e.detail  # the raw error is kept for the log
    assert len(explain(e)) <= MAX_LINE


def test_explain_keeps_one_short_line():
    long = ProviderError("first line " + "y" * 400 + "\nsecond line")
    out = explain(long)
    assert "\n" not in out and len(out) <= MAX_LINE and out.endswith("…")
    assert explain(FileNotFoundError(2, "x", "a.md")) == "File not found: a.md."
    assert "errors.log" in explain(ValueError("boom"))


def test_log_is_private_and_hides_keys(tmp_path):
    err = ProviderError("Gemini error", detail="bad key=AIzaSyA1234567890123456789012 token: abc")
    path = log_error(tmp_path, err, "chat")
    text = path.read_text()
    assert "AIzaSy" not in text and "abc" not in text and "[hidden]" in text
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    entry = json.loads(text.splitlines()[0])
    assert entry["where"] == "chat" and entry["kind"]


def test_log_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert log_error(blocker, ValueError("x")) is None  # data dir is a file: no crash


def test_cli_prints_one_line_and_points_at_the_log(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JARVIS_EMBEDDER", "hash")

    def broken(name):
        raise ProviderError("Gemini's free daily quota is used up.", kind="quota_daily",
                            detail="HTTP 429: " + DAILY)  # fmt: skip

    monkeypatch.setattr("jarvis.llm.get_provider", broken)
    assert cli.main(["chat", "hello"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("Error: Gemini's free daily quota is used up.")
    assert "errors.log" in out and "GenerateRequests" not in out
    assert "GenerateRequestsPerDay" in (tmp_path / "data" / "errors.log").read_text()
