"""Screen explain: off by default; asks whether a local vision model exists before capturing;
one screenshot; confirmed every time; sent only to the local model; the file never kept."""

import base64
import json
from pathlib import Path

import httpx
import pytest

from jarvis.companion import gestures as g
from jarvis.llm.base import LLMResponse
from jarvis.llm.local import LocalProvider
from jarvis.screen import DECLINED, OFF, UNAVAILABLE, capture_png, explain_screen

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


class Vision:
    def __init__(self, sees=True):
        self.sees, self.sent = sees, []

    def sees_images(self):
        return self.sees

    def chat_image(self, system, text, png):
        self.sent.append(png)
        return LLMResponse(text="It's a Python traceback.\n1. ...\nKey point: fix the import.")


class Capture:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return PNG


def test_off_by_default_does_nothing(monkeypatch):
    from jarvis.config import Settings

    monkeypatch.delenv("JARVIS_SCREEN_EXPLAIN", raising=False)
    assert Settings.from_env().screen_explain is False
    cap, vis = Capture(), Vision()
    r = explain_screen(enabled=False, vision=vis, capture=cap, confirm=lambda p: True)
    assert r.text == OFF and cap.calls == 0 and vis.sent == []


def test_no_vision_model_means_no_capture_at_all():
    cap = Capture()
    r = explain_screen(enabled=True, vision=Vision(sees=False), capture=cap, confirm=lambda p: True)
    assert r.text == UNAVAILABLE and cap.calls == 0 and not r.captured
    assert (
        explain_screen(enabled=True, vision=None, capture=cap, confirm=lambda p: True).text
        == UNAVAILABLE
    )


def test_declining_discards_the_screenshot():
    cap, vis, seen = Capture(), Vision(), []
    r = explain_screen(
        enabled=True, vision=vis, capture=cap, confirm=lambda p: seen.append(p) or False
    )
    assert r.text == DECLINED and seen == [PNG] and vis.sent == [] and not r.sent


def test_confirmed_goes_to_the_local_model_once():
    cap, vis = Capture(), Vision()
    r = explain_screen(enabled=True, vision=vis, capture=cap, confirm=lambda p: True)
    assert r.sent and cap.calls == 1 and vis.sent == [PNG]
    assert r.text.startswith("[Local model] It's a Python traceback.")


def test_capture_permission_refusal_is_explained(monkeypatch):
    def refused():
        raise PermissionError("")

    r = explain_screen(enabled=True, vision=Vision(), capture=refused, confirm=lambda p: True)
    assert "Screen Recording" in r.text and not r.sent


def test_capture_png_uses_one_screencapture_and_deletes_the_file(monkeypatch):
    from jarvis import screen

    calls = []

    def run(argv, **kw):
        calls.append(argv)
        if argv[0] == "screencapture":
            Path(argv[-1]).write_bytes(PNG)

    monkeypatch.setattr(screen.shutil, "which", lambda n: f"/usr/sbin/{n}")
    png = capture_png(run=run)
    assert png == PNG
    shot = Path(calls[0][-1])
    assert calls[0][:5] == ["screencapture", "-x", "-m", "-t", "png"]  # silent, main display only
    assert calls[1][:3] == ["sips", "-Z", "1600"]
    assert not shot.exists() and not shot.parent.exists()


def test_empty_capture_means_no_permission(monkeypatch):
    from jarvis import screen

    monkeypatch.setattr(screen.shutil, "which", lambda n: f"/usr/sbin/{n}")
    with pytest.raises(PermissionError, match="Screen Recording"):
        capture_png(run=lambda argv, **kw: None)


def test_local_provider_image_request_and_vision_check():
    seen = {}

    def handler(req):
        if req.url.path == "/props":
            return httpx.Response(200, json={"modalities": {"vision": True}})
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "A login form."}}]})

    llm = LocalProvider(api_key="k" * 40, transport=httpx.MockTransport(handler))
    assert llm.sees_images()
    assert llm.chat_image("sys", "what is this?", PNG).text == "A login form."
    assert seen["url"].startswith("http://127.0.0.1:8080/")  # loopback only
    content = seen["body"]["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert (
        content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    )
    assert seen["auth"] == "Bearer " + "k" * 40


def test_text_only_server_reports_no_vision():
    def handler(req):
        return httpx.Response(200, json={"modalities": {"vision": False}})

    assert not LocalProvider(transport=httpx.MockTransport(handler)).sees_images()
    assert not LocalProvider(
        transport=httpx.MockTransport(lambda r: httpx.Response(404))
    ).sees_images()


def test_tap_control_option_command_is_the_screen_gesture_and_not_the_typed_box():
    d = g.GestureDetector(tap_max=0.45)
    d.flags(g.Mods(ctrl=True), 0.0)
    d.flags(g.Mods(ctrl=True, alt=True), 0.02)
    d.flags(g.Mods(ctrl=True, alt=True, cmd=True), 0.05)
    d.flags(g.Mods(alt=True, cmd=True), 0.2)  # releasing Control first must not open the box
    assert d.flags(g.Mods(), 0.3) == [g.SCREEN]
    d.flags(g.Mods(ctrl=True, alt=True, cmd=True), 1.0)
    d.key(1.1)  # used as a shortcut
    assert d.flags(g.Mods(), 1.2) == []


def test_engine_runs_screen_jobs_and_speaks_only_sent_answers():
    from jarvis.screen import Result
    from tests.test_companion import make

    e, out, _ = make()
    e.run_screen(lambda: Result(DECLINED, captured=True))
    assert out[-1] == DECLINED and e.speaker.said == []
    e.run_screen(lambda: Result("[Local model] An editor.", sent=True, captured=True))
    assert e.speaker.said == ["[Local model] An editor."]


def test_cli_off_message(monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.delenv("JARVIS_SCREEN_EXPLAIN", raising=False)
    assert cli.main(["screen-explain"]) == 1 and "is off" in capsys.readouterr().out
