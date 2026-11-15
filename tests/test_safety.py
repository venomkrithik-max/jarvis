import pytest

from jarvis.agent.safety import Decision, classify
from jarvis.tools.base import Effect

REMINDER = {"text": "Pay exam fee", "due": "2026-11-18"}


@pytest.mark.parametrize(
    ("name", "effect", "args", "expected"),
    [
        ("search_docs", Effect.READ, {"query": "x"}, Decision.SAFE),
        ("check_eligibility", Effect.READ, {"scheme": "x"}, Decision.SAFE),
        ("deadline_tracker", Effect.READ, {}, Decision.SAFE),
        ("set_reminder", Effect.LOCAL_WRITE, REMINDER, Decision.ASK),
        # anything that leaves the machine, or is unknown, is blocked
        ("upload_file", Effect.EXTERNAL, {}, Decision.BLOCK),
        ("fetch_page", Effect.EXTERNAL, {"url": "https://vtu.ac.in"}, Decision.BLOCK),
        ("mystery_tool", None, {}, Decision.BLOCK),
        # the name wins over a (mis)declared effect: defence in depth
        ("submit_application", Effect.READ, {}, Decision.BLOCK),
        ("apply_for_scholarship", Effect.READ, {}, Decision.BLOCK),
        ("sendEmail", Effect.LOCAL_WRITE, {}, Decision.BLOCK),
        ("pay_fee", Effect.LOCAL_WRITE, {}, Decision.BLOCK),
        ("post_to_portal", Effect.READ, {}, Decision.BLOCK),
        ("notify_whatsapp", Effect.LOCAL_WRITE, {}, Decision.BLOCK),
        # delivery-style arguments are blocked even on an allowed tool
        ("set_reminder", Effect.LOCAL_WRITE, {**REMINDER, "email": "a@b.in"}, Decision.BLOCK),
        ("set_reminder", Effect.LOCAL_WRITE, {**REMINDER, "webhook": "https://x"}, Decision.BLOCK),
        ("set_reminder", Effect.LOCAL_WRITE, {**REMINDER, "phone": "98450"}, Decision.BLOCK),
    ],
)
def test_classify(name, effect, args, expected):
    assert classify(name, effect, args).decision is expected


def test_classify_is_pure_and_explains_itself():
    args = {"scheme": "x"}
    first = classify("submit_application", Effect.READ, args)
    assert first == classify("submit_application", Effect.READ, args)
    assert args == {"scheme": "x"}
    assert "submit" in first.reason


def test_no_registered_tool_is_blocked(tools):
    for tool in tools:
        assert classify(tool.name, tool.effect, {}).decision is not Decision.BLOCK
