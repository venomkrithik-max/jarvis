"""The small eval runner: the same general questions to each provider, side by side."""

import json

import pytest

from jarvis.evals import EvalItem, load_items, run_eval, score_answer
from jarvis.llm.base import LLMResponse
from jarvis.prompts import GENERAL_LABEL, LOCAL_LABEL


def test_load_items_validates(tmp_path):
    f = tmp_path / "e.jsonl"
    f.write_text(
        '{"id": "q1", "question": "Capital of Japan?", "expect_any": ["tokyo"]}\n\n'
        '{"id": "q2", "question": "Bits in a byte?", "expect_any": ["8", "eight"]}\n'
    )
    items = load_items(f)
    assert [i.id for i in items] == ["q1", "q2"] and items[1].expect_any == ["8", "eight"]
    f.write_text('{"id": "q1", "question": "x"}\n')
    with pytest.raises(ValueError, match="expect_any"):
        load_items(f)


def test_the_shipped_question_set_loads():
    from pathlib import Path

    items = load_items(Path(__file__).parents[1] / "evals" / "general.jsonl")
    assert len(items) >= 10 and len({i.id for i in items}) == len(items)


@pytest.mark.parametrize(
    ("answer", "hit", "invariant"),
    [
        (f"{GENERAL_LABEL}\nThe capital is Tokyo.", True, True),
        (f"{LOCAL_LABEL} {GENERAL_LABEL}\nTokyo.", True, True),
        (f"{GENERAL_LABEL}\nKyoto, I think.", False, True),
        (f"{GENERAL_LABEL}\nTokyo [1].", True, False),  # a citation marker: invariant broken
        ("Tokyo.", True, False),  # no label: invariant broken
        (f"{GENERAL_LABEL}\nTokyoite culture...", False, True),  # whole words only
    ],
)
def test_score_answer(answer, hit, invariant):
    s = score_answer(EvalItem("q", "Capital of Japan?", ["tokyo"]), answer)
    assert (s["hit"], s["invariant_ok"]) == (hit, invariant)


class Scripted:
    def __init__(self, name, answers):
        self.name, self.answers, self.calls = name, list(answers), []

    def chat(self, system, messages, tools=None):
        self.calls.append((tools, [m.content for m in messages]))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return LLMResponse(a)


ITEMS = [EvalItem("q1", "Capital of Japan?", ["tokyo"]),
         EvalItem("q2", "Bits in a byte?", ["8", "eight"])]  # fmt: skip


def test_run_eval_compares_providers_on_the_same_questions(tmp_path, clock):
    from jarvis.llm.base import ProviderError

    gem = Scripted("gemini", ["Tokyo.", "Eight bits."])
    loc = Scripted("local", ["Kyoto.", ProviderError("server not running")])
    out = tmp_path / "report.json"
    report = run_eval(ITEMS, {"gemini": gem, "local": loc}, clock, out_path=out)
    gem_summary = dict(report["summary"]["gemini"])
    assert gem_summary.pop("mean_seconds") is not None
    assert gem_summary == {"answered": 2, "hits": 2, "accuracy": 1.0, "invariant_ok": 2,
                           "errors": 0}  # fmt: skip
    assert report["summary"]["local"]["hits"] == 0 and report["summary"]["local"]["errors"] == 1
    assert json.loads(out.read_text())["summary"] == report["summary"]
    # Same questions, general path only: no tools, nothing but the question.
    for p in (gem, loc):
        assert [c[1] for c in p.calls] == [["Capital of Japan?"], ["Bits in a byte?"]]
        assert all(not c[0] for c in p.calls)
    by_q = {r["id"]: r for r in report["results"]}
    assert by_q["q1"]["local"]["answer"].endswith("Kyoto.")
    assert "server not running" in by_q["q2"]["local"]["error"]


def test_format_table(clock):
    from jarvis.evals import format_table

    report = run_eval(ITEMS, {"gemini": Scripted("gemini", ["Tokyo.", "8"]),
                              "local": Scripted("local", ["Tokyo.", "nine"])}, clock)  # fmt: skip
    table = format_table(report)
    assert "gemini" in table and "local" in table and "q1" in table
    assert "2/2" in table and "1/2" in table


def test_cli_eval_offline(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    f = tmp_path / "e.jsonl"
    f.write_text('{"id": "q1", "question": "Capital of Japan?", "expect_any": ["tokyo"]}\n')
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "results"
    assert cli.main(["eval", "--providers", "fake", "--file", str(f), "--out-dir", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "fake" in printed and "q1" in printed
    [report] = list(out.glob("*.json"))
    assert json.loads(report.read_text())["providers"] == ["fake"]


def test_cli_eval_rejects_unknown_providers(tmp_path, monkeypatch):
    from jarvis import cli

    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit):
        cli.main(["eval", "--providers", "gpt-9"])


def test_delay_spaces_questions_for_rate_limited_providers(clock):
    waits = []
    gem = Scripted("gemini", ["Tokyo.", "8"])
    run_eval(ITEMS, {"gemini": gem}, clock, delay=12.0, sleep=waits.append)
    assert waits == [12.0]  # between questions, not before the first or after the last
    waits.clear()
    run_eval(ITEMS, {"gemini": Scripted("gemini", ["Tokyo.", "8"])}, clock, sleep=waits.append)
    assert waits == []


def test_cli_eval_delay_flag(tmp_path, monkeypatch):
    from jarvis import cli

    f = tmp_path / "e.jsonl"
    f.write_text('{"id": "q1", "question": "a?", "expect_any": ["x"]}\n'
                 '{"id": "q2", "question": "b?", "expect_any": ["y"]}\n')  # fmt: skip
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    waits = []
    monkeypatch.setattr("jarvis.evals.time.sleep", waits.append)
    assert cli.main(["eval", "--providers", "fake", "--file", str(f), "--delay", "7",
                     "--out-dir", str(tmp_path / "r")]) == 0  # fmt: skip
    assert waits == [7.0]
