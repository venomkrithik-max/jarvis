import json

import pytest

from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider
from jarvis.rag.store import Hit
from jarvis.tools.eligibility import (
    Rule,
    evaluate,
    extract_rules,
    llm_extract_rules,
    parse_inr,
    regex_extract_rules,
)
from tests.helpers import run_tool

PROFILE = {
    "semester": 7,
    "cgpa": 7.5,
    "annual_family_income": 200000,
    "domicile_state": "StateX",
}


def hit(text, i=0):
    return Hit(id=f"h{i}", text=text, metadata={"source": "s.html", "title": "T"}, distance=0.0)


def triples(rules):
    return {(r.field, r.op, r.value) for r in rules}


@pytest.mark.parametrize(
    ("num", "unit", "expected"),
    [
        ("2,50,000", None, 250000),
        ("2.5", "lakh", 250000),
        ("8", "lakhs", 800000),
        ("100000", None, 100000),
        ("3,00,000,", None, 300000),
    ],
)
def test_parse_inr(num, unit, expected):
    assert parse_inr(num, unit) == expected


def test_regex_rules_from_table_rows():
    text = (
        "Annual family income | Below Rs 2,50,000\n"
        "Minimum CGPA | 7.5 in the previous semester\n"
        "Domicile | StateX"
    )
    assert triples(regex_extract_rules([hit(text)])) == {
        ("annual_family_income", "<", 250000),
        ("cgpa", ">=", 7.5),
        ("domicile_state", "==", "StateX"),
    }


def test_regex_rules_from_prose():
    text = (
        "Family income should not exceed Rs. 8 lakh per annum. "
        "Open to second and third year students. Applicants must be residents of Tamil Nadu."
    )
    got = triples(regex_extract_rules([hit(text)]))
    assert ("annual_family_income", "<=", 800000) in got
    assert ("year", "in", (2, 3)) in got
    assert ("domicile_state", "==", "Tamil Nadu") in got


def test_year_or_above():
    assert triples(regex_extract_rules([hit("Open to third year or above students.")])) == {
        ("year", ">=", 3)
    }


def test_rules_remember_which_hit_they_came_from():
    rules = regex_extract_rules([hit("Nothing here.", 0), hit("Minimum CGPA | 7.5", 1)])
    assert [(r.field, r.hit_index) for r in rules] == [("cgpa", 1)]
    assert "7.5" in rules[0].quote


def test_evaluate_all_pass():
    rules = [
        Rule("annual_family_income", "<", 250000, "q", 0),
        Rule("cgpa", ">=", 7.5, "q", 0),
        Rule("domicile_state", "==", "karnataka", "q", 0),  # case-insensitive
        Rule("year", "in", (3, 4), "q", 0),  # derived from semester 7
    ]
    verdict, reasons = evaluate(PROFILE, rules)
    assert verdict == "meets_listed_criteria"
    assert [r.status for r in reasons] == ["pass"] * 4


def test_evaluate_one_fail_means_not_eligible():
    rules = [Rule("cgpa", ">=", 7.5, "q", 0), Rule("year", "==", 3, "q", 0)]
    verdict, reasons = evaluate(PROFILE, rules)
    assert verdict == "not_eligible"
    year = next(r for r in reasons if r.field == "year")
    assert year.status == "fail" and "4" in year.detail


def test_evaluate_missing_profile_field_is_unknown():
    verdict, reasons = evaluate({"semester": 7}, [Rule("cgpa", ">=", 7.5, "q", 0)])
    assert verdict == "unknown"
    assert reasons[0].status == "unknown" and "cgpa" in reasons[0].detail


def test_evaluate_no_rules_is_unknown_never_eligible():
    assert evaluate(PROFILE, [])[0] == "unknown"


def test_llm_rules_are_validated_against_the_source_text():
    hits = [hit("Annual family income | Below Rs 2,50,000")]
    reply = {
        "rules": [
            {
                "field": "annual_family_income",
                "op": "<",
                "value": 250000,
                "quote": "Below Rs 2,50,000",
                "source": 1,
            },
            # hallucinated quote -> dropped
            {"field": "cgpa", "op": ">=", "value": 9, "quote": "CGPA at least 9", "source": 1},
            # unknown field / bad op / bad source number -> dropped
            {
                "field": "favourite_colour",
                "op": "==",
                "value": "blue",
                "quote": "Annual",
                "source": 1,
            },
            {"field": "cgpa", "op": "~", "value": 9, "quote": "Annual", "source": 1},
            {"field": "cgpa", "op": ">=", "value": 9, "quote": "Annual", "source": 7},
        ]
    }
    llm = FakeProvider(script=[LLMResponse(text="```json\n" + json.dumps(reply) + "\n```")])
    rules = llm_extract_rules(llm, hits)
    assert triples(rules) == {("annual_family_income", "<", 250000)}
    assert "eligibility rules" in llm.calls[0].system


def test_garbage_llm_output_falls_back_to_regex():
    llm = FakeProvider(script=[LLMResponse(text="Sure! The income must be low.")])
    assert triples(extract_rules([hit("Minimum CGPA | 7.5")], llm)) == {("cgpa", ">=", 7.5)}


def test_llm_rules_win_per_field_and_regex_fills_gaps():
    hits = [hit("Minimum CGPA | 7.5\nAnnual family income | Below Rs 2,50,000")]
    reply = {
        "rules": [
            {"field": "cgpa", "op": ">", "value": 7.5, "quote": "Minimum CGPA | 7.5", "source": 1}
        ]
    }
    llm = FakeProvider(script=[LLMResponse(text=json.dumps(reply))])
    assert triples(extract_rules(hits, llm)) == {
        ("cgpa", ">", 7.5),
        ("annual_family_income", "<", 250000),
    }


# ---- the tool, end to end on the fixture corpus -------------------------------------------


def test_tool_scholarship_meets_listed_criteria(tools):
    out, ctx = run_tool(tools, "check_eligibility", scheme="Example Merit Scholarship")
    assert out["verdict"] == "meets_listed_criteria"
    assert out["document"]["source"] == "sample_scholarship.html"
    assert {r["field"] for r in out["reasons"]} == {
        "annual_family_income",
        "cgpa",
        "domicile_state",
    }
    assert all(r["status"] == "pass" for r in out["reasons"])
    for r in out["reasons"]:
        assert ctx.ledger.get(r["cite"]).source == "sample_scholarship.html"
        assert f"[{r['cite']}]" in out["summary"]
    assert "official" in out["note"]


def test_tool_internship_wrong_year(tools):
    out, _ = run_tool(tools, "check_eligibility", scheme="summer research internship")
    assert out["document"]["source"] == "sample_internship.pdf"
    assert out["verdict"] == "not_eligible"
    [year] = [r for r in out["reasons"] if r["field"] == "year"]
    assert year["status"] == "fail"


def test_tool_explicit_source_and_unknown_source(tools):
    out, _ = run_tool(tools, "check_eligibility", scheme="x", source="sample_internship.pdf")
    assert out["document"]["source"] == "sample_internship.pdf"
    out, _ = run_tool(tools, "check_eligibility", scheme="x", source="nope.pdf")
    assert out["verdict"] == "unknown" and "No indexed document" in out["summary"]


def test_tool_without_profile(make_tools, clock, tmp_path):
    registry = make_tools(clock, profile=tmp_path / "missing.json")
    out, _ = run_tool(registry, "check_eligibility", scheme="Example Merit Scholarship")
    assert out["verdict"] == "unknown"
    assert "profile.json" in out["summary"]
