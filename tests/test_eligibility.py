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


# ---- review fix 3: conflicting rules for one field -----------------------------------------

TWO_LIMITS = [
    Rule("annual_family_income", "<", 250000, "General: income below Rs 2,50,000", 0),
    Rule("annual_family_income", "<=", 800000, "SC/ST: income up to Rs 8 lakh", 1),
]


def test_conflicting_rules_with_mixed_outcomes_are_unknown_and_both_shown():
    verdict, reasons = evaluate({**PROFILE, "annual_family_income": 500000}, TWO_LIMITS)
    assert verdict == "unknown"
    assert [(r.value, r.status, r.conflict) for r in reasons] == [
        (250000, "unknown", True),
        (800000, "unknown", True),
    ]
    for r in reasons:
        assert "Rs 2,50,000" in r.detail and "Rs 8,00,000" in r.detail


def test_conflicting_rules_that_agree_keep_their_outcome():
    # passes every stated limit, so whichever applies is met
    assert evaluate(PROFILE, TWO_LIMITS)[0] == "meets_listed_criteria"
    # fails every stated limit, so whichever applies is failed
    assert evaluate({**PROFILE, "annual_family_income": 900000}, TWO_LIMITS)[0] == "not_eligible"


def test_conflict_does_not_hide_a_real_failure_elsewhere():
    rules = [*TWO_LIMITS, Rule("cgpa", ">=", 9.0, "q", 0)]
    verdict, _ = evaluate({**PROFILE, "annual_family_income": 500000}, rules)
    assert verdict == "not_eligible"


def test_regex_keeps_both_category_limits():
    text = (
        "Annual family income for General merit students must be below Rs 2,50,000. "
        "For SC/ST students the annual family income should not exceed Rs 8 lakh."
    )
    got = triples(regex_extract_rules([hit(text)]))
    assert {("annual_family_income", "<", 250000), ("annual_family_income", "<=", 800000)} <= got


def test_tool_reports_conflict_in_summary(make_tools, clock, raw_dir, store, profile_path):
    from jarvis.ingest.pipeline import ingest_dir

    (raw_dir / "category_limits.txt").write_text(
        "SYNTHETIC TEST FIXTURE: Example Category Scholarship\n"
        "Annual family income for General merit students must be below Rs 1,00,000. "
        "For SC/ST students the annual family income should not exceed Rs 8 lakh.\n"
    )
    ingest_dir(raw_dir, store)
    out, _ = run_tool(make_tools(clock), "check_eligibility", scheme="x",
                      source="category_limits.txt")  # fmt: skip
    assert out["verdict"] == "unknown"
    income = [r for r in out["reasons"] if r["field"] == "annual_family_income"]
    assert len(income) == 2 and all(r["conflict"] for r in income)
    assert "conflicting" in out["summary"].lower()


# ---- review fix 4: "India" is not a state ---------------------------------------------------


def test_resident_of_india_is_not_a_domicile_state_rule():
    text = "Applicant must be a resident of India. Annual family income below Rs 2,50,000."
    rules = regex_extract_rules([hit(text)])
    assert "domicile_state" not in {r.field for r in rules}
    assert evaluate(PROFILE, rules)[0] == "meets_listed_criteria"  # StateX profile


def test_state_after_india_is_still_found():
    text = "Applicants must be residents of India and domiciled in StateX."
    assert ("domicile_state", "==", "StateX") in triples(regex_extract_rules([hit(text)]))


def test_llm_domicile_india_is_dropped():
    hits = [hit("Applicant must be a resident of India.")]
    reply = {"rules": [{"field": "domicile_state", "op": "==", "value": "India",
                        "quote": "resident of India", "source": 1}]}  # fmt: skip
    llm = FakeProvider(script=[LLMResponse(text=json.dumps(reply))])
    assert llm_extract_rules(llm, hits) == []


@pytest.mark.parametrize(
    ("amount", "text"),
    [(999, "999"), (1000, "1,000"), (250000, "2,50,000"), (10000000, "1,00,00,000")],
)
def test_indian_rupee_grouping(amount, text):
    from jarvis.tools.eligibility import _inr

    assert _inr(amount) == text
