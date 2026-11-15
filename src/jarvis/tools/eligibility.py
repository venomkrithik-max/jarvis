"""check_eligibility: student profile vs. criteria stated in one scheme's document.

Rules come from an LLM extractor whose output is validated (known field, valid operator, and the
quoted text must really occur in the cited chunk), plus a regex extractor that fills any fields
the LLM missed. Verdicts are conservative: no rules or any unknown criterion gives "unknown",
never "eligible". If a document states different rules for the same field (e.g. a separate income
limit per category) and the profile passes one but fails another, that field is "unknown" too.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from jarvis.llm.base import LLMProvider, Message, ToolSpec
from jarvis.profile import ProfileError, load_profile, with_derived
from jarvis.rag.answer import format_context
from jarvis.rag.store import Hit, VectorStore
from jarvis.text import split_sentences
from jarvis.tools.base import Effect, Tool, ToolContext

FIELD_OPS: dict[str, set[str]] = {
    "annual_family_income": {"<", "<="},
    "cgpa": {">=", ">"},
    "year": {"==", "in", ">=", "<="},
    "semester": {"==", "in", ">=", "<="},
    "domicile_state": {"=="},
    "course": {"==", "in"},
    "category": {"==", "in"},
    "gender": {"=="},
}
_NUMERIC = {"annual_family_income": int, "cgpa": float, "year": int, "semester": int}


@dataclass(frozen=True)
class Rule:
    field: str
    op: str
    value: Any  # int | float | str | tuple
    quote: str
    hit_index: int


@dataclass
class Reason:
    field: str
    op: str
    value: Any
    status: str  # pass | fail | unknown
    detail: str
    hit_index: int
    conflict: bool = False  # another rule for the same field disagrees


# ---- regex extraction -----------------------------------------------------------------------

STATES = [
    "andhra pradesh",
    "arunachal pradesh",
    "assam",
    "bihar",
    "chhattisgarh",
    "goa",
    "gujarat",
    "haryana",
    "himachal pradesh",
    "jharkhand",
    "karnataka",
    "kerala",
    "madhya pradesh",
    "maharashtra",
    "manipur",
    "meghalaya",
    "mizoram",
    "nagaland",
    "odisha",
    "punjab",
    "rajasthan",
    "sikkim",
    "tamil nadu",
    "telangana",
    "tripura",
    "uttar pradesh",
    "uttarakhand",
    "west bengal",
    "delhi",
    "jammu and kashmir",
    "puducherry",
]  # fmt: skip  (no "india": "resident of India" is nationality, not a state rule)
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
             "fourth": 4, "4th": 4, "final": 4}  # fmt: skip
_ORD = r"(?:first|second|third|fourth|final|1st|2nd|3rd|4th)"

_INCOME = re.compile(
    r"income[^.\n]{0,60}?\b(below|less than|under|not exceed(?:ing)?|not more than|up ?to"
    r"|maximum of|max(?:imum)?|within)\b[^\d₹\n]{0,12}(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)"
    r"\s*(lakhs?|lacs?|lpa)?",
    re.I,
)
_GPA_AFTER = re.compile(r"\b[cs]?gpa\b[^.\n]{0,40}?(\d{1,2}(?:\.\d{1,2})?)", re.I)
_GPA_BEFORE = re.compile(r"(\d{1,2}(?:\.\d{1,2})?)\s*(?:/\s*10\s*)?[cs]?gpa\b", re.I)
_DOMICILE = re.compile(
    r"\b(?:domicile|domiciled|residents?)\b[^.\n]{0,30}?\b(" + "|".join(STATES) + r")\b", re.I
)
_YEAR = re.compile(rf"\b{_ORD}(?:\s*(?:,|/|&|and|or)\s*{_ORD})*[\s-]+years?\b", re.I)
_ABOVE = re.compile(r"^\s*(?:or|and)\s+(?:above|higher)|^\s*onwards", re.I)


def parse_inr(number: str, unit: str | None) -> int:
    value = float(number.replace(",", ""))
    if unit:
        value *= 100_000
    return int(round(value))


def regex_extract_rules(hits: list[Hit]) -> list[Rule]:
    rules: list[Rule] = []
    for idx, hit in enumerate(hits):
        for line in split_sentences(hit.text):
            quote = line[:200]
            if m := _INCOME.search(line):
                strict = m.group(1).lower() in ("below", "less than", "under")
                value = parse_inr(m.group(2), m.group(3))
                rules.append(
                    Rule("annual_family_income", "<" if strict else "<=", value, quote, idx)
                )
            if m := (_GPA_AFTER.search(line) or _GPA_BEFORE.search(line)):
                gpa = float(m.group(1))
                if 0 < gpa <= 10:
                    rules.append(Rule("cgpa", ">=", gpa, quote, idx))
            if m := _DOMICILE.search(line):
                rules.append(Rule("domicile_state", "==", m.group(1).title(), quote, idx))
            if m := _YEAR.search(line):
                years = sorted({_ORDINALS[o.lower()] for o in re.findall(_ORD, m.group(0), re.I)})
                if _ABOVE.search(line[m.end() :]):
                    rules.append(Rule("year", ">=", years[0], quote, idx))
                elif len(years) > 1:
                    rules.append(Rule("year", "in", tuple(years), quote, idx))
                else:
                    rules.append(Rule("year", "==", years[0], quote, idx))
    seen: set[tuple] = set()
    unique = []
    for r in rules:
        if (key := (r.field, r.op, r.value)) not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ---- LLM extraction (validated) -------------------------------------------------------------

EXTRACT_SYSTEM = f"""Extract eligibility rules from the numbered sources. Reply with JSON only:
{{"rules": [{{"field": "...", "op": "...", "value": ..., "quote": "...", "source": n}}]}}
- field: one of {sorted(FIELD_OPS)}
- op: one of < <= >= > == in    (use "in" with a list value)
- value: rupees as a plain number for income; a number for cgpa/year/semester; else a string
- quote: text copied EXACTLY from that source that states the rule
- Only rules stated explicitly. If none: {{"rules": []}}"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _coerce(field: str, op: str, value: Any) -> Any:
    cast = _NUMERIC.get(field, str)
    if op == "in":
        if not isinstance(value, list) or not value:
            raise ValueError("'in' needs a non-empty list")
        return tuple(cast(v) for v in value)
    if isinstance(value, bool | list | dict):
        raise ValueError("bad value")
    return cast(value)


def llm_extract_rules(llm: LLMProvider, hits: list[Hit]) -> list[Rule]:
    reply = llm.chat(EXTRACT_SYSTEM, [Message("user", format_context(hits))]).text
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return []
    rules = []
    for raw in data.get("rules", []) if isinstance(data, dict) else []:
        try:
            field, op, quote, src = raw["field"], raw["op"], str(raw["quote"]), int(raw["source"])
            if field not in FIELD_OPS or op not in FIELD_OPS[field] or not 1 <= src <= len(hits):
                continue
            if not quote.strip() or _norm(quote) not in _norm(hits[src - 1].text):
                continue  # unverifiable quote: likely hallucinated
            if field == "domicile_state" and _norm(str(raw["value"])) not in STATES:
                continue  # e.g. "India": not a state, would wrongly fail every profile
            rules.append(Rule(field, op, _coerce(field, op, raw["value"]), quote, src - 1))
        except (KeyError, TypeError, ValueError):
            continue
    return rules


def extract_rules(hits: list[Hit], llm: LLMProvider | None = None) -> list[Rule]:
    from_llm: list[Rule] = []
    if llm is not None:
        try:
            from_llm = llm_extract_rules(llm, hits)
        except Exception:  # a flaky provider must not break the deterministic path
            from_llm = []
    covered = {r.field for r in from_llm}
    return from_llm + [r for r in regex_extract_rules(hits) if r.field not in covered]


# ---- evaluation (pure) ----------------------------------------------------------------------


def _inr(amount: float) -> str:
    """Indian digit grouping: 250000 -> 2,50,000."""
    digits = str(int(round(amount)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        head, groups = head[:-2], [head[-2:], *groups]
    return ",".join([g for g in [head, *groups] if g] + [tail])


def _fmt(field: str, value: Any) -> str:
    if field == "annual_family_income" and isinstance(value, int | float):
        return f"Rs {_inr(value)}"
    if isinstance(value, tuple):
        return " or ".join(map(str, value))
    return str(value)


def _check(rule: Rule, profile: dict[str, Any]) -> tuple[str, str]:
    if rule.field not in profile:
        return "unknown", f"your profile has no '{rule.field}'"
    mine = profile[rule.field]
    want = rule.value
    if isinstance(mine, str):
        mine = mine.casefold()
        want = (
            tuple(v.casefold() for v in want) if isinstance(want, tuple) else str(want).casefold()
        )
    ok = {
        "<": lambda: mine < want,
        "<=": lambda: mine <= want,
        ">": lambda: mine > want,
        ">=": lambda: mine >= want,
        "==": lambda: mine == want,
        "in": lambda: mine in want,
    }[rule.op]()
    requirement = f"{rule.field} {rule.op} {_fmt(rule.field, rule.value)}"
    detail = f"yours is {_fmt(rule.field, profile[rule.field])}; required {requirement}"
    return ("pass" if ok else "fail"), detail


def _requirement(r: Reason | Rule) -> str:
    return f"{r.field} {r.op} {_fmt(r.field, r.value)}"


def _mark_conflicts(reasons: list[Reason], profile: dict[str, Any]) -> list[Reason]:
    """Same field, different rules, and the profile passes some but fails others: we can't tell
    which rule applies (often a per-category limit), so each becomes "unknown" and names all."""
    by_field: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(reasons):
        by_field[r.field].append(i)
    out = list(reasons)
    for field, idxs in by_field.items():
        group = [reasons[i] for i in idxs]
        statuses = {r.status for r in group}
        if len({(r.op, r.value) for r in group}) < 2 or not {"pass", "fail"} <= statuses:
            continue
        stated = "; ".join(_requirement(r) for r in group)
        yours = _fmt(field, profile[field])
        detail = (
            f"the document gives conflicting rules for {field} ({stated}), possibly for "
            f"different categories; yours is {yours}, so check which rule applies to you"
        )
        for i in idxs:
            out[i] = replace(reasons[i], status="unknown", detail=detail, conflict=True)
    return out


def evaluate(profile: dict[str, Any], rules: list[Rule]) -> tuple[str, list[Reason]]:
    full = with_derived(profile)
    reasons = [
        Reason(r.field, r.op, r.value, *_check(r, full), hit_index=r.hit_index) for r in rules
    ]
    reasons = _mark_conflicts(reasons, full)
    statuses = {r.status for r in reasons}
    if "fail" in statuses:
        return "not_eligible", reasons
    if not reasons or "unknown" in statuses:
        return "unknown", reasons
    return "meets_listed_criteria", reasons


# ---- the tool -------------------------------------------------------------------------------

_VERDICT_TEXT = {
    "meets_listed_criteria": "You meet every criterion found",
    "not_eligible": "You do not meet at least one criterion",
    "unknown": "I can't confirm eligibility",
}
NOTE = "Based only on criteria found in this document; confirm on the official portal."


def make_eligibility_tool(
    store: VectorStore, llm: LLMProvider | None, profile_path: Path, max_distance: float | None
) -> Tool:
    spec = ToolSpec(
        name="check_eligibility",
        description="Check the student's profile (data/profile.json: semester, CGPA, family "
        "income, domicile...) against the eligibility criteria stated in one scheme's document. "
        "Returns a verdict (meets_listed_criteria / not_eligible / unknown), a reason per "
        "criterion, and citations. Only criteria found in the document are checked.",
        parameters={
            "type": "object",
            "properties": {
                "scheme": {"type": "string", "minLength": 1, "maxLength": 300,
                           "description": "Scheme or opportunity name, e.g. 'Example Merit "
                           "Scholarship'. The best-matching indexed document is used."},
                "source": {"type": "string", "maxLength": 300,
                           "description": "Optional exact document path (a citation's "
                           "'source'), to pin the check to one document."},
            },
            "required": ["scheme"],
            "additionalProperties": False,
        },
    )  # fmt: skip

    def unknown(summary: str) -> dict:
        return {"verdict": "unknown", "reasons": [], "summary": summary, "note": NOTE}

    def not_found(message: str) -> dict:
        return {**unknown(message), "found": False, "message": message}

    def run(args: dict, ctx: ToolContext) -> dict:
        try:
            profile = load_profile(profile_path)
        except ProfileError as exc:
            return unknown(f"Your profile.json is invalid: {exc}")
        if profile is None:
            return unknown(f"No student profile (profile.json) found at {profile_path}. Copy "
                           "profile.example.json there and fill it in.")  # fmt: skip

        source = args.get("source")
        if not source:
            top = store.query(f"{args['scheme']} eligibility criteria", k=3)
            if max_distance is not None:
                top = [h for h in top if h.distance <= max_distance]
            if not top:
                return not_found(f"No indexed document matches {args['scheme']!r}.")
            source = str(top[0].metadata["source"])
        hits = store.get_source_chunks(source)
        if not hits:
            return not_found(f"No indexed document at {source!r}.")

        verdict, reasons = evaluate(profile, extract_rules(hits, llm))
        doc_n = ctx.ledger.cite(hits[0])
        title = hits[0].metadata.get("title", source)
        out_reasons = []
        parts = []
        for r in reasons:
            n = ctx.ledger.cite(hits[r.hit_index])
            value = list(r.value) if isinstance(r.value, tuple) else r.value
            out_reasons.append({"field": r.field, "op": r.op, "value": value,
                                "status": r.status, "detail": r.detail, "cite": n,
                                "conflict": r.conflict})  # fmt: skip
            if r.conflict:
                parts.append(f"{_requirement(r)}: CONFLICTING RULE [{n}]")
            else:
                parts.append(f"{r.field}: {r.status.upper()} ({r.detail}) [{n}]")
        if conflicted := sorted({r.field for r in reasons if r.conflict}):
            details = {r.field: r.detail for r in reasons if r.conflict}
            parts.extend(f"{f}: UNKNOWN ({details[f]})" for f in conflicted)
        if not reasons:
            parts.append("no machine-readable criteria were found in the document")
        summary = f"{_VERDICT_TEXT[verdict]} for {title} [{doc_n}]. " + "; ".join(parts) + "."
        return {
            "verdict": verdict,
            "document": {"title": title, "source": source, "n": doc_n},
            "reasons": out_reasons,
            "summary": summary,
            "note": NOTE,
        }

    return Tool(spec, Effect.READ, run)
