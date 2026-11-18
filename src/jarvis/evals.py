"""A small eval runner: the same general questions to each provider, side by side.

    jarvis eval --providers gemini,local [--file evals/general.jsonl]

Each item is {"id", "question", "expect_any": [...]}. An answer scores a hit when it contains
any expected phrase as whole words (case-insensitive). The general-mode invariant is checked
on every answer: it must carry the general label and no [n] citation markers. Answers go
through the same general path as chat (general_reply): no tools, no notes, no memory, only
the question. Reports are JSON (evals/results/, gitignored) plus a printed table.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, ProviderError
from jarvis.prompts import GENERAL_LABEL
from jarvis.rag.citations import cited_numbers


@dataclass
class EvalItem:
    id: str
    question: str
    expect_any: list[str]


def load_items(path: Path | str) -> list[EvalItem]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        d = json.loads(line)
        exp = d.get("expect_any")
        if not isinstance(d.get("id"), str) or not isinstance(d.get("question"), str):
            raise ValueError(f"{path}:{n}: needs string id and question")
        if not isinstance(exp, list) or not exp or not all(isinstance(e, str) for e in exp):
            raise ValueError(f"{path}:{n}: expect_any must be a non-empty list of strings")
        items.append(EvalItem(d["id"], d["question"], exp))
    return items


def score_answer(item: EvalItem, answer: str) -> dict:
    low = answer.lower()
    hit = any(re.search(rf"(?<!\w){re.escape(e.lower())}(?!\w)", low) for e in item.expect_any)
    invariant_ok = GENERAL_LABEL in answer and not cited_numbers(answer)
    return {"hit": hit, "invariant_ok": invariant_ok}


def run_eval(items: list[EvalItem], providers: dict[str, LLMProvider], clock: Clock,
             out_path: Path | None = None) -> dict:  # fmt: skip
    from jarvis.assistant import general_reply

    results = []
    for item in items:
        row: dict = {"id": item.id, "question": item.question}
        for name, llm in providers.items():
            t0 = time.monotonic()
            try:
                answer = general_reply(llm, clock, item.question)
            except ProviderError as exc:
                row[name] = {"error": str(exc), "seconds": round(time.monotonic() - t0, 2)}
                continue
            row[name] = {"answer": answer, "seconds": round(time.monotonic() - t0, 2),
                         **score_answer(item, answer)}  # fmt: skip
        results.append(row)
    summary = {}
    for name in providers:
        rows = [r[name] for r in results]
        answered = [r for r in rows if "error" not in r]
        summary[name] = {
            "answered": len(answered),
            "hits": sum(r["hit"] for r in answered),
            "accuracy": round(sum(r["hit"] for r in answered) / len(items), 3) if items else 0.0,
            "invariant_ok": sum(r["invariant_ok"] for r in answered),
            "errors": len(rows) - len(answered),
            "mean_seconds": round(sum(r["seconds"] for r in answered) / len(answered), 2)
            if answered else None,
        }  # fmt: skip
    report = {"created": clock.now().isoformat(timespec="seconds"),
              "providers": list(providers), "items": len(items), "results": results,
              "summary": summary}  # fmt: skip
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def format_table(report: dict) -> str:
    names = report["providers"]
    width = max([len(r["id"]) for r in report["results"]] + [8])
    head = f"{'question':<{width}}  " + "  ".join(f"{n:<14}" for n in names)
    lines = [head, "-" * len(head)]
    for r in report["results"]:
        cells = []
        for n in names:
            c = r[n]
            mark = (
                "ERR"
                if "error" in c
                else ("hit" if c["hit"] else "miss") + ("" if c["invariant_ok"] else "!")
            )
            cells.append(f"{mark} {c['seconds']:>5.1f}s".ljust(14))
        lines.append(f"{r['id']:<{width}}  " + "  ".join(cells))
    lines.append("-" * len(head))
    total = report["items"]
    cells = [f"{report['summary'][n]['hits']}/{total}".ljust(14) for n in names]
    lines.append(f"{'hits':<{width}}  " + "  ".join(cells))
    lines.append("('!' = general-mode invariant broken: missing label or a citation marker)")
    return "\n".join(lines)
