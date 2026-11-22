"""A small eval runner: the same questions to each provider, side by side.

    jarvis eval --providers gemini,local [--file evals/general.jsonl]
    jarvis eval --providers gemini,local --file evals/notes.jsonl [--eval-notes evals/notes]

Each JSONL item has an "id", a "question" and a "mode" (default "general"):

- Phrases: "expect_any" (one must appear), "expect_all" (every one must appear) and
  "expect_none" (none may appear, e.g. a wrong "yes"); whole words, case-insensitive.
- **general**: expected phrases. The answer goes through the same general path as chat
  (general_reply): no tools, no notes, no memory. A hit contains any expected phrase as whole
  words (case-insensitive). Invariant: the general label is present and there are no [n]
  markers.
- **docs**: "expect_any" plus an optional "expect_source" (a file name), or
  "expect_not_found": true. Every provider gets the same retrieved passages through
  answer_question (no tools, so the text-only local model can answer). A hit needs the expected
  fact and, when given, a citation of the expected file; for not-found items, the not-found
  reply. Invariant: a found answer cites at least one passage and no made-up numbers.
  **Docs items only ever run on a public eval notes folder** (check_eval_notes): never the
  personal notes folder, because the passages are sent to every provider, Gemini included.
- **personal**: no expectation. A check, not a comparison: the question must route to personal
  mode by rule and be handled locally, with zero model calls (the router's classifier included).
  It runs on a throwaway data folder, and writes are refused (no confirmation).

Reports are JSON (evals/results/, gitignored) plus a printed table.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, ProviderError
from jarvis.prompts import GENERAL_LABEL, NOT_FOUND
from jarvis.rag.citations import cited_numbers

if TYPE_CHECKING:
    from jarvis.personal import PersonalAssistant
    from jarvis.rag.store import VectorStore

MODES = ("general", "docs", "personal")
PUBLIC_MARKER = ".public-eval-notes"


class EvalNotesError(RuntimeError):
    """The docs eval would run on notes that may be private."""


@dataclass
class EvalItem:
    id: str
    question: str
    expect_any: list[str]
    mode: str = "general"
    expect_source: str | None = None
    expect_not_found: bool = False
    expect_all: list[str] = field(default_factory=list)  # every phrase must appear
    expect_none: list[str] = field(default_factory=list)  # none may appear (e.g. a wrong "yes")


def check_eval_notes(folder: Path | str, private: list[Path]) -> Path:
    """Return the resolved eval notes folder, or refuse if it could hold personal data.

    It must exist, carry the PUBLIC_MARKER file, and neither equal, sit inside, nor contain any
    of the `private` folders (the personal notes folder and the data folder). Symlinks are
    resolved first, so a link into the personal notes is refused too.
    """
    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        raise EvalNotesError(f"Eval notes folder {folder} not found.")
    for p in private:
        q = Path(p).expanduser().resolve()
        if path == q or path.is_relative_to(q) or q.is_relative_to(path):
            raise EvalNotesError(
                f"Refusing to run the docs eval on {path}: it overlaps your personal notes or "
                f"data folder ({q}). Docs eval passages are sent to every provider, Gemini "
                "included, so only a separate public folder (evals/notes) is allowed."
            )
    if not (path / PUBLIC_MARKER).is_file():
        raise EvalNotesError(
            f"{path} has no {PUBLIC_MARKER} file. Add one only if everything in the folder is "
            "public: its passages are sent to every provider during the eval."
        )
    return path


def load_items(path: Path | str) -> list[EvalItem]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        d = json.loads(line)
        mode = d.get("mode", "general")
        exp = d.get("expect_any", [])
        not_found = bool(d.get("expect_not_found", False))
        source = d.get("expect_source")
        if not isinstance(d.get("id"), str) or not isinstance(d.get("question"), str):
            raise ValueError(f"{path}:{n}: needs string id and question")
        if mode not in MODES:
            raise ValueError(f"{path}:{n}: mode must be one of {', '.join(MODES)}")
        if not_found and mode != "docs":
            raise ValueError(f"{path}:{n}: expect_not_found is for docs items only")
        if source is not None and (mode != "docs" or not isinstance(source, str)):
            raise ValueError(f"{path}:{n}: expect_source must be a file name, docs items only")
        every, none = d.get("expect_all", []), d.get("expect_none", [])
        needs_phrases = mode == "general" or (mode == "docs" and not not_found)
        for key, val in (("expect_any", exp), ("expect_all", every), ("expect_none", none)):
            if not isinstance(val, list) or not all(isinstance(e, str) and e for e in val):
                raise ValueError(f"{path}:{n}: {key} must be a list of strings")
        if needs_phrases and not exp and not every:
            raise ValueError(f"{path}:{n}: needs expect_any or expect_all (a non-empty list)")
        items.append(EvalItem(d["id"], d["question"], exp, mode, source, not_found, every, none))
    return items


def _found(phrase: str, low: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", low) is not None


def _has_phrase(item: EvalItem, answer: str) -> bool:
    """Whole-word, case-insensitive: any of expect_any, all of expect_all, none of expect_none."""
    low = answer.lower()
    return (
        (not item.expect_any or any(_found(e, low) for e in item.expect_any))
        and all(_found(e, low) for e in item.expect_all)
        and not any(_found(e, low) for e in item.expect_none)
    )


def score_answer(item: EvalItem, answer: str) -> dict:
    """Score a general answer."""
    invariant_ok = GENERAL_LABEL in answer and not cited_numbers(answer)
    return {"hit": _has_phrase(item, answer), "invariant_ok": invariant_ok}


def _docs_answer(item: EvalItem, llm: LLMProvider, store: VectorStore,
                 max_distance: float | None) -> dict:  # fmt: skip
    from jarvis.rag.answer import answer_question

    ans = answer_question(item.question, store, llm, max_distance=max_distance)
    not_found = NOT_FOUND.lower() in ans.text.lower()
    cited = [c.source for c in ans.citations]
    source_ok = item.expect_source is None or any(Path(s).name == item.expect_source for s in cited)
    if item.expect_not_found:
        hit = not_found
    else:
        hit = not not_found and _has_phrase(item, ans.text) and source_ok
    invariant_ok = not ans.invalid_citations and (not_found or bool(cited))
    return {"answer": ans.text, "hit": hit, "invariant_ok": invariant_ok,
            "source_ok": source_ok, "citations": cited,
            "retrieved": [h.metadata.get("source", "") for h in ans.hits]}  # fmt: skip


class _Counting:
    """Wraps a provider to prove personal questions never reach it."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm, self.name, self.calls = llm, llm.name, 0

    def chat(self, system, messages, tools=None):
        self.calls += 1
        return self.llm.chat(system, messages, tools)


def _personal_check(item: EvalItem, llm: LLMProvider,
                    factory: Callable[[], PersonalAssistant]) -> dict:  # fmt: skip
    from jarvis.agent.executor import deny_all
    from jarvis.router import Mode, llm_classifier, route

    counting = _Counting(llm)
    r = route(item.question, classifier=llm_classifier(counting))
    answer = ""
    if r.mode is Mode.PERSONAL:
        answer = factory().handle(item.question, deny_all).text
    ok = r.mode is Mode.PERSONAL and counting.calls == 0
    return {"answer": answer, "mode": str(r.mode), "model_calls": counting.calls, "hit": ok,
            "invariant_ok": ok}  # fmt: skip


def run_eval(
    items: list[EvalItem],
    providers: dict[str, LLMProvider],
    clock: Clock,
    out_path: Path | None = None,
    *,
    docs_store: VectorStore | None = None,
    personal_factory: Callable[[], PersonalAssistant] | None = None,
    max_distance: float | None = 0.8,
    eval_notes: Path | None = None,
    delay: float = 0.0,
    sleep: Callable[[float], None] | None = None,
) -> dict:
    from jarvis.assistant import general_reply

    if any(i.mode == "docs" for i in items) and docs_store is None:
        raise EvalNotesError("Docs items need an index built from the public eval notes.")
    if any(i.mode == "personal" for i in items) and personal_factory is None:
        raise ValueError("Personal items need a throwaway personal data folder.")
    results = []
    pause = sleep or time.sleep
    for index, item in enumerate(items):
        if delay > 0 and index:
            pause(delay)  # stay under a free tier's requests-per-minute limit
        row: dict = {"id": item.id, "mode": item.mode, "question": item.question}
        for name, llm in providers.items():
            t0 = time.monotonic()
            try:
                if item.mode == "docs":
                    scored = _docs_answer(item, llm, docs_store, max_distance)
                elif item.mode == "personal":
                    scored = _personal_check(item, llm, personal_factory)
                else:
                    answer = general_reply(llm, clock, item.question)
                    scored = {"answer": answer, **score_answer(item, answer)}
            except ProviderError as exc:
                row[name] = {"error": str(exc), "seconds": round(time.monotonic() - t0, 2)}
                continue
            row[name] = {**scored, "seconds": round(time.monotonic() - t0, 2)}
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
    by_mode: dict[str, dict[str, list[int]]] = {}
    for name in providers:
        by_mode[name] = {}
        for r in results:
            hit = int(r[name].get("hit", False))
            tally = by_mode[name].setdefault(r["mode"], [0, 0])
            tally[0] += hit
            tally[1] += 1
    report = {"created": clock.now().isoformat(timespec="seconds"),
              "providers": list(providers), "items": len(items), "results": results,
              "summary": summary, "by_mode": by_mode}  # fmt: skip
    if eval_notes is not None:
        report["eval_notes"] = str(eval_notes)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def _cell(c: dict, mode: str) -> str:
    if "error" in c:
        return "ERR"
    if mode == "personal":
        return "local" if c["hit"] else f"MODEL x{c['model_calls']}"
    return ("hit" if c["hit"] else "miss") + ("" if c["invariant_ok"] else "!")


def format_table(report: dict) -> str:
    names = report["providers"]
    width = max([len(r["id"]) for r in report["results"]] + [8])
    head = f"{'question':<{width}}  {'mode':<8}  " + "  ".join(f"{n:<14}" for n in names)
    lines = [head, "-" * len(head)]
    for r in report["results"]:
        mode = r.get("mode", "general")
        cells = [f"{_cell(r[n], mode)} {r[n]['seconds']:>5.1f}s".ljust(14) for n in names]
        lines.append(f"{r['id']:<{width}}  {mode:<8}  " + "  ".join(cells))
    lines.append("-" * len(head))
    total = report["items"]
    cells = [f"{report['summary'][n]['hits']}/{total}".ljust(14) for n in names]
    lines.append(f"{'hits':<{width}}  {'':<8}  " + "  ".join(cells))
    modes = [m for m in MODES if any(r.get("mode", "general") == m for r in report["results"])]
    if len(modes) > 1:
        for n in names:
            tallies = report["by_mode"][n]
            parts = ", ".join(f"{m} {tallies[m][0]}/{tallies[m][1]}" for m in modes)
            lines.append(f"{n}: {parts}")
    notes = ["'!' = invariant broken (general: label missing or a [n] marker; docs: uncited "
             "or a made-up [n])"]  # fmt: skip
    if "personal" in modes:
        notes.append("personal: 'local' = routed to personal mode, no model called")
    lines += [f"({n})" for n in notes]
    return "\n".join(lines)
