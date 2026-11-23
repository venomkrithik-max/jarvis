"""The front door: route a question, run the right mode, and label the reply with its mode.

- docs: the cited agent over your notes folder (citations, nudges, labels).
- general: one LLM call with no tools and no personal data; always labelled and
  stripped of [n] markers, so it can never look cited.
- personal: local handler (personal.py); no LLM call.

Private notes (JARVIS_DOCS_PROVIDER=local|auto, see rag/privacy.py): Jarvis retrieves the
passages itself before any model call. Nothing under the cutoff -> "not found", no model call.
Any private passage (or mode `local`) -> the local model answers from those passages, cited and
cite-checked, with no general fallback and no silent switch to Gemini. Only all-public passages
may go to the main provider's agent, whose search tool then returns public passages only.
Turns answered from private passages are never replayed to the main provider.

Fallback: when docs mode finds nothing, the reply says so and adds a labelled general answer
(shown as `[docs -> general]`). An ungrounded docs answer is already labelled and is returned
as is. A general answer is never presented as cited.

Session history (for follow-ups): the last MAX_TURNS_KEPT docs/general exchanges, held in this
object only. It is never written to disk and is gone when the session ends (or on
clear_history / `/new`).
- Personal-mode turns are never recorded, and neither is any turn where the sensitive-data
  filter flags the question or the answer.
- Citation markers are stripped from stored answers.
- Docs mode sees docs and general turns. General mode sees general turns only, so a general
  call never carries text from the user's notes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from jarvis.agent.executor import Confirm, ToolTrace, deny_all
from jarvis.agent.loop import Agent
from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, Message
from jarvis.personal import PersonalAssistant
from jarvis.prompts import GENERAL_LABEL, GENERAL_SYSTEM_PROMPT, LOCAL_LABEL, NOT_FOUND
from jarvis.rag.citations import Citation, cited_numbers, strip_markers
from jarvis.rag.privacy import DocsGate
from jarvis.router import Classifier, Mode, Route, route
from jarvis.sensitive import find_sensitive
from jarvis.tools.base import ToolRegistry

MAX_TURNS_KEPT = 6
MAX_HISTORY_CHARS = 6000


def general_reply(llm: LLMProvider, clock: Clock, question: str,
                  history: list[Message] | None = None) -> str:  # fmt: skip
    """One general-mode answer: no tools, no notes, no memory; labelled and never cited.
    Answers from the local model also carry LOCAL_LABEL."""
    system = f"{GENERAL_SYSTEM_PROMPT}\n\nToday is {clock.now():%A %d %B %Y}."
    text = llm.chat(system, [*(history or []), Message("user", question)], []).text.strip()
    text = strip_markers(text, set(cited_numbers(text))).strip()
    label = (
        f"{LOCAL_LABEL} {GENERAL_LABEL}" if getattr(llm, "name", "") == "local" else GENERAL_LABEL
    )
    return f"{label}\n{text}"


@dataclass
class Turn:
    mode: Mode
    question: str
    answer: str
    private: bool = False  # answered from private passages: never replayed to a cloud model


@dataclass
class Reply:
    mode: Mode
    text: str
    route: Route
    citations: list[Citation] = field(default_factory=list)
    sources: list[Citation] = field(default_factory=list)
    trace: list[ToolTrace] = field(default_factory=list)
    stop_reason: str = ""
    fallback: bool = False  # docs mode found nothing; a labelled general answer was added
    private: bool = False  # answered by the local model from private passages
    detail: str = ""  # how docs mode decided who answers (shown by --trace)

    @property
    def label(self) -> str:
        return f"[{self.mode} -> general]" if self.fallback else f"[{self.mode}]"

    def render(self) -> str:
        return f"{self.label} {self.text}"


class Assistant:
    def __init__(
        self,
        llm: LLMProvider,
        docs_tools: ToolRegistry,
        personal: PersonalAssistant,
        clock: Clock,
        *,
        confirm: Confirm = deny_all,
        classifier: Classifier | None = None,
        max_turns: int = 8,
        general_llm: LLMProvider | None = None,
        docs_gate: DocsGate | None = None,
        subjects: Callable[[str], str | None] | None = None,
    ) -> None:
        self.llm = llm
        self.general_llm = general_llm or llm  # e.g. the local model for general answers
        self.personal = personal
        self.clock = clock
        self.confirm = confirm
        self.classifier = classifier
        self.docs_gate = docs_gate
        self.subjects = subjects  # close-match routing (only with a docs gate)
        self.agent = Agent(llm, docs_tools, clock, max_turns=max_turns, confirm=confirm)
        self.history: list[Turn] = []

    # ---- session history ----------------------------------------------------------------------

    def clear_history(self) -> None:
        self.history.clear()

    def _remember(self, question: str, reply: Reply) -> None:
        if reply.mode is Mode.PERSONAL:
            return
        answer = strip_markers(reply.text, set(cited_numbers(reply.text))).strip()
        if find_sensitive(question) or find_sensitive(answer):
            return
        self.history.append(Turn(reply.mode, question, answer, reply.private))
        del self.history[:-MAX_TURNS_KEPT]
        while (
            len(self.history) > 1
            and sum(len(t.question) + len(t.answer) for t in self.history) > MAX_HISTORY_CHARS
        ):
            self.history.pop(0)

    def _history(self, mode: Mode, *, private_ok: bool = False) -> list[Message]:
        turns = [t for t in self.history if (mode is Mode.DOCS or t.mode is Mode.GENERAL)
                 and (private_ok or not t.private)]  # fmt: skip
        return [m for t in turns for m in (Message("user", t.question),
                                           Message("assistant", t.answer))]  # fmt: skip

    def general_answer(self, question: str) -> str:
        """No tools, no memory: the question, today's date and earlier *general* turns only."""
        return general_reply(self.general_llm, self.clock, question, self._history(Mode.GENERAL))

    def ask(self, question: str, mode: Mode | None = None) -> Reply:
        reply = self._ask(question, mode)
        self._remember(question, reply)
        return reply

    def _ask(self, question: str, mode: Mode | None) -> Reply:
        previous = self.history[-1].mode if self.history else None
        r = route(question, classifier=self.classifier, force=mode, previous=previous,
                  subjects=self.subjects)  # fmt: skip
        if r.mode is Mode.PERSONAL:
            p = self.personal.handle(question, self.confirm)
            return Reply(Mode.PERSONAL, p.text, r, trace=p.trace, stop_reason="personal")
        if r.mode is Mode.GENERAL:
            return Reply(Mode.GENERAL, self.general_answer(question), r, stop_reason="general")

        detail = ""
        if (gate := self.docs_gate) is not None:
            hits = gate.retrieve(question)  # on this Mac, before any model call
            if not hits:
                reply = Reply(Mode.DOCS, NOT_FOUND, r, stop_reason="not_found",
                              detail="no passage close enough; no model was called")  # fmt: skip
                return self._close_match_fallback(question, reply)
            private = gate.private_hits(hits)
            if gate.mode == "local" or private:
                return self._close_match_fallback(
                    question, self._local_docs(question, hits, private, r)
                )
            detail = f"all {len(hits)} passages public; main provider, public-only search"
        res = self.agent.run(question, history=self._history(Mode.DOCS))
        reply = Reply(Mode.DOCS, res.text, r, res.citations, res.sources, res.trace,
                      res.stop_reason)  # fmt: skip
        reply.detail = detail
        if res.stop_reason != "not_found":
            return reply  # cited, unverified (with sources), or ungrounded (already labelled)
        reply.text = f"{NOT_FOUND}\n\n{self.general_answer(question)}"
        reply.fallback = True
        return reply

    def _close_match_fallback(self, question: str, reply: Reply) -> Reply:
        """A close-match question never asked about the notes explicitly: if they don't answer
        it, add the usual labelled general answer (question only, no notes)."""
        if reply.stop_reason != "not_found" or reply.route.stage != "close-match":
            return reply
        reply.text = f"{NOT_FOUND}\n\n{self.general_answer(question)}"
        reply.fallback = True
        return reply

    def _local_docs(self, question: str, hits, private, r: Route) -> Reply:
        gate = self.docs_gate
        res = gate.answer_locally(question, hits, self._history(Mode.DOCS, private_ok=True))
        names = sorted({str(h.metadata.get("source", "?")) for h in private})
        why = (f"private passages from {', '.join(names)}" if names
               else "JARVIS_DOCS_PROVIDER=local")  # fmt: skip
        detail = (f"answered by the local model from {len(res.sources)} passages Jarvis retrieved "
                  f"({why}); {res.calls} model call(s), nothing sent to Gemini")  # fmt: skip
        if res.budget_note:
            detail += f"; {res.budget_note}"
        text = res.text if res.stop_reason == "not_found" else f"{LOCAL_LABEL} {res.text}"
        return Reply(Mode.DOCS, text, r, res.citations, res.sources, [], res.stop_reason,
                     private=True, detail=detail)  # fmt: skip
