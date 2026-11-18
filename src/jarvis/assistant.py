"""The front door: route a question, run the right mode, and label the reply with its mode.

- docs: the cited agent over your notes folder (citations, nudges, labels).
- general: one LLM call with no tools and no personal data; always labelled and
  stripped of [n] markers, so it can never look cited.
- personal: local handler (personal.py); no LLM call.

Fallback: when docs mode finds nothing, the reply says so and adds a labelled general answer
(shown as `[docs -> general]`). An ungrounded docs answer is already labelled and is returned
as is. A general answer is never presented as cited.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from jarvis.agent.executor import Confirm, ToolTrace, deny_all
from jarvis.agent.loop import Agent
from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, Message
from jarvis.personal import PersonalAssistant
from jarvis.prompts import GENERAL_LABEL, GENERAL_SYSTEM_PROMPT, NOT_FOUND
from jarvis.rag.citations import Citation, cited_numbers, strip_markers
from jarvis.router import Classifier, Mode, Route, route
from jarvis.tools.base import ToolRegistry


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
    ) -> None:
        self.llm = llm
        self.personal = personal
        self.clock = clock
        self.confirm = confirm
        self.classifier = classifier
        self.agent = Agent(llm, docs_tools, clock, max_turns=max_turns, confirm=confirm)

    def general_answer(self, question: str) -> str:
        """No tools, no memory: only the question (and today's date) is sent."""
        now = self.clock.now()
        system = f"{GENERAL_SYSTEM_PROMPT}\n\nToday is {now:%A %d %B %Y}."
        text = self.llm.chat(system, [Message("user", question)], []).text.strip()
        text = strip_markers(text, set(cited_numbers(text))).strip()
        return f"{GENERAL_LABEL}\n{text}"

    def ask(self, question: str, mode: Mode | None = None) -> Reply:
        r = route(question, classifier=self.classifier, force=mode)
        if r.mode is Mode.PERSONAL:
            p = self.personal.handle(question, self.confirm)
            return Reply(Mode.PERSONAL, p.text, r, trace=p.trace, stop_reason="personal")
        if r.mode is Mode.GENERAL:
            return Reply(Mode.GENERAL, self.general_answer(question), r, stop_reason="general")

        res = self.agent.run(question)
        reply = Reply(Mode.DOCS, res.text, r, res.citations, res.sources, res.trace,
                      res.stop_reason)  # fmt: skip
        if res.stop_reason != "not_found":
            return reply  # cited, unverified (with sources), or ungrounded (already labelled)
        reply.text = f"{NOT_FOUND}\n\n{self.general_answer(question)}"
        reply.fallback = True
        return reply
