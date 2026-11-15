"""The front door: route a question, run the right mode, and label the reply with its mode.

- student: the cited agent over data/raw (unchanged rules: citations, nudges, labels).
- general: one LLM call with no tools, no profile and no personal data; always labelled and
  stripped of [n] markers, so it can never look cited.
- personal: local handler (personal.py); no LLM call.

Fallback after a student-mode NOT_FOUND (or an ungrounded student answer):
- deadline / fee / eligibility / amount / date questions: no guessing from model memory. Say it's
  not in the documents, point to the official portal, and only *offer* a general answer.
- anything else: automatically add a labelled general answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from jarvis.agent.executor import Confirm, ToolTrace, deny_all
from jarvis.agent.loop import Agent
from jarvis.clock import Clock
from jarvis.llm.base import LLMProvider, Message
from jarvis.personal import PersonalAssistant
from jarvis.prompts import GENERAL_LABEL, GENERAL_SYSTEM_PROMPT, NOT_FOUND, OFFER_GENERAL
from jarvis.rag.citations import Citation, cited_numbers, strip_markers
from jarvis.router import Classifier, Mode, Route, is_high_stakes, portal_hint, route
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
    fallback: bool = False  # student mode found nothing; a general answer was added
    offer_general: bool = False  # high-stakes question not in the docs; general only on request

    @property
    def label(self) -> str:
        return f"[{self.mode} -> general]" if self.fallback else f"[{self.mode}]"

    def render(self) -> str:
        return f"{self.label} {self.text}"


class Assistant:
    def __init__(
        self,
        llm: LLMProvider,
        student_tools: ToolRegistry,
        personal: PersonalAssistant,
        clock: Clock,
        profile_path: Path,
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
        self.agent = Agent(llm, student_tools, clock, profile_path, max_turns=max_turns,
                           confirm=confirm)  # fmt: skip

    def general_answer(self, question: str) -> str:
        """No tools, no profile, no memory: only the question (and today's date) is sent."""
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
        reply = Reply(Mode.STUDENT, res.text, r, res.citations, res.sources, res.trace,
                      res.stop_reason)  # fmt: skip
        if res.stop_reason not in ("not_found", "ungrounded"):
            return reply
        if is_high_stakes(question):
            reply.text = f"{NOT_FOUND} {portal_hint(question)}\n{OFFER_GENERAL}"
            reply.offer_general = True
            reply.citations = []
            return reply
        if res.stop_reason == "ungrounded":
            return reply  # already a labelled, uncited answer
        reply.text = f"{NOT_FOUND}\n\n{self.general_answer(question)}"
        reply.fallback = True
        return reply
