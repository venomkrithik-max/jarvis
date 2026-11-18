"""Assistant: routes each question, shows the mode, applies the general-mode label, and adds a
labelled general answer when the docs come up empty."""

import pytest

from jarvis.assistant import Assistant
from jarvis.llm.base import LLMResponse
from jarvis.llm.fake import FakeProvider, tool_call
from jarvis.personal import PersonalAssistant
from jarvis.prompts import GENERAL_LABEL, NOT_FOUND
from jarvis.router import Mode
from jarvis.tools.reminders import ReminderStore


@pytest.fixture
def make_assistant(tools, clock, tmp_path):
    def _make(script=None, confirm=lambda call, verdict: True, **kw):
        llm = FakeProvider(script=script)
        personal = PersonalAssistant(
            reminders=ReminderStore(tmp_path / "reminders.json", clock),
            memory_path=tmp_path / "memory.json",
            clock=clock,
        )
        return Assistant(llm, tools, personal, clock, confirm=confirm, **kw), llm

    return _make


def test_docs_question_is_answered_with_citations_and_mode(make_assistant):
    a, _ = make_assistant([
        tool_call("search_docs", query="examination fee last date"),
        LLMResponse(text="The last date is 20 November 2026 [1]."),
    ])  # fmt: skip
    r = a.ask("according to my notes, when is the exam fee due?")
    assert r.mode is Mode.DOCS and r.render().startswith("[docs] ")
    assert r.citations[0].source == "sample_circular.txt"


def test_general_mode_is_labelled_uncited_and_private(make_assistant):
    a, llm = make_assistant([LLMResponse(text="Recursion is a function calling itself [1].")])
    r = a.ask("What is recursion?")
    assert r.mode is Mode.GENERAL and r.citations == []
    assert r.text == f"{GENERAL_LABEL}\nRecursion is a function calling itself."
    assert r.render().startswith("[general] [General answer, not from your documents]")
    call = llm.calls[0]
    assert call.tools == []  # no document tools in general mode
    assert [m.content for m in call.messages] == ["What is recursion?"]


def test_not_found_in_docs_gets_an_automatic_labelled_general_answer(make_assistant):
    a, llm = make_assistant([
        tool_call("search_docs", query="who runs the merit scholarship"),
        LLMResponse(text=NOT_FOUND),
        LLMResponse(text="Scholarship trusts are usually run by foundations."),
    ])  # fmt: skip
    r = a.ask("what do my notes say about who runs the Example Merit Scholarship?")
    assert r.mode is Mode.DOCS and r.fallback
    assert r.text.startswith(NOT_FOUND) and r.citations == []
    assert f"{GENERAL_LABEL}\nScholarship trusts" in r.text
    assert r.render().startswith("[docs -> general] ")
    assert llm.calls[2].tools == []  # the general answer gets no tools
    assert [m.content for m in llm.calls[2].messages] == [
        "what do my notes say about who runs the Example Merit Scholarship?"
    ]


def test_deadline_questions_get_the_same_fallback_no_portal_refusal(make_assistant):
    a, llm = make_assistant([
        tool_call("search_docs", query="pragati last date"),
        LLMResponse(text=NOT_FOUND),
        LLMResponse(text="It varies by year."),
    ])  # fmt: skip
    r = a.ask("according to my notes, when is the last date for the Pragati scholarship?")
    assert r.fallback and GENERAL_LABEL in r.text and "portal" not in r.text.lower()
    assert len(llm.calls) == 3


def test_ungrounded_docs_answer_stays_labelled_and_uncited(make_assistant):
    a, llm = make_assistant([
        LLMResponse(text="It's usually 31 October."),
        LLMResponse(text="It's usually 31 October."),
    ])  # fmt: skip
    r = a.ask("what is in my notes about the hostel fee?")
    assert r.mode is Mode.DOCS and r.stop_reason == "ungrounded" and not r.fallback
    assert r.text.startswith(GENERAL_LABEL) and r.citations == []
    assert len(llm.calls) == 2  # search nudge, then the labelled answer; no extra call


def test_forced_general_mode(make_assistant):
    a, _ = make_assistant([LLMResponse(text="Typically in October.")])
    r = a.ask("what do my notes say about the Pragati deadline?", mode=Mode.GENERAL)
    assert r.mode is Mode.GENERAL and r.text.startswith(GENERAL_LABEL)


def test_personal_reminder_is_local_and_confirmed(make_assistant, tmp_path, clock):
    asked = []
    a, llm = make_assistant(confirm=lambda call, verdict: asked.append(call.name) or True)
    r = a.ask("remind me to pay the exam fee on 2026-11-19")
    assert r.mode is Mode.PERSONAL and asked == ["set_reminder"]
    assert "19 Nov 2026" in r.text and llm.calls == []  # no LLM involved
    [saved] = ReminderStore(tmp_path / "reminders.json", clock).list()
    assert saved.text == "pay the exam fee"


def test_personal_reminder_declined_saves_nothing(make_assistant, tmp_path, clock):
    a, _ = make_assistant(confirm=lambda call, verdict: False)
    r = a.ask("remind me to pay the exam fee on 2026-11-19")
    assert "not saved" in r.text.lower()
    assert ReminderStore(tmp_path / "reminders.json", clock).list() == []


def test_listing_reminders_is_rendered_locally(make_assistant):
    a, llm = make_assistant()
    a.ask("remind me to pay the exam fee on 2026-11-19")
    r = a.ask("what are my reminders?")
    assert "pay the exam fee" in r.text and llm.calls == []


# ---- step D: notes and tasks ----------------------------------------------------------------


def mem_entries(tmp_path):
    import json

    path = tmp_path / "memory.json"
    return json.loads(path.read_text())["entries"] if path.exists() else []


@pytest.mark.parametrize(
    ("question", "kind", "text"),
    [
        ("note that the lab exam is in room 204", "note", "the lab exam is in room 204"),
        ("remember that my hostel room is B-12", "note", "my hostel room is B-12"),
        ("Note: bring the calculator", "note", "bring the calculator"),
        ("add a task: finish the DBMS lab record", "task", "finish the DBMS lab record"),
        ("add buy printer paper to my to-do list", "task", "buy printer paper"),
    ],
)
def test_explicit_save_requests_are_confirmed_and_saved(make_assistant, tmp_path, question,
                                                        kind, text):  # fmt: skip
    asked = []
    a, llm = make_assistant(confirm=lambda call, verdict: asked.append(call.name) or True)
    r = a.ask(question)
    assert r.mode is Mode.PERSONAL and len(asked) == 1 and llm.calls == []
    [entry] = mem_entries(tmp_path)
    assert (entry["kind"], entry["text"]) == (kind, text)


def test_task_with_a_due_date(make_assistant, tmp_path):
    a, _ = make_assistant()
    a.ask("add a task: submit the lab record by friday")
    [entry] = mem_entries(tmp_path)
    assert entry["text"] == "submit the lab record" and entry["due"].startswith("2026-11-20")


def test_declined_save_writes_nothing(make_assistant, tmp_path):
    a, _ = make_assistant(confirm=lambda call, verdict: False)
    assert "not saved" in a.ask("note that the lab exam is in room 204").text.lower()
    assert mem_entries(tmp_path) == []


def test_sensitive_save_is_refused_before_asking(make_assistant, tmp_path):
    asked = []
    a, _ = make_assistant(confirm=lambda call, verdict: asked.append(1) or True)
    r = a.ask("note that my USN is 1VV21AI001")
    assert asked == [] and mem_entries(tmp_path) == []
    assert "won't save" in r.text and "USN" in r.text


def test_questions_never_save_anything(make_assistant, tmp_path):
    a, _ = make_assistant()
    for q in ["remember how recursion works", "what is a task scheduler?", "show my notes"]:
        a.ask(q)
    assert mem_entries(tmp_path) == []


def test_list_tasks_notes_and_search_are_local(make_assistant):
    a, llm = make_assistant()
    a.ask("add a task: finish the DBMS lab record")
    a.ask("note that the lab exam is in room 204")
    a.ask("note that hostel wifi resets at midnight")
    tasks = a.ask("what are my tasks?").text
    assert "finish the DBMS lab record" in tasks and "room 204" not in tasks
    notes = a.ask("show my notes").text
    assert "room 204" in notes and "midnight" in notes and "DBMS" not in notes
    found = a.ask("what did I note about the lab exam?").text
    assert "room 204" in found and "midnight" not in found
    assert llm.calls == []  # personal data never went to the model


def test_complete_task_by_id(make_assistant, tmp_path):
    a, _ = make_assistant()
    a.ask("add a task: pay hostel fee")
    task_id = mem_entries(tmp_path)[0]["id"]
    r = a.ask(f"mark task {task_id} done")
    assert "done" in r.text.lower() and mem_entries(tmp_path)[0]["done"] is True
    assert "pay hostel fee" not in a.ask("what are my tasks").text


# ---- step 4: repeating reminders and snooze -------------------------------------------------


def test_repeating_reminder_from_chat(make_assistant, tmp_path, clock):
    a, llm = make_assistant()
    r = a.ask("remind me to stretch every weekday at 9am")
    assert r.mode is Mode.PERSONAL and "every weekday" in r.text and llm.calls == []
    [saved] = ReminderStore(tmp_path / "reminders.json", clock).list()
    assert (saved.text, saved.repeat) == ("stretch", "weekdays")
    assert saved.due == "2026-11-16T09:00:00+05:30"  # Sun now -> Mon 09:00


def test_interval_reminder_without_a_time_starts_one_interval_from_now(make_assistant, tmp_path,
                                                                        clock):  # fmt: skip
    a, _ = make_assistant()
    a.ask("remind me to drink water every 2 hours")
    [saved] = ReminderStore(tmp_path / "reminders.json", clock).list()
    assert saved.due == "2026-11-15T12:00:00+05:30" and saved.repeat == "every 120 minutes"


def test_snooze_from_chat_is_confirmed_and_moves_the_last_fired_reminder(
    make_assistant, tmp_path, clock
):
    asked = []
    a, llm = make_assistant(confirm=lambda call, verdict: asked.append(call.name) or True)
    store = ReminderStore(tmp_path / "reminders.json", clock)
    r = store.add("call home", "2026-11-15T10:05")
    clock.advance(minutes=6)
    store.mark_notified(r.id)
    reply = a.ask("snooze 15 minutes")
    assert reply.mode is Mode.PERSONAL and asked == ["snooze_reminder"] and llm.calls == []
    assert "10:21" in reply.text
    assert store.list()[0].due_at.strftime("%H:%M") == "10:21"


def test_snooze_with_nothing_recent_explains(make_assistant):
    a, _ = make_assistant()
    r = a.ask("snooze 10 minutes")
    assert r.mode is Mode.PERSONAL and "nothing to snooze" in r.text.lower()


def test_snooze_by_id(make_assistant, tmp_path, clock):
    a, _ = make_assistant()
    store = ReminderStore(tmp_path / "reminders.json", clock)
    r = store.add("call home", "2026-11-15T18:00")
    reply = a.ask(f"snooze {r.id} until tomorrow")
    assert "Mon 16 Nov 18:00" in reply.text


# ---- step 6: duplicate notes ----------------------------------------------------------------


def test_exact_duplicate_note_is_not_saved_again_and_not_asked(make_assistant, tmp_path):
    asked = []
    a, _ = make_assistant(confirm=lambda call, verdict: asked.append(call.name) or True)
    a.ask("note that the lab exam is in room 204")
    r = a.ask("note that The lab exam is in room 204.")
    assert "already noted" in r.text.lower() and asked == ["save_note"]
    assert len(mem_entries(tmp_path)) == 1


def test_near_duplicate_note_updates_the_existing_one(make_assistant, tmp_path):
    a, _ = make_assistant()
    a.ask("note that meeting with Asha moved to Friday")
    r = a.ask("note that meeting with Asha is moved to Friday")
    [entry] = mem_entries(tmp_path)
    assert "updated" in r.text.lower() and entry["text"] == "meeting with Asha is moved to Friday"
