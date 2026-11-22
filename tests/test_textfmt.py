"""plain_text(): Markdown bold and bullets rendered plainly for the terminal; citations kept."""

import pytest

from jarvis.textfmt import plain_text


@pytest.mark.parametrize(
    ("raw", "plain"),
    [
        ("The **small preset** takes **0.3 seconds** per step [1].",
         "The small preset takes 0.3 seconds per step [1]."),
        ("**Done [2]**, see also [3].", "Done [2], see also [3]."),
        ("* first\n* second [1]\n+ third", "- first\n- second [1]\n- third"),
        ("* outer\n  * inner\n    * deeper", "- outer\n  - inner\n    - deeper"),
        ("- already plain\n1. numbered stays", "- already plain\n1. numbered stays"),
        ("2 * 3 * 4 = 24", "2 * 3 * 4 = 24"),
        ("a ** b stays", "a ** b stays"),
        ("Use `**kwargs` and `* not a bullet`.", "Use `**kwargs` and `* not a bullet`."),
        ("```python\n* x = **y\n```\n* real bullet", "```python\n* x = **y\n```\n- real bullet"),
        ("[docs] **Answer**: yes [1][2].", "[docs] Answer: yes [1][2]."),
        ("", ""),
    ],
)  # fmt: skip
def test_plain_text(raw, plain):
    assert plain_text(raw) == plain


def test_print_reply_shows_plain_text_with_citations(capsys):
    from jarvis.assistant import Reply
    from jarvis.cli import print_reply
    from jarvis.rag.citations import Citation
    from jarvis.router import Mode, Route

    cite = Citation(n=1, title="tinygpt (my small GPT)", url="", source="projects/tinygpt.md")
    reply = Reply(Mode.DOCS, "* The **small preset** takes **0.3 s** per step [1].",
                  Route(Mode.DOCS, "rule", "rule"), citations=[cite])  # fmt: skip
    print_reply(reply)
    out = capsys.readouterr().out
    assert out.startswith("[docs] - The small preset takes 0.3 s per step [1].")
    assert "**" not in out and "[1] tinygpt (my small GPT) (projects/tinygpt.md)" in out
    assert reply.text == "* The **small preset** takes **0.3 s** per step [1]."  # stored as-is


def test_voice_prints_and_speaks_without_asterisks():
    from jarvis.voice import speakable

    assert speakable("[docs] The **small preset** is fast [1].") == "The small preset is fast."


def test_voice_session_prints_plain_text():
    from jarvis.voice import speakable

    assert speakable("[docs] * one\n* two") == "2 items are on screen."
