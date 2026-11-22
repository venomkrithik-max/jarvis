# Jarvis chat and modes

Jarvis answers in one of three modes: docs, general and personal.

- **Docs mode** answers questions about the notes folder. Every factual claim cites a numbered
  source. Passages count as relevant when their cosine distance is at most 0.8 (the
  `JARVIS_MAX_DISTANCE` default). The agent loop is capped at 8 model calls per question.
- **General mode** makes one model call with no tools and no personal data. Its answers are
  always labelled as not coming from your documents.
- **Personal mode** handles reminders, saved notes and tasks. It never calls a language model;
  everything is read and written locally.

## Session history

In `jarvis chat` and `jarvis voice`, Jarvis keeps the last 6 docs and general exchanges in
memory for follow-up questions, up to 6,000 characters in total. Nothing is written to disk.
Typing `/new` clears the history, and personal-mode turns are never kept.
