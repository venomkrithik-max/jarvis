# Reminders that go off

- `jarvis watch` runs in a terminal tab. It sleeps until the next reminder is due, but never
  longer than 60 seconds at a time, then shows a macOS notification.
- A lock file stops a second watcher from running at the same time.
- The first `jarvis chat` or `jarvis voice` of the day prints a morning summary. For this
  purpose the day starts at 4 am, so a late night still counts as the previous day.
  Set `JARVIS_MORNING_SUMMARY=0` to turn it off.

## Repeating reminders and snooze

- Repeats can be daily, every N days, weekdays, weekends, weekly, monthly or every N minutes.
  Repeats less than 5 minutes apart are refused.
- "Snooze 10 minutes" without a reminder id targets the reminder that last went off within
  the past 2 hours. A reminder that hasn't gone off yet is never moved earlier.
