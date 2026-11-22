# Jarvis privacy design

- The Gemini API key is stored in the macOS Keychain under the service name `jarvis`. It is
  saved through `/usr/bin/security` with the key passed on stdin, so it never appears in a
  process list. A key placed in `.env` is ignored with a warning.
- The local model provider only accepts a llama.cpp server on this computer: localhost,
  127.0.0.1 or ::1. It ignores proxy settings, so local answers never leave the Mac.
- Personal tools (memory, tasks, notes) are never exposed over MCP. The MCP server offers
  `search_docs` and `set_reminder` only.
