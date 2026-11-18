"""Local open model through llama.cpp's server (`llama-server`), OpenAI-compatible API.

- POST {JARVIS_LOCAL_URL}/chat/completions (default http://127.0.0.1:8080/v1), model name from
  JARVIS_LOCAL_MODEL (llama-server serves whatever it loaded; the name is informational).
- **This machine only.** The URL must be localhost, 127.0.0.1 or ::1, and proxy environment
  variables are ignored, so a local-model answer never leaves the Mac.
- **Text only for now.** Small models are unreliable at tool calling, so passing tools (or tool
  messages) is a clear error: keep Gemini for docs mode and use the local model for general
  answers (JARVIS_GENERAL_PROVIDER=local).
- **The CPU or GPU is chosen by the server, not by Jarvis.** Start it CPU-only with `-ngl 0`.
  Errors: one retry on 5xx and network errors, otherwise a ProviderError with a plain message.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from jarvis.llm.base import LLMResponse, Message, ProviderError, ToolSpec

DEFAULT_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "local"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
TEXT_ONLY = (
    "The local model is text-only in Jarvis for now: it can't use tools. Keep "
    "JARVIS_LLM_PROVIDER=gemini for docs mode and set JARVIS_GENERAL_PROVIDER=local for general "
    "answers."
)


class LocalProvider:
    name = "local"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        *,
        timeout: float = 180.0,
        max_retries: int = 1,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https") or parsed.hostname not in _LOOPBACK:
            raise ProviderError(
                f"JARVIS_LOCAL_URL must point to a server on this machine (localhost, 127.0.0.1 "
                f"or ::1), got {url!r}. A local model must not send anything off this computer."
            )
        self.url = url.strip().rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._sleep = sleep
        # trust_env=False: never route through an HTTP(S)_PROXY from the environment.
        self._client = httpx.Client(timeout=timeout, transport=transport, trust_env=False)

    @classmethod
    def from_env(cls) -> LocalProvider:
        return cls(
            url=os.environ.get("JARVIS_LOCAL_URL", "").strip() or DEFAULT_URL,
            model=os.environ.get("JARVIS_LOCAL_MODEL", "").strip() or DEFAULT_MODEL,
        )

    def __repr__(self) -> str:
        return f"LocalProvider(model={self.model!r}, url={self.url!r})"

    def _payload(self, system: str, messages: list[Message]) -> dict[str, Any]:
        msgs = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m.role not in ("user", "assistant") or m.tool_calls:
                raise ProviderError(TEXT_ONLY)
            msgs.append({"role": m.role, "content": m.content})
        return {"model": self.model, "messages": msgs, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "stream": False}  # fmt: skip

    def chat(self, system: str, messages: list[Message],
             tools: list[ToolSpec] | None = None) -> LLMResponse:  # fmt: skip
        if tools:
            raise ProviderError(TEXT_ONLY)
        payload = self._payload(system, messages)
        endpoint = f"{self.url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(endpoint, json=payload)
            except httpx.TransportError:
                if attempt < self.max_retries:
                    self._sleep(1.0)
                    continue
                raise ProviderError(
                    f"Can't reach the local model at {self.url}. Start llama.cpp's server on this "
                    "machine, CPU only: `llama-server -m MODEL.gguf -ngl 0 --port 8080`."
                ) from None
            if resp.status_code >= 500 and attempt < self.max_retries:
                self._sleep(1.0)
                continue
            break
        if resp.status_code >= 400:
            raise ProviderError(f"The local model server returned {resp.status_code}: "
                                f"{_error_text(resp)}")  # fmt: skip
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            content = None
        if not content or not str(content).strip():
            raise ProviderError("The local model returned no answer.")
        return LLMResponse(text=str(content).strip())


def _error_text(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error")
    except ValueError:
        return resp.text[:200]
    if isinstance(err, dict):
        return str(err.get("message", err))[:200]
    return str(err)[:200]
