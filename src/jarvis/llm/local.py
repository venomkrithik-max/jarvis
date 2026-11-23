"""Local open model through llama.cpp's server (`llama-server`), OpenAI-compatible API.

- POST {JARVIS_LOCAL_URL}/chat/completions (default http://127.0.0.1:8080/v1), model name from
  JARVIS_LOCAL_MODEL (llama-server serves whatever it loaded; the name is informational).
- **This machine only.** The URL must be localhost, 127.0.0.1 or ::1, and proxy environment
  variables are ignored, so a local-model answer never leaves the Mac.
- **API key:** `jarvis local start` runs llama-server with a random key kept in the macOS
  Keychain (JARVIS_LOCAL_API_KEY), so other programs and web pages can't use the server.
  The key is sent as a Bearer header and never shown in reprs or errors.
- **Text only for now.** Small models are unreliable at tool calling, so passing tools (or tool
  messages) is a clear error: keep Gemini for docs mode and use the local model for general
  answers (JARVIS_GENERAL_PROVIDER=local).
- **The CPU or GPU is chosen by the server, not by Jarvis.** llama-server uses the Metal GPU by
  default on Apple silicon; add `-ngl 0` to keep it on the CPU.
- **Thinking models** (Qwen3.5 and similar): thinking is switched off in the request
  (`chat_template_kwargs`), and any `<think>...</think>` text that still comes back is removed,
  so only the answer is shown. A separate `reasoning_content` field is never read.
- Errors: one retry on 5xx and network errors, otherwise a ProviderError with a plain message.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from jarvis.llm.base import LLMResponse, Message, ProviderError, ToolSpec

DEFAULT_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "local"
KEY_NAME = "JARVIS_LOCAL_API_KEY"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_TAIL = re.compile(r"^.*?</think>", re.IGNORECASE | re.DOTALL)  # template opened <think>
_THINK_OPEN = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)  # never closed (cut off)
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
        api_key: str | None = None,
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
        self.api_key = api_key
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # trust_env=False: never route through an HTTP(S)_PROXY from the environment.
        self._client = httpx.Client(timeout=timeout, transport=transport, trust_env=False,
                                    headers=headers)  # fmt: skip

    @classmethod
    def from_env(cls) -> LocalProvider:
        from jarvis.keychain import resolve_secret

        key, _ = resolve_secret(KEY_NAME)
        return cls(
            url=os.environ.get("JARVIS_LOCAL_URL", "").strip() or DEFAULT_URL,
            model=os.environ.get("JARVIS_LOCAL_MODEL", "").strip() or DEFAULT_MODEL,
            api_key=key,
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
                "max_tokens": self.max_tokens, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip

    def chat(self, system: str, messages: list[Message],
             tools: list[ToolSpec] | None = None) -> LLMResponse:  # fmt: skip
        if tools:
            raise ProviderError(TEXT_ONLY)
        return LLMResponse(text=self._complete(self._payload(system, messages)))

    def _complete(self, payload: dict[str, Any]) -> str:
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
                    "machine with `jarvis local start` (llama-server; add --cpu for CPU only)."
                ) from None
            if resp.status_code >= 500 and attempt < self.max_retries:
                self._sleep(1.0)
                continue
            break
        if resp.status_code == 401:
            raise ProviderError(
                "The local model server rejected Jarvis's API key. Restart it with "
                "`jarvis local stop` and `jarvis local start`, which use the key saved in the "
                "Keychain."
            )
        if resp.status_code >= 400:
            raise ProviderError(f"The local model server returned {resp.status_code}: "
                                f"{_error_text(resp)}")  # fmt: skip
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            content = None
        if not content or not str(content).strip():
            raise ProviderError("The local model returned no answer.")
        answer = strip_thinking(str(content))
        if not answer:
            raise ProviderError("The local model returned only its reasoning and no answer. "
                                "Try again, or raise max_tokens.")  # fmt: skip
        return answer

    # ---- images (screen explain) ----------------------------------------------------------------

    def sees_images(self) -> bool:
        """True if the loaded model can take images (llama-server started with --mmproj).
        Asks the server's /props; any failure means no."""
        base = self.url[:-3] if self.url.endswith("/v1") else self.url
        try:
            resp = self._client.get(f"{base}/props", timeout=5.0)
            mods = resp.json().get("modalities") or {} if resp.status_code == 200 else {}
        except (httpx.HTTPError, ValueError, AttributeError):
            return False
        return bool(mods.get("vision"))

    def chat_image(self, system: str, text: str, png: bytes) -> LLMResponse:
        """One question about one image, to this machine's server only (the URL is loopback)."""
        import base64

        data = base64.b64encode(png).decode("ascii")
        payload = self._payload(system, [])
        payload["messages"].append({"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
        ]})  # fmt: skip
        return LLMResponse(text=self._complete(payload))


def strip_thinking(text: str) -> str:
    """Remove a thinking model's reasoning, keeping only the answer."""
    text = _THINK_BLOCK.sub("", text)
    if re.search(r"</think>", text, re.IGNORECASE):
        text = _THINK_TAIL.sub("", text, count=1)
    return _THINK_OPEN.sub("", text).strip()


def _error_text(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error")
    except ValueError:
        return resp.text[:200]
    if isinstance(err, dict):
        return str(err.get("message", err))[:200]
    return str(err)[:200]
