"""Google Gemini provider (REST `generateContent` over httpx; no SDK).

- Key: GEMINI_API_KEY from the macOS Keychain (`jarvis key set`), or exported in the shell;
  never from .env. It is sent in the `x-goog-api-key` header (never the URL) and never logged,
  repr'd or put into prompts or error messages.
- Model: JARVIS_GEMINI_MODEL (default below). Model names change often; override freely.
- Tool calling: ToolSpec -> functionDeclarations (schema trimmed to what Gemini accepts; our own
  validate_args still enforces the full schema). The model's reply parts are returned as
  LLMResponse.raw and replayed verbatim on the next call, which keeps thought signatures intact
  (Gemini 3+ rejects function-calling turns whose signatures are missing).
- Errors: one retry on 429/5xx/network errors, then a ProviderError with a plain message.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.llm.base import LLMResponse, Message, ProviderError, ToolCall, ToolSpec

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUS = {429, 500, 502, 503, 504}

# The subset of OpenAPI schema keys Gemini's function declarations accept.
_SCHEMA_KEYS = {
    "type", "format", "title", "description", "nullable", "enum", "items", "minItems",
    "maxItems", "properties", "required", "minProperties", "maxProperties", "minLength",
    "maxLength", "pattern", "minimum", "maximum", "default", "anyOf", "propertyOrdering",
}  # fmt: skip


def sanitize_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "properties":
            out[key] = {name: sanitize_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = sanitize_schema(value)
        elif key == "anyOf":
            out[key] = [sanitize_schema(v) for v in value]
        else:
            out[key] = value
    return out


def _tool_payload(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {"result": content}
    return data if isinstance(data, dict) else {"result": data}


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        *,
        timeout: float = 60.0,
        max_retries: int = 1,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        base_url: str = BASE_URL,
        key_source: str = "argument",
    ) -> None:
        if not api_key:
            raise ProviderError(
                "GEMINI_API_KEY is not set. Run `jarvis key set` to save it in the macOS Keychain."
            )
        self.model = model
        self.key_source = key_source
        self.max_retries = max_retries
        self._sleep = sleep
        self._url = f"{base_url}/models/{model}:generateContent"
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            headers={"x-goog-api-key": api_key, "content-type": "application/json"},
        )

    @classmethod
    def from_env(cls) -> GeminiProvider:
        from jarvis.config import load_env_file
        from jarvis.keychain import resolve_secret

        load_env_file()  # settings only; a key in .env is ignored
        key, source = resolve_secret("GEMINI_API_KEY")
        return cls(
            api_key=key or "",
            model=os.environ.get("JARVIS_GEMINI_MODEL", "").strip() or DEFAULT_MODEL,
            key_source=source or "none",
        )

    def __repr__(self) -> str:  # never show the key
        return f"GeminiProvider(model={self.model!r}, key_source={self.key_source!r})"

    # ---- request building -------------------------------------------------------------------

    def _contents(self, messages: list[Message]) -> list[dict[str, Any]]:
        native_ids: set[str] = set()  # function-call ids that Gemini itself issued
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content}]})
            elif m.role == "assistant":
                if isinstance(m.raw, list) and m.raw:
                    parts = m.raw  # verbatim: keeps thought signatures
                    native_ids |= {
                        p["functionCall"]["id"] for p in parts
                        if isinstance(p, dict) and p.get("functionCall", {}).get("id")
                    }  # fmt: skip
                else:
                    parts = ([{"text": m.content}] if m.content else []) + [
                        {"functionCall": {"name": c.name, "args": c.arguments}}
                        for c in m.tool_calls
                    ]
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif m.role == "tool":
                response: dict[str, Any] = {"name": m.name or "", "response": {}}
                if m.tool_call_id in native_ids:
                    response = {"id": m.tool_call_id, **response}
                response["response"] = _tool_payload(m.content)
                part = {"functionResponse": response}
                prev = contents[-1] if contents else None
                if prev and prev["role"] == "user" and "functionResponse" in prev["parts"][0]:
                    prev["parts"].append(part)  # parallel calls answer in one turn
                else:
                    contents.append({"role": "user", "parts": [part]})
        return contents

    def _body(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict:
        body: dict[str, Any] = {"contents": self._contents(messages)}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description,
                 "parameters": sanitize_schema(t.parameters)}
                for t in tools
            ]}]  # fmt: skip
        return body

    # ---- HTTP ---------------------------------------------------------------------------------

    @staticmethod
    def _api_message(resp: httpx.Response) -> str:
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            msg = ""
        return (msg or resp.text or resp.reason_phrase)[:300]

    def _post(self, body: dict) -> dict:
        attempt = 0
        while True:
            try:
                resp = self._client.post(self._url, json=body)
            except httpx.TransportError as exc:
                if attempt < self.max_retries:
                    attempt += 1
                    self._sleep(1.0)
                    continue
                raise ProviderError(f"Couldn't reach Gemini ({type(exc).__name__}).") from None
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                attempt += 1
                retry_after = resp.headers.get("retry-after", "")
                self._sleep(min(float(retry_after), 10.0) if retry_after.isdigit() else 2.0)
                continue
            if resp.status_code >= 400:
                kind = ""
                if resp.status_code == 429:
                    from jarvis.errors import classify_gemini_429

                    kind = classify_gemini_429(resp.text)[0]
                raise ProviderError(
                    self._explain(resp),
                    kind=kind or f"http_{resp.status_code}",
                    detail=f"HTTP {resp.status_code}: {resp.text[:4000]}",
                )
            try:
                return resp.json()
            except ValueError:
                raise ProviderError("Gemini sent a response that isn't valid JSON.") from None

    def _explain(self, resp: httpx.Response) -> str:
        code, msg = resp.status_code, self._api_message(resp)
        if code == 429:
            from jarvis.errors import classify_gemini_429

            return classify_gemini_429(resp.text)[1]
        if code in (401, 403):
            return f"Gemini rejected the request ({code}): check the key (`jarvis key set`). {msg}"
        if code == 404:
            return (f"Gemini model {self.model!r} not found ({code}): set JARVIS_GEMINI_MODEL to a "
                    f"current model name. {msg}")  # fmt: skip
        return f"Gemini error {code}: {msg}"

    # ---- public -------------------------------------------------------------------------------

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LLMResponse:
        data = self._post(self._body(system, messages, list(tools or [])))
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(f"Gemini returned no answer ({reason}).")
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        if not parts:
            raise ProviderError(f"Gemini returned an empty answer ({cand.get('finishReason')}).")
        texts, calls = [], []
        for p in parts:
            if "functionCall" in p:
                fc = p["functionCall"]
                call_id = fc.get("id") or f"gem_{uuid.uuid4().hex[:12]}"
                calls.append(ToolCall(call_id, fc.get("name", ""), dict(fc.get("args") or {})))
            elif "text" in p and not p.get("thought"):
                texts.append(p["text"])
        return LLMResponse(text="".join(texts), tool_calls=calls, raw=parts)
