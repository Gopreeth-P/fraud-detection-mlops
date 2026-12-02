"""Provider-neutral chat interface plus a Gemini implementation.

Neutral message format (list of dicts):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str | None, "tool_calls": [{"id", "name", "args"}], "_raw": any}
  {"role": "tool", "tool_call_id": str, "name": str, "content": <json-serialisable>}
"""
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.agent.schema import Answer

# NOTE: model names change often; override with the GEMINI_MODEL env var (or check the Gemini docs).
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"  # the model the eval was run with


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class LLMResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider-specific payload to replay in the history (e.g. thought signatures)


class LLM(Protocol):
    model: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
             system: str | None = None) -> LLMResponse:
        """If `tools` is empty the model must answer with final JSON matching Answer."""
        ...


HTTP_TIMEOUT_MS = 30_000
RETRY_CODES = (429, 500, 503)
MAX_TRIES = 5
MAX_RETRY_WAIT_S = 65.0
# Client-side pacing: max LLM requests per minute (0 = unlimited). The Gemini free tier allows 5 RPM.
GEMINI_RPM = float(os.environ.get("GEMINI_RPM") or 0)


def retry_delay(error: Exception, attempt: int) -> float:
    """Seconds to wait before retrying: honour Gemini's 'retry in Xs' hint on 429, else back off."""
    match = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, MAX_RETRY_WAIT_S)
    return min(2.0 ** (attempt + 1), MAX_RETRY_WAIT_S)  # 2, 4, 8, 16 s


def strip_fences(text: str) -> str:
    m = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", text, re.S)
    return m.group(1) if m else text


class GeminiLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        from google.genai import types

        self._client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=HTTP_TIMEOUT_MS))
        self._last_call = 0.0

    def _pace(self) -> None:
        """Space requests out to stay under GEMINI_RPM (helps on the free tier)."""
        if GEMINI_RPM > 0:
            wait = self._last_call + 60.0 / GEMINI_RPM - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.monotonic()

    def _contents(self, messages):
        from google.genai import types

        contents = []
        pending_fn = None
        for m in messages:
            if m["role"] != "tool":
                pending_fn = None
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                if m.get("_raw") is not None:
                    contents.append(m["_raw"])
                else:
                    parts = [types.Part(text=m["content"])] if m.get("content") else []
                    parts += [types.Part(function_call=types.FunctionCall(name=c["name"], args=c["args"]))
                              for c in m.get("tool_calls", [])]
                    contents.append(types.Content(role="model", parts=parts))
            else:  # tool result
                resp = m["content"]
                if not isinstance(resp, dict):
                    resp = {"result": resp}
                part = types.Part(function_response=types.FunctionResponse(name=m["name"], response=resp))
                # Gemini needs ALL function responses for one model turn in ONE Content
                # (role "user", one part per call), so consecutive tool messages are merged.
                if pending_fn is None:
                    pending_fn = types.Content(role="user", parts=[])
                    contents.append(pending_fn)
                pending_fn.parts.append(part)
        return contents

    def chat(self, messages, tools, system=None) -> LLMResponse:
        from google.genai import types

        cfg: dict[str, Any] = {"system_instruction": system, "temperature": 0.0}
        if tools:
            cfg["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in tools])]
            cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        else:
            # JSON mode cannot be combined with function calling, so it is used for the final turn only.
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = Answer.model_json_schema()
        contents = self._contents(messages)
        config = types.GenerateContentConfig(**cfg)
        for attempt in range(MAX_TRIES):
            self._pace()
            try:
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
                break
            except Exception as e:
                code = getattr(e, "code", None)
                if code not in RETRY_CODES or attempt == MAX_TRIES - 1:
                    raise
                time.sleep(retry_delay(e, attempt))
        content = resp.candidates[0].content if resp.candidates else None
        parts = (content.parts or []) if content else []
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {}))
                 for p in parts if p.function_call]
        text = "".join(p.text for p in parts if p.text and not p.thought) or None
        return LLMResponse(text=strip_fences(text) if text else None, tool_calls=calls, raw=content)


def list_model_names(client) -> list[str]:
    """Names (without the 'models/' prefix) of models the API key can see."""
    return [m.name.removeprefix("models/") for m in client.models.list()]
