"""The model client: one OpenAI-compatible Chat Completions call with retries.

The evaluator injects the model's URL and key (`OPENAI_BASE_URL`,
`OPENAI_API_KEY`, `MODEL_NAME`), so the harness contains no keys and no model
name of its own. Retries cover what the protocol documentation calls
transient (429, 5xx, timeouts, dropped connections) and never repeat a 400.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI

MAX_ATTEMPTS = 4
# 2026-12-27 P0-2: the local Ollama server returned 500 four times in a row ("gemma4 tool call
# parsing failed") because the same deterministic prompt at temperature 0 reproduced the same
# malformed tool call. A server-error retry now raises the temperature a little and, while
# tools are offered, adds one short recovery instruction instead of replaying the request.
RETRY_TEMPERATURE_STEP = 0.2
MAX_RETRY_TEMPERATURE = 0.8
SERVER_RETRY_GUIDANCE = (
    "Your previous reply could not be used (the model server returned an error while handling "
    "it). Reply again with ONE short, valid tool call. Keep commands and file writes short: "
    "split long files with write_file (append=true) and keep every exec command or heredoc short."
)
BASE_TIMEOUT_SEC = 900.0
CONNECT_TIMEOUT_SEC = 30.0
# A local open-weight model will happily write a 9,000-token monologue when asked for a
# memo, and one such call can cost a whole task's budget (measured on gemma4:26b: 856 s
# for one call, no deliverable written). Every chat call is capped, so a long answer is
# paid for in several short steps that can still end in write_file.
DEFAULT_MAX_OUTPUT_TOKENS = 1600


def _output_cap() -> int:
    try:
        return max(0, int(os.environ.get("PLE_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_OUTPUT_TOKENS


class ModelError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    assistant_message: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    def as_assistant_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": call.id, "type": "function",
                 "function": {"name": call.name, "arguments": call.arguments or "{}"}}
                for call in self.tool_calls
            ]
        return message


def model_name() -> str:
    """The model id the evaluator injected, falling back to submission.yaml's id."""
    name = os.environ.get("MODEL_NAME")
    if name:
        return name
    api = os.environ.get("MODEL_API") or ""
    return api.rsplit("/", 1)[-1] if api else "gemma-4-26b"


def retry_temperature(temperature: float, attempt: int) -> float:
    """The temperature for a server-error retry: attempt 1 keeps the caller's value unchanged."""
    if attempt <= 1:
        return temperature
    base = max(0.0, float(temperature or 0.0))
    return round(min(MAX_RETRY_TEMPERATURE, base + RETRY_TEMPERATURE_STEP * (attempt - 1)), 2)


class ModelClient:
    def __init__(self, session: Any = None):
        self.session = session
        self.model = model_name()
        self._client = AsyncOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY") or "not-provided",
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=0,
            timeout=httpx.Timeout(BASE_TIMEOUT_SEC, connect=CONNECT_TIMEOUT_SEC),
        )

    def _timeout_for_call(self) -> float:
        if self.session is None:
            return BASE_TIMEOUT_SEC
        left = self.session.time_left()
        if left is None:
            return BASE_TIMEOUT_SEC
        return max(30.0, min(BASE_TIMEOUT_SEC, left - 45.0))

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                   temperature: float = 0.0, max_output_tokens: int | None = None) -> Reply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        limit = max_output_tokens if max_output_tokens is not None else _output_cap()
        if limit:
            kwargs["max_tokens"] = int(limit)

        last_error: ModelError | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self.session is not None:
                left = self.session.time_left()
                if left is not None and left < 60:
                    raise ModelError("no task time left for another model call", retryable=False)
            call_kwargs = kwargs
            if attempt > 1 and last_error is not None and (last_error.status or 0) >= 500:
                call_kwargs = dict(kwargs)
                call_kwargs["temperature"] = retry_temperature(temperature, attempt)
                if tools:
                    # A copy: the loop's own message list must not keep the retry hint.
                    call_kwargs["messages"] = list(messages) + [
                        {"role": "user", "content": SERVER_RETRY_GUIDANCE}
                    ]
            try:
                response = await asyncio.wait_for(
                    self._client.chat.completions.create(**call_kwargs), timeout=self._timeout_for_call()
                )
            except asyncio.TimeoutError:
                last_error = ModelError("model call timed out", retryable=True)
            except httpx.TimeoutException:
                last_error = ModelError("model connection timed out", retryable=True)
            except Exception as exc:  # openai raises several unrelated types
                last_error = _classify(exc)
            else:
                return _to_reply(response, attempt)

            if not last_error.retryable or attempt == MAX_ATTEMPTS:
                raise last_error
            delay = min(30.0, (2 ** attempt) + random.random())
            if self.session is not None:
                left = self.session.time_left()
                if left is not None:
                    delay = min(delay, max(1.0, left - 90.0))
            await asyncio.sleep(delay)
        raise last_error or ModelError("model call failed")


def _classify(exc: Exception) -> ModelError:
    status = getattr(exc, "status_code", None)
    if status is not None:
        if status == 429:
            return ModelError("model rate limited (429)", status=status, retryable=True)
        if status >= 500:
            return ModelError(f"model server error ({status})", status=status, retryable=True)
        return ModelError(f"model request refused ({status}): {_short(exc)}", status=status, retryable=False)
    name = type(exc).__name__
    if name in {"APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError"}:
        return ModelError(f"{name}: {_short(exc)}", retryable=True)
    return ModelError(f"{name}: {_short(exc)}", retryable=False)


def _short(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    return text[:400]


def _to_reply(response: Any, attempt: int) -> Reply:
    try:
        choice = response.choices[0]
    except (AttributeError, IndexError):
        raise ModelError("model returned no choices", retryable=False) from None
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    tool_calls: list[ToolCall] = []
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        tool_calls.append(ToolCall(
            id=str(getattr(call, "id", "") or f"call_{len(tool_calls)}"),
            name=str(getattr(function, "name", "") or ""),
            arguments=str(getattr(function, "arguments", "") or "{}"),
        ))
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    finish_reason = str(getattr(choice, "finish_reason", "") or "")
    # 2026-12-27: a thinking model can spend the whole output cap on hidden reasoning; some
    # gateways still report finish_reason "stop" with empty content and no tool call (run 6:
    # 18 of 37 calls ended `finish=stop tools=none text_chars=0 out=1600`). Treat that reply
    # as capped ("length") so the loop's stop-writing guidance fires instead of an empty loop.
    cap = _output_cap()
    if finish_reason == "stop" and not content.strip() and not tool_calls and cap and output_tokens >= cap:
        finish_reason = "length"
    return Reply(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        output_tokens=output_tokens,
        cache_read_tokens=int(getattr(details, "cached_tokens", 0) or 0) if details else 0,
        assistant_message={},
        attempts=attempt,
    )


def dump_tool_arguments(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Parses a tool call's arguments, returning (arguments, error)."""
    if raw is None or not str(raw).strip():
        return {}, ""
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return None, f"tool arguments are not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "tool arguments must be a JSON object"
    return parsed, ""
