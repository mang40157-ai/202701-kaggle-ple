"""The model client: one OpenAI-compatible Chat Completions call with retries.

The evaluator injects the model's URL and key (`OPENAI_BASE_URL`,
`OPENAI_API_KEY`, `MODEL_NAME`), so the harness contains no keys and no model
name of its own. Retries cover what the protocol documentation calls
transient (429, 5xx, timeouts, dropped connections) and never repeat a 400.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import random
import re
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

# 2026-12-28 P0-5b: context remaining guard. The local proxy serves the model with a 32,768-token
# window (NUM_CTX). In the P0-4 smoke run calls 18-20 were cut mid tool call (finish=length)
# because the tokens left in the window (2,825 → 2,591) were smaller than the 2,800-token output
# cap. From 28,000 input tokens on, the output cap shrinks to what still fits in the window:
# min(base cap, window - in - 800), never below 512 (a zero or negative limit must not be sent).
CONTEXT_WINDOW_DEFAULT = 32768
CONTEXT_GUARD_START_DEFAULT = 28000
CONTEXT_GUARD_RESERVE = 800
CONTEXT_MIN_OUTPUT_TOKENS = 512
# P0-6 (3석 R1 수렴): a blocked tool call is NOT appended to the conversation (only a short
# "(tool call cut off)" note is), so its output must not be counted in the next input estimate.
# Real growth after a truncated reply was +113~+557 tokens (call 17→18, ensure 2→3); after a
# normal tool call +2,723 (call 16→17 = output 2,156 + 567).
CONTEXT_GROWTH_ALLOWANCE = 600


def _output_cap() -> int:
    try:
        return max(0, int(os.environ.get("PLE_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_OUTPUT_TOKENS


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def context_window() -> int:
    """The model's context window in tokens (the proxy's NUM_CTX)."""
    return max(1024, _env_int("PLE_CONTEXT_WINDOW", CONTEXT_WINDOW_DEFAULT))


def context_guard_start() -> int:
    """Input-token count from which the output cap is shrunk to the remaining window."""
    window = context_window()
    default = CONTEXT_GUARD_START_DEFAULT
    if window != CONTEXT_WINDOW_DEFAULT:
        default = max(0, window - _output_cap() - 2 * CONTEXT_GUARD_RESERVE)
    return max(0, _env_int("PLE_CONTEXT_GUARD_START", default))


def next_input_estimate(input_tokens: int, output_tokens: int, output_appended: bool = True) -> int:
    """Input tokens the next call is expected to carry: observed input + appended output + allowance."""
    base = max(0, int(input_tokens or 0))
    if base == 0:
        return 0
    extra = max(0, int(output_tokens or 0)) if output_appended else 0
    return base + extra + CONTEXT_GROWTH_ALLOWANCE


def model_attempts() -> int:
    return max(1, _env_int("PLE_MODEL_ATTEMPTS", MAX_ATTEMPTS))


def model_timeout() -> float:
    return float(max(60, _env_int("PLE_MODEL_TIMEOUT_SEC", int(BASE_TIMEOUT_SEC))))


def _flag(name: str, default: bool) -> bool:
    return _env_int(name, int(default)) > 0


def guarded_output_cap(predicted_input_tokens: int, base_cap: int | None = None) -> int:
    """Output cap for the next call given the input tokens it is expected to carry.

    Below the guard start the configured cap is returned unchanged. From there on the cap is
    min(cap, window - predicted - reserve) with a 512-token floor so the request never carries
    a zero or negative limit (a zero limit disables the cap in model.py's caller).
    """
    cap = _output_cap() if base_cap is None else max(0, int(base_cap))
    try:
        predicted = max(0, int(predicted_input_tokens or 0))
    except (TypeError, ValueError):
        predicted = 0
    if predicted < context_guard_start():
        return cap
    room = context_window() - predicted - CONTEXT_GUARD_RESERVE
    guarded = max(CONTEXT_MIN_OUTPUT_TOKENS, room)
    return min(cap, guarded) if cap > 0 else guarded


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
    # The message as the endpoint returned it, when the model needs its own fields back.
    assistant_message: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    def as_assistant_message(self) -> dict[str, Any]:
        """The turn to append to the history.

        Gemini refuses (400) a tool call that comes back without its thought signature, which
        is one of the endpoint's own fields, so a provider message is returned as it came. Only
        arguments that are not a JSON object are replaced: a strict endpoint refuses those too,
        and the model already gets the parse error as that call's result.
        """
        if self.assistant_message:
            message = copy.deepcopy(self.assistant_message)
            message["role"] = "assistant"
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if dump_tool_arguments(function.get("arguments"))[1] or not function.get("arguments"):
                    function["arguments"] = "{}"
            return message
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
        # P0-5b: tokens reported by the last reply, so a caller that passes no explicit limit
        # (summary / ensure rounds) still gets the context-remaining cap.
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.last_output_appended = True
        self.effort = os.environ.get("PLE_REASONING_EFFORT") or ""
        self._client = AsyncOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY") or "not-provided",
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
            max_retries=0,
            timeout=httpx.Timeout(model_timeout(), connect=CONNECT_TIMEOUT_SEC),
        )

    def _timeout_for_call(self) -> float:
        base = model_timeout()
        if self.session is None:
            return base
        left = self.session.time_left()
        if left is None:
            return base
        return max(30.0, min(base, left - 45.0))

    def next_output_cap(self) -> int:
        """Cap for the next call when the caller does not pass one: shrink it near the window end."""
        if not self.last_input_tokens:
            return _output_cap()
        predicted = next_input_estimate(self.last_input_tokens, self.last_output_tokens,
                                        self.last_output_appended)
        return guarded_output_cap(predicted)

    def _lower_effort(self, kwargs: dict[str, Any]) -> bool:
        """An endpoint that refuses a reasoning level gets "high", then none; kept for later calls."""
        if not self.effort:
            return False
        self.effort = "" if self.effort == "high" else "high"
        if self.effort:
            kwargs["reasoning_effort"] = self.effort
        else:
            kwargs.pop("reasoning_effort", None)
        return True

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                   temperature: float = 0.0, max_output_tokens: int | None = None) -> Reply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        send_temperature = _flag("PLE_SEND_TEMPERATURE", True)
        if send_temperature:
            kwargs["temperature"] = temperature
        effort = self.effort
        if effort:
            kwargs["reasoning_effort"] = effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        limit = max_output_tokens if max_output_tokens is not None else self.next_output_cap()
        if limit:
            # reasoning models take the newer name, which covers hidden reasoning as well
            kwargs["max_completion_tokens" if effort else "max_tokens"] = int(limit)

        attempts = model_attempts()
        last_error: ModelError | None = None
        for attempt in range(1, attempts + 1):
            if self.session is not None:
                left = self.session.time_left()
                if left is not None and left < 60:
                    raise ModelError("no task time left for another model call", retryable=False)
            call_kwargs = kwargs
            if attempt > 1 and last_error is not None and (last_error.status or 0) >= 500:
                call_kwargs = dict(kwargs)
                if send_temperature:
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
                reply = _to_reply(response, attempt, limit)
                self.last_input_tokens = int(reply.input_tokens or 0)
                self.last_output_tokens = int(reply.output_tokens or 0)
                truncated_call = bool(reply.tool_calls) and reply.finish_reason == "length"
                self.last_output_appended = (bool(reply.tool_calls) and not truncated_call) or bool(
                    (reply.content or "").strip())
                return reply

            if last_error.status == 400 and _EFFORT_RE.search(str(last_error)) and self._lower_effort(kwargs):
                continue
            if not last_error.retryable or attempt == attempts:
                raise last_error
            # shared capacity (429) needs minutes, not seconds: with 8 attempts this waits ~6 min
            ceiling = 30.0 if attempts <= MAX_ATTEMPTS else 120.0
            delay = min(ceiling, (2 ** attempt) + random.random())
            if self.session is not None:
                left = self.session.time_left()
                if left is not None:
                    delay = min(delay, max(1.0, left - 90.0))
            await asyncio.sleep(delay)
        raise last_error or ModelError("model call failed")


_EFFORT_RE = re.compile(r"reasoning|effort|thinking.?level", re.I)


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


def _to_reply(response: Any, attempt: int, output_cap: int | None = None) -> Reply:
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
    cap = _output_cap() if output_cap is None else output_cap
    if finish_reason == "stop" and not content.strip() and not tool_calls and cap and output_tokens >= cap:
        finish_reason = "length"
    return Reply(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        output_tokens=output_tokens,
        cache_read_tokens=int(getattr(details, "cached_tokens", 0) or 0) if details else 0,
        assistant_message=_provider_message(message) if _flag("PLE_KEEP_PROVIDER_FIELDS", False) else {},
        attempts=attempt,
    )


def _provider_message(message: Any) -> dict[str, Any]:
    try:
        return message.model_dump(exclude_none=True)
    except AttributeError:
        return {}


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
