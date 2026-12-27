"""Model client tests: the output cap, and what a reply is turned into."""

from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ple_agent.model as model_module
from ple_agent.model import ModelClient, Reply, dump_tool_arguments


class FakeCompletions:
    def __init__(self):
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="done", tool_calls=None),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2,
                                  prompt_tokens_details=None),
        )


def client_with_fake() -> tuple[ModelClient, FakeCompletions]:
    client = ModelClient()
    fake = FakeCompletions()
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return client, fake


class OutputCapTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.saved = os.environ.get("PLE_MAX_OUTPUT_TOKENS")

    async def asyncTearDown(self):
        if self.saved is None:
            os.environ.pop("PLE_MAX_OUTPUT_TOKENS", None)
        else:
            os.environ["PLE_MAX_OUTPUT_TOKENS"] = self.saved

    async def test_every_call_carries_the_cap(self):
        """One 9,000-token monologue cost a whole task on the local model (pilot 1)."""
        os.environ.pop("PLE_MAX_OUTPUT_TOKENS", None)
        client, fake = client_with_fake()
        await client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(fake.calls[0]["max_tokens"], model_module.DEFAULT_MAX_OUTPUT_TOKENS)

    async def test_the_cap_is_configurable_and_can_be_off(self):
        os.environ["PLE_MAX_OUTPUT_TOKENS"] = "900"
        client, fake = client_with_fake()
        await client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(fake.calls[0]["max_tokens"], 900)

        os.environ["PLE_MAX_OUTPUT_TOKENS"] = "0"
        client, fake = client_with_fake()
        await client.chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("max_tokens", fake.calls[0])

    async def test_an_explicit_limit_wins(self):
        os.environ["PLE_MAX_OUTPUT_TOKENS"] = "1600"
        client, fake = client_with_fake()
        await client.chat([{"role": "user", "content": "hi"}], max_output_tokens=250)
        self.assertEqual(fake.calls[0]["max_tokens"], 250)

    async def test_tools_are_offered_with_auto_choice(self):
        client, fake = client_with_fake()
        await client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
        self.assertEqual(fake.calls[0]["tool_choice"], "auto")


class EmptyCappedReplyTest(unittest.IsolatedAsyncioTestCase):
    """Run 6 (cooling-water-flush-plan): 18 of 37 replies came back finish=stop, no content,
    no tool call, out=1600 — thinking ate the cap and the gateway said "stop"."""

    async def asyncSetUp(self):
        self.saved = os.environ.get("PLE_MAX_OUTPUT_TOKENS")
        os.environ["PLE_MAX_OUTPUT_TOKENS"] = "1600"

    async def asyncTearDown(self):
        if self.saved is None:
            os.environ.pop("PLE_MAX_OUTPUT_TOKENS", None)
        else:
            os.environ["PLE_MAX_OUTPUT_TOKENS"] = self.saved

    async def _reply(self, content: str, completion: int, finish: str):
        class FakeCompletions:
            async def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=content, tool_calls=None),
                        finish_reason=finish,
                    )],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=completion,
                                          prompt_tokens_details=None),
                )
        client = ModelClient()
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        return await client.chat([{"role": "user", "content": "hi"}])

    async def test_empty_stop_at_the_cap_becomes_length(self):
        reply = await self._reply("", 1600, "stop")
        self.assertEqual(reply.finish_reason, "length")

    async def test_empty_stop_below_the_cap_stays_stop(self):
        reply = await self._reply("", 12, "stop")
        self.assertEqual(reply.finish_reason, "stop")

    async def test_non_empty_stop_at_the_cap_stays_stop(self):
        reply = await self._reply("answer", 1600, "stop")
        self.assertEqual(reply.finish_reason, "stop")


class ToolArgumentTest(unittest.TestCase):
    def test_arguments_must_be_a_json_object(self):
        self.assertEqual(dump_tool_arguments('{"a": 1}'), ({"a": 1}, ""))
        self.assertEqual(dump_tool_arguments(""), ({}, ""))
        self.assertIsNone(dump_tool_arguments("[1, 2]")[0])
        self.assertIsNone(dump_tool_arguments("{oops")[0])


class _ServerError(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _ok_response():
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=None),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None),
    )


class ServerErrorRetryTest(unittest.IsolatedAsyncioTestCase):
    """P0-2: the smoke run got Ollama 500 ('gemma4 tool call parsing failed') four times in a
    row because the same temperature-0 prompt reproduced the same malformed tool call."""

    async def _chat(self, failures: list[int], tools=None):
        calls = []

        class FakeCompletions:
            async def create(self, **kwargs):
                calls.append(kwargs)
                if len(calls) <= len(failures):
                    raise _ServerError(failures[len(calls) - 1])
                return _ok_response()

        client = ModelClient()
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        messages = [{"role": "user", "content": "hi"}]
        error = None
        reply = None
        with patch("ple_agent.model.asyncio.sleep", new=AsyncMock()):
            try:
                reply = await client.chat(messages, tools=tools)
            except model_module.ModelError as exc:
                error = exc
        return reply, calls, messages, error

    async def test_500_retry_raises_temperature_and_adds_guidance(self):
        tools = [{"type": "function", "function": {"name": "exec"}}]
        reply, calls, messages, error = await self._chat([500], tools=tools)
        self.assertIsNone(error)
        self.assertEqual(reply.attempts, 2)
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertEqual(calls[1]["temperature"], 0.2)
        self.assertEqual(len(calls[0]["messages"]), 1)
        self.assertEqual(len(calls[1]["messages"]), 2)
        self.assertIn("ONE short, valid tool call", calls[1]["messages"][-1]["content"])
        # the loop's own message list never keeps the retry hint
        self.assertEqual(len(messages), 1)

    async def test_consecutive_500s_step_the_temperature_up(self):
        tools = [{"type": "function", "function": {"name": "exec"}}]
        reply, calls, _, error = await self._chat([500, 500, 500, 500], tools=tools)
        self.assertIsNone(reply)
        self.assertIsNotNone(error)
        self.assertIn("500", str(error))
        self.assertEqual([call["temperature"] for call in calls], [0.0, 0.2, 0.4, 0.6])

    async def test_429_retry_keeps_the_same_request(self):
        tools = [{"type": "function", "function": {"name": "exec"}}]
        reply, calls, _, error = await self._chat([429], tools=tools)
        self.assertIsNone(error)
        self.assertEqual(calls[1]["temperature"], 0.0)
        self.assertEqual(len(calls[1]["messages"]), 1)

    async def test_server_error_without_tools_only_changes_temperature(self):
        reply, calls, _, error = await self._chat([502])
        self.assertIsNone(error)
        self.assertEqual(calls[1]["temperature"], 0.2)
        self.assertEqual(len(calls[1]["messages"]), 1)


class ContextGuardTest(unittest.IsolatedAsyncioTestCase):
    """P0-5b: from 28,000 input tokens on the output cap shrinks to what still fits the 32,768-token
    window: min(cap, window - in - 800), never below 512 (P0-4 calls 18-20 were cut by length)."""

    async def asyncSetUp(self):
        self.saved = {k: os.environ.get(k) for k in ("PLE_MAX_OUTPUT_TOKENS", "PLE_CONTEXT_WINDOW",
                                                      "PLE_CONTEXT_GUARD_START")}
        os.environ["PLE_MAX_OUTPUT_TOKENS"] = "2800"
        for k in ("PLE_CONTEXT_WINDOW", "PLE_CONTEXT_GUARD_START"):
            os.environ.pop(k, None)

    async def asyncTearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_guard_start_and_floor(self):
        self.assertEqual(model_module.guarded_output_cap(27_000), 2800)
        self.assertEqual(model_module.guarded_output_cap(28_000), 2800)  # room 3,968 > cap
        self.assertEqual(model_module.guarded_output_cap(29_300), 32768 - 29300 - 800)
        self.assertEqual(model_module.guarded_output_cap(31_500), 512)
        self.assertEqual(model_module.guarded_output_cap(33_000), 512)
        self.assertEqual(model_module.guarded_output_cap(30_000, base_cap=0), 32768 - 30000 - 800)

    async def test_client_shrinks_the_next_call_after_a_large_reply(self):
        class BigReplyCompletions:
            def __init__(self):
                self.calls = []

            async def create(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="ok", tool_calls=None),
                        finish_reason="stop",
                    )],
                    usage=SimpleNamespace(prompt_tokens=29_943, completion_tokens=2_000,
                                          prompt_tokens_details=None),
                )

        client = ModelClient()
        fake = BigReplyCompletions()
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
        await client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(fake.calls[0]["max_tokens"], 2800)
        await client.chat([{"role": "user", "content": "hi"}])
        # predicted next input = 29,943 + 2,000 (appended content) + 600 = 32,543 -> floor 512
        self.assertEqual(fake.calls[1]["max_tokens"], 512)

    async def test_truncated_tool_call_output_is_not_counted_as_appended(self):
        """P0-6 (페이블 R1): a blocked tool call is not appended (only a short note), so do not add
        its 2,800 output tokens to the next input estimate."""
        class TruncatedCompletions:
            def __init__(self):
                self.calls = []

            async def create(self, **kwargs):
                self.calls.append(kwargs)
                call = SimpleNamespace(id="c1", function=SimpleNamespace(name="exec", arguments='{"x": 1}'))
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="", tool_calls=[call]),
                        finish_reason="length",
                    )],
                    usage=SimpleNamespace(prompt_tokens=28_771, completion_tokens=2_800,
                                          prompt_tokens_details=None),
                )

        client = ModelClient()
        fake = TruncatedCompletions()
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
        await client.chat([{"role": "user", "content": "hi"}])
        await client.chat([{"role": "user", "content": "hi"}])
        # next input estimate = 28,771 + 0 + 600 = 29,371 -> cap 32,768 - 29,371 - 800 = 2,597
        self.assertEqual(fake.calls[1]["max_tokens"], 32768 - 29_371 - 800)

    def test_next_input_estimate(self):
        self.assertEqual(model_module.next_input_estimate(0, 100), 0)
        self.assertEqual(model_module.next_input_estimate(27_000, 2_000), 27_000 + 2_000 + 600)
        self.assertEqual(model_module.next_input_estimate(28_771, 2_800, output_appended=False), 28_771 + 600)


if __name__ == "__main__":
    unittest.main()
