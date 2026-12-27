"""Model client tests: the output cap, and what a reply is turned into."""

from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace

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


if __name__ == "__main__":
    unittest.main()
