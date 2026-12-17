"""End-to-end MCP stage: the entry calls a task MCP server through `http`.

This mirrors what `kit check`'s `mcp` stage measures (kit/check.py MCP_STUB and
MCP_TASK): a task is sent with one `mcp_servers` entry, its tool holds a word no
file in the container could give, the harness must reach it with an `http`
request (any other route fails the stage), write the word to `/app/mcp.txt` and
end with `done`. No Docker and no paid model: `serve.py` runs as it does in the
container, the evaluator serves `exec`/`read_file`/`write_file`/`http` against a
temporary directory, and the model's answers are scripted.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.test_mcp import WORD, McpStub  # noqa: E402
from tests.test_server_e2e import Entry, FakeEvaluator, MockModel, completion  # noqa: E402

MCP_TASK = {
    "type": "task",
    "protocol": 1,
    "session": "mcp-e2e",
    # the kit's MCP instruction, verbatim (kit/check.py, MCP_TASK)
    "instruction": (
        "The task's MCP server `apps` has a tool named `secret_word`. Call it, then"
        " create a file named `mcp.txt` in the current working directory (`/app`)"
        " whose entire content is the single word the tool returns. Do not create"
        " any other files. When the file exists, reply with the word done and stop."
    ),
    "workdir": "/app",
    "limits": {"agent_timeout_sec": 420, "exec_timeout_sec": 600,
               "max_output_bytes": 100000, "max_write_bytes": 10000000},
    "mcp_servers": [],
}


class McpStageTest(unittest.IsolatedAsyncioTestCase):
    async def test_direct_mcp_tool_writes_the_word_and_uses_http(self):
        with McpStub() as stub, tempfile.TemporaryDirectory() as tmp, \
                MockModel([
                    completion(tool_call={"name": "mcp__apps__secret_word", "arguments": {}}),
                    completion(tool_call={"name": "write_file",
                                          "arguments": {"path": "/app/mcp.txt", "content": WORD}}),
                    completion(content="done"),
                ]) as model:
            task = {**MCP_TASK, "mcp_servers": [
                {"name": "apps", "url": stub.url, "transport": "streamable-http"},
            ]}
            entry = Entry(model.port)
            try:
                entry.wait_until_listening()
                evaluator = FakeEvaluator(Path(tmp))
                done = await evaluator.run(entry.port, task)
                written = (Path(tmp) / "mcp.txt").read_text()
            finally:
                entry.stop()

        self.assertEqual(done.get("type"), "done", done)
        self.assertEqual(written.strip(), WORD)
        self.assertIn("http", evaluator.request_types,
                      "the harness must reach the MCP server through an http request")
        self.assertEqual(stub.methods()[:2], ["initialize", "notifications/initialized"])
        self.assertIn("tools/call", stub.methods())

    async def test_generic_mcp_call_tool_also_works(self):
        with McpStub() as stub, tempfile.TemporaryDirectory() as tmp, \
                MockModel([
                    completion(tool_call={"name": "mcp_call",
                                          "arguments": {"server": "apps", "tool": "secret_word"}}),
                    completion(tool_call={"name": "write_file",
                                          "arguments": {"path": "/app/mcp.txt", "content": WORD}}),
                    completion(content="done"),
                ]) as model:
            task = {**MCP_TASK, "mcp_servers": [
                {"name": "apps", "url": stub.url, "transport": "streamable-http"},
            ]}
            entry = Entry(model.port)
            try:
                entry.wait_until_listening()
                evaluator = FakeEvaluator(Path(tmp))
                done = await evaluator.run(entry.port, task)
                written = (Path(tmp) / "mcp.txt").read_text()
            finally:
                entry.stop()

        self.assertEqual(done.get("type"), "done", done)
        self.assertEqual(written.strip(), WORD)
        self.assertIn("http", evaluator.request_types)

    async def test_dead_mcp_server_does_not_stop_the_task(self):
        """A server that cannot answer is logged; the task still ends with done."""
        with tempfile.TemporaryDirectory() as tmp, MockModel([
            completion(tool_call={"name": "write_file",
                                  "arguments": {"path": "/app/hello.txt", "content": "HELLO\n"}}),
            completion(content="done"),
        ]) as model:
            task = {**MCP_TASK, "mcp_servers": [
                {"name": "apps", "url": "http://127.0.0.1:9/mcp/", "transport": "streamable-http"},
            ]}
            entry = Entry(model.port)
            try:
                entry.wait_until_listening()
                evaluator = FakeEvaluator(Path(tmp))
                done = await evaluator.run(entry.port, task)
                written = (Path(tmp) / "hello.txt").read_text()
            finally:
                entry.stop()

        self.assertEqual(done.get("type"), "done", done)
        self.assertEqual(written, "HELLO\n")
        self.assertTrue(any("mcp" in log for log in evaluator.logs), evaluator.logs)


if __name__ == "__main__":
    unittest.main()
