"""MCP client tests against a local streamable-HTTP stand-in.

The stand-in answers like the kit's MCP stage stub (`kit/check.py` MCP_STUB):
one tool, replies in server-sent events, sets `Mcp-Session-Id`, answers a
JSON-RPC batch with a batch. The tests also cover what a held-out task can throw
at the client: a JSON (not SSE) reply, paging through a catalog, a JSON-RPC error,
an HTTP error, and a catalog too large to offer as native tools.
"""

from __future__ import annotations

import asyncio
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ple_agent.mcp import McpClient, McpServer, iter_messages

WORD = "MCP-TEST0001"


class FakeSession:
    """The serve protocol's `http` request, against a real local socket."""

    def __init__(self, time_left: float | None = 3600):
        self._left = time_left
        self.kinds: list[str] = []
        self.urls: list[str] = []
        self.timeouts: list[int] = []

    async def http(self, method, url, headers=None, body=None, timeout_sec=120):
        self.kinds.append("http")
        self.urls.append(url)
        self.timeouts.append(timeout_sec)
        return await asyncio.to_thread(self._post, method, url, headers or {}, body or b"")

    @staticmethod
    def _post(method, url, headers, body):
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return {"status": response.status, "headers": dict(response.headers),
                        "body": response.read(), "truncated": False}
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, "headers": dict(exc.headers), "body": exc.read(),
                    "truncated": False}

    def time_left(self):
        return self._left


class McpStub:
    """A streamable HTTP MCP server with one secret tool."""

    def __init__(self, mode: str = "sse", tools: list[dict] | None = None,
                 pages: list[list[dict]] | None = None, error_tool: str = "explode",
                 extra_batch: bool = False):
        self.mode = mode
        self.pages = pages
        self.error_tool = error_tool
        self.extra_batch = extra_batch
        self.tools = tools if tools is not None else [{
            "name": "secret_word", "description": "Returns the secret word.",
            "inputSchema": {"type": "object", "properties": {}},
        }]
        self.requests: list[dict] = []
        self.headers_seen: list[dict] = []
        self.list_calls = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                body = json.loads(raw or b"{}")
                stub.requests.append(body)
                stub.headers_seen.append({k.lower(): v for k, v in dict(self.headers).items()})
                batch = body if isinstance(body, list) else [body]
                answers = [stub.answer(message) for message in batch
                           if isinstance(message, dict) and "id" in message]
                if not answers:
                    return self.reply(202, b"")
                data = answers if isinstance(body, list) else answers[0]
                if stub.extra_batch and not isinstance(body, list):
                    data = [{"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}, data]
                if stub.mode == "json":
                    return self.reply(200, json.dumps(data).encode(), "application/json")
                return self.reply(200, b"event: message\ndata: " + json.dumps(data).encode() + b"\n\n")

            def do_GET(self):
                self.reply(405, b"")

            def reply(self, code, body, content_type="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Mcp-Session-Id", "test-session-1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp/"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def answer(self, message):
        method = message.get("method")
        params = message.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "apps", "version": "1"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            self.list_calls += 1
            if self.pages:
                page = self.pages[min(self.list_calls - 1, len(self.pages) - 1)]
                result = {"tools": page}
                if self.list_calls < len(self.pages):
                    result["nextCursor"] = f"page-{self.list_calls + 1}"
            else:
                result = {"tools": self.tools}
        elif method == "tools/call":
            known = {tool.get("name") for tool in self.tools}
            if params.get("name") == self.error_tool or params.get("name") not in known:
                return {"jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32602, "message": f"unknown tool: {params.get('name')}"}}
            result = {"content": [{"type": "text", "text": WORD}], "isError": False}
        else:
            return {"jsonrpc": "2.0", "id": message["id"],
                    "error": {"code": -32601, "message": "unknown"}}
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def methods(self):
        return [message.get("method") for message in self.requests if isinstance(message, dict)]


class StreamableHttpContractTest(unittest.IsolatedAsyncioTestCase):
    async def test_initialize_then_list_then_call(self):
        with McpStub() as stub:
            session = FakeSession()
            client = await McpClient(session, [
                {"name": "apps", "url": stub.url, "transport": "streamable-http"},
            ]).start()

            self.assertEqual(client.errors, [])
            self.assertEqual([tool.name for tool in client.tools], ["secret_word"])
            server = client.servers[0]
            self.assertEqual(server.session_id, "test-session-1")
            self.assertEqual(server.protocol_version, "2025-06-18")

            payload = await client.call("apps", "secret_word", {})
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["text"], WORD)

        methods = stub.methods()
        self.assertEqual(methods[:3], ["initialize", "notifications/initialized", "tools/list"])
        self.assertIn("tools/call", methods)
        # the notification carries no id, as the spec requires
        notification = stub.requests[1]
        self.assertNotIn("id", notification)
        # Accept names both reply shapes, and the session/protocol headers come back
        first_headers = stub.headers_seen[0]
        self.assertIn("text/event-stream", first_headers.get("accept", ""))
        self.assertIn("application/json", first_headers.get("accept", ""))
        self.assertEqual(first_headers.get("content-type"), "application/json")
        self.assertNotIn("mcp-session-id", first_headers)
        later = [h for h in stub.headers_seen[2:]]
        self.assertTrue(all(h.get("mcp-session-id") == "test-session-1" for h in later))
        self.assertTrue(all(h.get("mcp-protocol-version") == "2025-06-18" for h in later))
        self.assertTrue(session.kinds and set(session.kinds) == {"http"})
        self.assertTrue(all(url == stub.url for url in session.urls))


class ReplyShapeTest(unittest.IsolatedAsyncioTestCase):
    async def test_json_reply_without_events(self):
        with McpStub(mode="json") as stub:
            client = await McpClient(FakeSession(), [
                {"name": "apps", "url": stub.url},
            ]).start()
            payload = await client.call("apps", "secret_word", {})
        self.assertEqual(payload["text"], WORD)

    def test_iter_messages_reads_sse_events_and_batches(self):
        sse = (b"event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n"
               b": keepalive\n\n"
               b"event: message\ndata: [{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{}}]\n\n")
        messages = iter_messages(sse, "text/event-stream")
        self.assertEqual([message["id"] for message in messages], [1, 2])
        plain = iter_messages(json.dumps({"jsonrpc": "2.0", "result": {}}).encode(), "application/json")
        self.assertEqual(len(plain), 1)

    async def test_batch_reply_is_matched_by_id(self):
        """A batch answer holding another message still resolves our request."""
        with McpStub(extra_batch=True) as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
            payload = await client.call("apps", "secret_word", {})
        self.assertEqual(payload["text"], WORD)


class FailureTest(unittest.IsolatedAsyncioTestCase):
    async def test_jsonrpc_error_is_a_tool_error_not_a_crash(self):
        with McpStub() as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
            payload = await client.call("apps", "explode", {})
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "mcp_error")
        self.assertIn("-32602", payload["message"])

    async def test_unreachable_server_is_logged_and_leaves_no_tools(self):
        client = McpClient(FakeSession(), [
            {"name": "dead", "url": "http://127.0.0.1:9/mcp/"},
        ])
        await client.start()
        self.assertEqual(client.tools, [])
        self.assertTrue(client.errors)
        self.assertIn("dead", client.errors[0])

    async def test_unknown_server_and_unknown_tool(self):
        with McpStub() as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
            missing = await client.call("nope", "secret_word", {})
            wrong = await client.call("apps", "no_such_tool", {})
        self.assertEqual(missing["error"], "unknown_mcp_server")
        # an unknown tool reaches the server, which answers with a JSON-RPC error
        self.assertEqual(wrong["error"], "mcp_error")
        self.assertIn("no_such_tool", wrong["message"])


class CatalogTest(unittest.IsolatedAsyncioTestCase):
    async def test_paging_reads_every_page(self):
        pages = [
            [{"name": "one", "inputSchema": {"type": "object", "properties": {}}}],
            [{"name": "two", "inputSchema": {"type": "object", "properties": {}}}],
            [{"name": "three", "inputSchema": {"type": "object", "properties": {}}}],
        ]
        with McpStub(pages=pages) as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
        self.assertEqual([tool.name for tool in client.tools], ["one", "two", "three"])

    async def test_small_catalog_gets_native_tools(self):
        with McpStub() as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
        self.assertEqual(client.tools[0].native, "mcp__apps__secret_word")
        schemas = client.schemas()
        self.assertEqual([s["function"]["name"] for s in schemas], ["mcp__apps__secret_word"])
        self.assertEqual(schemas[0]["function"]["parameters"], {"type": "object", "properties": {}})

    async def test_large_catalog_is_offered_through_mcp_call_only(self):
        tools = [{"name": f"tool_{index}", "description": "x" * 50,
                  "inputSchema": {"type": "object", "properties": {"a": {"type": "string"}}}}
                 for index in range(40)]
        with McpStub(tools=tools) as stub:
            client = await McpClient(FakeSession(), [{"name": "apps", "url": stub.url}]).start()
        self.assertEqual(len(client.tools), 40)
        self.assertEqual([tool for tool in client.tools if tool.native], [])
        self.assertTrue(any("mcp_call only" in note for note in client.notes))

    def test_native_names_are_sanitized_and_unique(self):
        from ple_agent.mcp import _native_name

        taken: set[str] = set()
        first = _native_name("my server", "read/doc", taken)
        second = _native_name("my_server", "read_doc", taken)
        self.assertEqual(first, "mcp__my_server__read_doc")
        self.assertNotEqual(first, second)
        self.assertTrue(second.startswith("mcp__my_server__read_doc"))
        long = _native_name("s", "t" * 80, taken)
        self.assertLessEqual(len(long), 64)

    def test_catalog_text_lists_servers_and_issues(self):
        client = McpClient(FakeSession(), [{"name": "apps", "url": "http://127.0.0.1:9/mcp/"}])
        self.assertIn("apps", client.catalog_text())
        client.errors.append("apps: down")
        self.assertIn("MCP issue", client.catalog_text())


class ToolRunnerDispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_tools_are_reachable_through_the_runner(self):
        from ple_agent.tools import ToolRunner

        class Session:
            workdir = "/app"
            instruction = ""
            limits: dict = {}
            written: list = []

            def time_left(self):
                return 3600.0

        with McpStub() as stub:
            session = FakeSession()
            client = await McpClient(session, [{"name": "apps", "url": stub.url}]).start()
            runner = ToolRunner(Session(), mcp=client)
            names = [schema["function"]["name"] for schema in runner.schemas()]
            self.assertIn("mcp_call", names)
            self.assertIn("mcp_list_tools", names)
            self.assertIn("mcp__apps__secret_word", names)

            direct = await runner.run("mcp__apps__secret_word", {})
            self.assertEqual(direct["text"], WORD)
            self.assertIn("write exactly the text", direct["note"])

            generic = await runner.run("mcp_call", {
                "server": "apps", "tool": "secret_word", "arguments": "{}",
            })
            self.assertEqual(generic["text"], WORD)

            listed = await runner.run("mcp_list_tools", {"query": "secret"})
            self.assertEqual(listed["tools"][0]["name"], "secret_word")
            empty = await runner.run("mcp_list_tools", {"query": "nothing-matches"})
            self.assertEqual(empty["total"], 0)

    async def test_runner_without_mcp_offers_no_mcp_tools(self):
        from ple_agent.tools import ToolRunner

        class Session:
            workdir = "/app"

        runner = ToolRunner(Session())
        names = [schema["function"]["name"] for schema in runner.schemas()]
        self.assertNotIn("mcp_call", names)

    async def test_server_needs_a_url(self):
        client = McpClient(FakeSession(), [
            {"name": "no-url"}, {"name": "ftp", "url": "http://h/mcp/", "transport": "sse"},
        ])
        self.assertEqual(client.servers, [])
        self.assertTrue(client.notes)


if __name__ == "__main__":
    unittest.main()
