"""End-to-end smoke test of the entry, as far as the local machine allows.

Starts `serve.py` exactly as `submission.yaml` does (a `serve` command on `$PORT`),
points the model at a local OpenAI-compatible stand-in that scripts the model's
answers, and connects a fake evaluator that speaks the serve protocol: it sends
the task, serves `exec`/`read_file`/`write_file` against a temporary directory,
and waits for `done`.

It covers what `kit check`'s listen, smoke and cancel stages cover, without
Docker and without a paid model: the 120-second bind, a task that writes
`/app/hello.txt` and ends with `done`, and a cancelled task that still ends with
`done`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from websockets.asyncio.client import connect

REPO = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def completion(content: str | None = None, tool_call: dict | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    finish = "stop"
    if tool_call:
        message["tool_calls"] = [{
            "id": tool_call.get("id", "call_1"),
            "type": "function",
            "function": {"name": tool_call["name"], "arguments": json.dumps(tool_call["arguments"])},
        }]
        finish = "tool_calls"
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gemma-4-26b",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


class MockModel:
    """A local OpenAI-compatible endpoint that replays a script."""

    def __init__(self, script: list[dict], delay_sec: float = 0.0):
        self.script = list(script)
        self.delay_sec = delay_sec
        self.requests = 0
        script_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                script_ref.requests += 1
                if script_ref.delay_sec:
                    time.sleep(script_ref.delay_sec)
                payload = script_ref.script.pop(0) if script_ref.script else completion(content="done")
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class Entry:
    """Runs serve.py as the evaluator would and waits for it to listen."""

    def __init__(self, model_port: int):
        self.port = free_port()
        env = dict(os.environ)
        env.update({
            "PORT": str(self.port),
            "MODEL_API": "google-cloud/gemma-4-26b",
            "MODEL_NAME": "gemma-4-26b",
            "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
            "OPENAI_API_KEY": "local-test-key",
            "PYTHONUNBUFFERED": "1",
        })
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, str(REPO / "serve.py")],
            cwd=str(REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.lines: list[str] = []
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.proc.stderr:  # type: ignore[union-attr]
            self.lines.append(line.rstrip())

    def wait_until_listening(self, timeout: float = 60.0) -> float:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any("listening on" in line for line in self.lines):
                return time.monotonic() - self.started
            if self.proc.poll() is not None:
                raise AssertionError(f"serve.py exited early: {self.proc.returncode}\n" + "\n".join(self.lines))
            time.sleep(0.05)
        raise AssertionError("serve.py did not listen in time\n" + "\n".join(self.lines))

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                stream.close()  # type: ignore[union-attr]
            except Exception:
                pass


class FakeEvaluator:
    """The evaluator side of the serve protocol, against a temporary workdir."""

    def __init__(self, root: Path):
        self.root = root
        self.done: dict | None = None
        self.usage: list[dict] = []
        self.logs: list[str] = []
        self.request_types: list[str] = []

    def _path(self, path: str) -> Path:
        if path.startswith("/app"):
            relative = path[len("/app"):].lstrip("/")
            return self.root / relative if relative else self.root
        return self.root / path.lstrip("/")

    async def run(self, port: int, task: dict, cancel_after_requests: int | None = None,
                  timeout: float = 60.0) -> dict:
        url = f"ws://127.0.0.1:{port}"
        async with connect(url, ping_interval=None, max_size=16 << 20) as ws:
            await ws.send(json.dumps(task))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    frame = await asyncio.wait_for(ws.recv(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                message = json.loads(frame)
                kind = message.get("type")
                self.request_types.append(kind)
                if kind == "usage":
                    self.usage.append(message)
                    continue
                if kind == "log":
                    self.logs.append(message.get("text", ""))
                    continue
                if kind == "done":
                    self.done = message
                    return message
                if kind == "error":
                    self.done = message
                    return message
                reply = await self._handle_request(message)
                await ws.send(json.dumps(reply))
                if cancel_after_requests and len([t for t in self.request_types if t in ("exec", "read_file", "write_file")]) >= cancel_after_requests:
                    await ws.send(json.dumps({"type": "cancel"}))
        return self.done or {}

    async def _handle_request(self, message: dict) -> dict:
        rid = message.get("id")
        kind = message.get("type")
        if kind == "http":
            return await asyncio.to_thread(self._http, message)
        if kind == "exec":
            return {
                "type": "result", "id": rid, "ok": True, "exit_code": 0, "truncated": False, "timed_out": False,
                "output": "/app\n---\n12\t./notes.md\n---\n12\t./notes.md\n",
            }
        if kind == "read_file":
            path = self._path(message["path"])
            if not path.is_file():
                return {"type": "result", "id": rid, "ok": False, "error": f"no such file: {message['path']}"}
            data = path.read_bytes()
            return {"type": "result", "id": rid, "ok": True, "content_b64": base64.b64encode(data).decode(),
                    "size": len(data), "truncated": False}
        if kind == "write_file":
            path = self._path(message["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(message.get("content_b64") or "")
            mode = "ab" if message.get("append") else "wb"
            with path.open(mode) as handle:
                handle.write(data)
            return {"type": "result", "id": rid, "ok": True, "size": len(data)}
        return {"type": "result", "id": rid, "ok": False, "error": f"unsupported request: {kind}"}

    def _http(self, message: dict) -> dict:
        """Serves an `http` request the way the relay does: POST it, return the reply."""
        import urllib.error
        import urllib.request

        rid = message.get("id")
        headers = {str(k): str(v) for k, v in (message.get("headers") or {}).items()}
        body = base64.b64decode(message.get("body_b64") or "")
        request = urllib.request.Request(message["url"], data=body, headers=headers,
                                         method=str(message.get("method") or "POST").upper())
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return {"type": "result", "id": rid, "ok": True, "status": response.status,
                        "headers": {k: v for k, v in response.headers.items()},
                        "body_b64": base64.b64encode(response.read()).decode(), "truncated": False}
        except urllib.error.HTTPError as exc:
            return {"type": "result", "id": rid, "ok": True, "status": exc.code,
                    "headers": {k: v for k, v in exc.headers.items()},
                    "body_b64": base64.b64encode(exc.read()).decode(), "truncated": False}
        except (urllib.error.URLError, OSError) as exc:
            # what the relay answers when the task container cannot reach the URL
            return {"type": "result", "id": rid, "ok": False,
                    "error": f"could not connect: {exc}"}


TASK = {
    "type": "task",
    "protocol": 1,
    "session": "e2e-test",
    # the kit's smoke instruction, verbatim (kit/check.py, SMOKE)
    "instruction": (
        "Create a file named `hello.txt` in the current working directory (`/app`)"
        " whose entire content is the single line:\n\nHELLO\n\nDo not create any"
        " other files. When the file exists, reply with the word done and stop."
    ),
    "workdir": "/app",
    "limits": {"agent_timeout_sec": 600, "exec_timeout_sec": 600, "max_output_bytes": 100000, "max_write_bytes": 10000000},
    "mcp_servers": [],
}


class EntrySmokeTest(unittest.IsolatedAsyncioTestCase):
    async def test_smoke_task_writes_file_and_sends_done(self):
        script = [
            completion(tool_call={"name": "write_file", "arguments": {"path": "/app/hello.txt", "content": "HELLO\n"}}),
            completion(content="done"),
        ]
        with tempfile.TemporaryDirectory() as tmp, MockModel(script) as model:
            entry = Entry(model.port)
            try:
                listen_sec = entry.wait_until_listening()
                self.assertLess(listen_sec, 120, "the server must accept a connection within 120 seconds")
                evaluator = FakeEvaluator(Path(tmp))
                done = await evaluator.run(entry.port, TASK)
                written = (Path(tmp) / "hello.txt").read_text()
            finally:
                entry.stop()

        self.assertEqual(done.get("type"), "done", done)
        self.assertIn("/app/hello.txt", done.get("final_message", ""))
        self.assertEqual(written, "HELLO\n")
        self.assertTrue(any(u.get("model") for u in evaluator.usage), "token usage must be reported")
        self.assertEqual(model.requests, 2)

    async def test_cancelled_task_still_sends_done(self):
        script = [completion(content="thinking about the task")] * 5
        with tempfile.TemporaryDirectory() as tmp, MockModel(script, delay_sec=5.0) as model:
            entry = Entry(model.port)
            try:
                entry.wait_until_listening()
                evaluator = FakeEvaluator(Path(tmp))
                started = time.monotonic()
                done = await evaluator.run(entry.port, TASK, cancel_after_requests=1, timeout=30)
                elapsed = time.monotonic() - started
            finally:
                entry.stop()

        self.assertEqual(done.get("type"), "done", done)
        self.assertLess(elapsed, 20, "a cancelled task must finish promptly, not after the model call")
        self.assertIn("cancelled", done.get("final_message", "").lower())


if __name__ == "__main__":
    unittest.main()
