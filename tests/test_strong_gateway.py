"""The entry against a gateway that behaves as the kit documents for a reasoning model.

The local Ollama proxy forgives three things the evaluation gateway does not:

1. a Gemini tool call must come back with its thought signature, "one of the endpoint's
   own fields" (kit: sample_submissions/minimal/serve.py), or the request is refused (400);
2. every tool call in the history needs an answer, or the request is refused (400);
3. the model reasons at its highest level by default (kit: docs/models.md) and that
   reasoning is paid from the same output limit, so a small limit returns an empty reply.

An HTTP 400 counts against the score, so these run in the ordinary test suite.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ple_agent import profile, vision
from tests.test_server_e2e import TASK, Entry, FakeEvaluator

REPO = Path(__file__).resolve().parent.parent
REASONING_TOKENS = 6000


class StrictGateway:
    """Replays tool calls, refusing what the real gateway refuses."""

    def __init__(self, turns: list[list[dict]], refuse_images: bool = False, efforts: tuple = ()):
        self.turns = list(turns)
        self.refuse_images = refuse_images
        self.efforts = efforts
        self.reasoning = REASONING_TOKENS
        self.requests: list[dict] = []
        self.refusals: list[str] = []
        ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                ref.requests.append(body)
                problem = ref.problem(body)
                if problem:
                    ref.refusals.append(problem)
                    self._reply(400, {"error": {"message": problem, "code": 400}})
                    return
                self._reply(200, ref.answer(body))

            def _reply(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except BrokenPipeError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]

    def problem(self, body: dict) -> str:
        messages = body.get("messages") or []
        if self.efforts and body.get("reasoning_effort") not in self.efforts:
            return f"Invalid reasoning_effort: {body.get('reasoning_effort')}"
        for index, message in enumerate(messages):
            if self.refuse_images and isinstance(message.get("content"), list):
                if any(part.get("type") == "image_url" for part in message["content"]):
                    return "image input is not supported"
            calls = message.get("tool_calls") or []
            answered = {m.get("tool_call_id") for m in messages[index + 1:] if m.get("role") == "tool"}
            for call in calls:
                if self.reasoning and not (call.get("provider_specific_fields") or {}).get("thought_signature"):
                    return "Function call is missing a thought_signature"
                if call["id"] not in answered:
                    return f"tool call {call['id']} has no response"
                json.loads(call["function"]["arguments"])
        return ""

    def answer(self, body: dict) -> dict:
        limit = body.get("max_completion_tokens") or body.get("max_tokens") or 65536
        if limit <= self.reasoning:
            return self._completion({"role": "assistant", "content": ""}, "length", limit)
        if not self.turns or body.get("tool_choice") == "none":
            return self._completion({"role": "assistant", "content": "done"}, "stop", REASONING_TOKENS + 5)
        calls = [{
            "id": f"call_{len(self.requests)}_{n}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            "provider_specific_fields": {"thought_signature": f"sig-{len(self.requests)}-{n}"},
        } for n, call in enumerate(self.turns.pop(0))]
        return self._completion({"role": "assistant", "content": None, "tool_calls": calls},
                                "tool_calls", REASONING_TOKENS + 200)

    @staticmethod
    def _completion(message: dict, finish: str, out: int) -> dict:
        return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 900, "completion_tokens": out, "total_tokens": 900 + out}}

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def manifest_env() -> dict[str, str]:
    """The `env:` block of submission.yaml, so the test runs what the evaluator runs."""
    env, inside = {}, False
    for line in (REPO / "submission.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("env:"):
            inside = True
        elif inside and line.startswith("  ") and ":" in line and not line.strip().startswith("#"):
            name, value = line.strip().split(":", 1)
            env[name] = value.split(" #")[0].strip().strip('"')
        elif inside and line and not line.startswith((" ", "#")):
            inside = False
    return env


class StrongEntry(Entry):
    """serve.py on a named model with the manifest's own settings."""

    def __init__(self, model_port: int, model: str):
        self._model = model
        original = subprocess.Popen

        def popen(cmd, **kwargs):
            kwargs["env"] = {**kwargs["env"], **manifest_env(),
                             "MODEL_API": f"google-cloud/{model}", "MODEL_NAME": model}
            return original(cmd, **kwargs)

        subprocess.Popen = popen
        try:
            super().__init__(model_port)
        finally:
            subprocess.Popen = original


def picture() -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (64, 48), "navy").save(out, "PNG")
    return out.getvalue()


WRITE_HELLO = {"name": "write_file", "arguments": {"path": "/app/hello.txt", "content": "HELLO\n"}}
LOOK = {"name": "exec", "arguments": {"command": "ls"}}


class StrongGatewayTest(unittest.IsolatedAsyncioTestCase):
    async def _run(self, turns, model="gemini-4-hydrogen", files=None, task=TASK, **gateway):
        with tempfile.TemporaryDirectory() as tmp, StrictGateway(turns, **gateway) as fake:
            root = Path(tmp)
            for name, data in (files or {}).items():
                (root / name).write_bytes(data)
            entry = StrongEntry(fake.port, model)
            try:
                entry.wait_until_listening()
                evaluator = FakeEvaluator(root)
                done = await evaluator.run(entry.port, task, timeout=60)
            finally:
                entry.stop()
            hello = root / ("mcp.txt" if task.get("mcp_servers") else "hello.txt")
            return done, (hello.read_text() if hello.is_file() else None), fake, evaluator

    async def test_two_tool_turns_reach_done_without_a_refused_request(self):
        done, hello, fake, _ = await self._run([[LOOK], [WRITE_HELLO]])
        self.assertEqual(fake.refusals, [])
        self.assertEqual(hello, "HELLO\n")
        self.assertEqual(done.get("type"), "done")

    async def test_every_parallel_tool_call_gets_an_answer(self):
        done, hello, fake, _ = await self._run([[LOOK] * 11, [WRITE_HELLO]])
        self.assertEqual(fake.refusals, [])
        self.assertEqual(hello, "HELLO\n")

    async def test_a_refused_reasoning_level_is_lowered_once(self):
        _, hello, fake, _ = await self._run([[LOOK], [WRITE_HELLO]], efforts=("low", "medium", "high"))
        self.assertEqual(len(fake.refusals), 1)
        self.assertEqual(hello, "HELLO\n")

    async def test_the_kit_mcp_task_passes_on_the_strong_path(self):
        from tests.test_mcp import WORD, McpStub
        from tests.test_mcp_e2e import MCP_TASK

        with McpStub() as stub:
            task = {**MCP_TASK, "mcp_servers": [{"name": "apps", "url": stub.url, "transport": "streamable-http"}]}
            _, word, fake, evaluator = await self._run(
                [[{"name": "mcp__apps__secret_word", "arguments": {}}],
                 [{"name": "write_file", "arguments": {"path": "/app/mcp.txt", "content": WORD}}]], task=task)
        self.assertEqual(fake.refusals, [])
        self.assertEqual((word or "").strip(), WORD)
        self.assertIn("http", evaluator.request_types)

    async def test_a_scanned_page_reaches_the_model_as_a_picture(self):
        look = {"name": "view_image", "arguments": {"path": "/app/sheet.png", "region": [0, 0, 0.5, 0.5]}}
        _, hello, fake, _ = await self._run([[look], [WRITE_HELLO]], files={"sheet.png": picture()})
        self.assertEqual(fake.refusals, [])
        self.assertEqual(hello, "HELLO\n")
        parts = [p for m in fake.requests[-1]["messages"] if isinstance(m.get("content"), list) for p in m["content"]]
        self.assertTrue(any(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image/") for p in parts))
        # the picture is sent once, not a second time as text inside the tool result
        self.assertFalse(any("base64" in str(m.get("content")) for m in fake.requests[-1]["messages"]
                             if m.get("role") == "tool"))

    async def test_an_endpoint_without_pictures_does_not_end_the_task(self):
        look = {"name": "view_image", "arguments": {"path": "/app/sheet.png"}}
        _, hello, fake, _ = await self._run([[look], [WRITE_HELLO]], files={"sheet.png": picture()},
                                            refuse_images=True)
        self.assertEqual(len(fake.refusals), 1)
        self.assertEqual(hello, "HELLO\n")
        self.assertNotIn("view_image", [t["function"]["name"] for t in fake.requests[-1]["tools"]])


class ProfileTest(unittest.TestCase):
    def test_the_model_name_alone_picks_the_budgets(self):
        weak, strong = {"MODEL_NAME": "gemma-4-26b"}, {"MODEL_NAME": "gemini-helium"}
        self.assertEqual(profile.apply(weak), "small")
        self.assertEqual(profile.apply(strong), "strong")
        # what submission.yaml set for the 26B runs of 2026-12-29
        self.assertEqual([weak[k] for k in ("PLE_MAX_MODEL_CALLS", "PLE_MAX_OUTPUT_TOKENS", "PLE_TASK_TIME_CAP_SEC",
                                            "PLE_WRITE_GATE_CALL", "PLE_WRITE_GATE_SEC")],
                         ["40", "2800", "3300", "8", "1500"])
        self.assertNotIn("PLE_REASONING_EFFORT", weak)
        self.assertEqual(strong["PLE_REASONING_EFFORT"], "xhigh")

    def test_the_manifest_wins_and_no_model_means_no_change(self):
        env = {"MODEL_NAME": "gemini-4-hydrogen", "PLE_MAX_MODEL_CALLS": "7"}
        profile.apply(env)
        self.assertEqual(env["PLE_MAX_MODEL_CALLS"], "7")
        empty: dict[str, str] = {}
        self.assertEqual(profile.apply(empty), "")
        self.assertEqual(empty, {})


class VisionTest(unittest.TestCase):
    def test_a_pdf_region_shows_the_named_corner(self):
        from PIL import Image

        page = Image.new("RGB", (600, 400), "white")
        page.paste((255, 0, 0), (300, 0, 600, 200))      # red top right quarter
        pdf = io.BytesIO()
        page.save(pdf, "PDF")
        seen = vision.render(pdf.getvalue(), 1, [0.55, 0.05, 0.95, 0.45])
        shown = Image.open(io.BytesIO(base64.b64decode(seen["data_uri"].split(",")[1]))).convert("RGB")
        red, green, _ = shown.getpixel((shown.width // 2, shown.height // 2))
        self.assertGreater(red, 200)
        self.assertLess(green, 60)
        self.assertLessEqual(max(shown.size), vision.MAX_SIDE + 1)

    def test_bad_input_is_explained_not_raised_as_a_crash(self):
        for data, page, region in ((b"not a picture", 1, None), (picture(), 9, None), (picture(), 1, [0.5, 0, 0.2, 1])):
            with self.assertRaises(vision.VisionError):
                vision.render(data, page, region)


if __name__ == "__main__":
    unittest.main()
