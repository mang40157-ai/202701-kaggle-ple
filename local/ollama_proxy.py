"""A small OpenAI-compatible chat endpoint in front of Ollama, for local runs.

`kit check` asks `MODEL_PROXY_URL` for `/chat/completions` the way the
evaluation server's model proxy answers it. Litellm (the kit's own choice, see
`kit/model_proxy/` upstream) is a heavy install; this file does the one job the
check and the harness need, with nothing but the standard library:

  GET  /v1/models            one model, the name `submission.yaml` names
  GET  /health/liveliness    a liveness line
  POST /v1/chat/completions  a chat turn, tool calls included (stream or not)

Usage, from the competition folder (key comes from `proxy.cfg`):

    python3 202701-kaggle-ple/local/ollama_proxy.py gemma4:e4b [port]

Nothing leaves this machine: the model is Ollama on 127.0.0.1, cost $0.
"""

import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO = pathlib.Path(__file__).resolve().parent.parent
OLLAMA = "http://127.0.0.1:11434"
# the name submission.yaml asks the proxy for; a second local model gets its own proxy and name
MODEL_NAME = os.environ.get("PLE_PROXY_MODEL_NAME") or "gemma-4-26b"
# 2026-12-28 P0-7d: context window for local smoke runs. Measured on the RTX 3060: 49,152 loads in
# ~22 s with 279 MiB GPU memory free; 65,536 leaves only ~86 MiB (too tight). Default stays 32,768
# so the committed entry is unchanged; a local smoke passes PLE_PROXY_NUM_CTX=49152 (and matching
# PLE_CONTEXT_WINDOW=49152 in the harness env).
NUM_CTX = int(os.environ.get("PLE_PROXY_NUM_CTX") or "32768")
TAG = sys.argv[1] if len(sys.argv) > 1 else "gemma4:26b"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
# 2026-12-27: gemma4:26b has thinking on by default in Ollama; thinking alone can eat the
# whole max_tokens budget, leaving content "" and finish_reason "stop" (the harness then
# loops on empty replies). Default thinking OFF here; PLE_PROXY_THINK=1 turns it back on.
THINK_DEFAULT = str(os.environ.get("PLE_PROXY_THINK", "0")).strip().lower() not in ("", "0", "false", "off", "no")


def key() -> str:
    """The key `kit check` sends, from proxy.cfg next to the repository."""
    for line in (REPO.parent / "proxy.cfg").read_text(encoding="utf-8").splitlines():
        if line.startswith("MODEL_PROXY_KEY="):
            return line.split("=", 1)[1].strip()
    return ""


def to_ollama(messages: list[dict]) -> list[dict]:
    """OpenAI messages -> Ollama messages (tool arguments become objects)."""
    out = []
    for message in messages:
        item = dict(message)
        calls = item.get("tool_calls")
        if calls:
            fixed = []
            for call in calls:
                function = dict(call.get("function") or {})
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        function["arguments"] = json.loads(arguments or "{}")
                    except ValueError:
                        function["arguments"] = {}
                fixed.append({"function": function})
            item["tool_calls"] = fixed
        out.append(item)
    return out


def to_openai(result: dict) -> dict:
    """Ollama's answer -> an OpenAI chat completion (tool arguments as strings)."""
    message = result.get("message") or {}
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {
                "name": function.get("name"),
                "arguments": json.dumps(function.get("arguments") or {}),
            },
        })
    out = {"role": "assistant", "content": message.get("content") or ""}
    if calls:
        out["tool_calls"] = calls
        out["content"] = message.get("content") or ""
    done = bool(result.get("done"))
    done_reason = str(result.get("done_reason") or "")
    # 2026-12-27 P0-2: a reply cut at the output cap can still carry the beginning of a tool
    # call. done_reason="length" wins over "tool_calls" so the harness blocks the half-written
    # call instead of executing it (smoke run: cut-off exec heredoc -> Ollama 500 on the next
    # call). The partial call stays in the message so the harness can see what was cut.
    if done_reason == "length":
        finish = "length"
    elif calls:
        finish = "tool_calls"
    elif done:
        finish = "stop"
    else:
        finish = "length"
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": out,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": result.get("prompt_eval_count") or 0,
            "completion_tokens": result.get("eval_count") or 0,
            "total_tokens": (result.get("prompt_eval_count") or 0) + (result.get("eval_count") or 0),
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet: the bridge log is the record
        pass

    def _send(self, status: int, body: dict | str) -> None:
        raw = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802 - http.server's name
        if self.path.startswith("/v1/models"):
            self._send(200, {"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "owned_by": "ollama", "created": 0},
            ]})
        elif "liveliness" in self.path or self.path.rstrip("/") in ("", "/health"):
            self._send(200, "I'm alive!")
        else:
            self._send(404, {"error": {"message": "no such route"}})

    def do_POST(self):  # noqa: N802 - http.server's name
        if not self.path.startswith("/v1/chat/completions"):
            self._send(404, {"error": {"message": "no such route"}})
            return
        auth = self.headers.get("Authorization", "")
        if auth.split()[-1:] != [key()]:
            self._send(401, {"error": {"message": "invalid key"}})
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        options = {"temperature": body.get("temperature", 0.0), "num_ctx": NUM_CTX}
        limit = body.get("max_tokens") or body.get("max_completion_tokens")
        if limit:
            options["num_predict"] = int(limit)
        think = body.get("think")
        if think is None and str(body.get("reasoning_effort") or "").strip().lower() in ("none", "off", "false", "0"):
            think = False
        if think is None:
            think = THINK_DEFAULT
        request = {"model": TAG, "messages": to_ollama(body.get("messages") or []),
                   "stream": False, "options": options, "think": bool(think)}
        if TAG.startswith("gpt-oss") and not think:
            del request["think"]        # gpt-oss always reasons: leave its level to Ollama
        if body.get("tools"):
            request["tools"] = body["tools"]
        if body.get("response_format"):
            request["format"] = "json"
        http = urllib.request.Request(
            OLLAMA + "/api/chat", json.dumps(request).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(http, timeout=1800) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as error:
            self._send(error.code, {"error": {"message": error.read().decode(errors="replace")[:500]}})
            return
        except Exception as error:  # noqa: BLE001 - report what happened
            self._send(502, {"error": {"message": f"{type(error).__name__}: {error}"}})
            return
        if body.get("stream"):
            chunk = {"id": "chatcmpl-stream", "object": "chat.completion.chunk",
                     "created": int(time.time()), "model": MODEL_NAME,
                     "choices": [{"index": 0, "delta": {"role": "assistant",
                                                        "content": (result.get("message") or {}).get("content") or ""},
                                  "finish_reason": "stop"}]}
            raw = (f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self._send(200, to_openai(result))


if __name__ == "__main__":
    print(f"openai-compatible proxy on 0.0.0.0:{PORT} -> ollama {TAG} as {MODEL_NAME}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
