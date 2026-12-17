"""Client side of the PLE serve protocol, version 1.

Implemented from the public specification (google-research/ple,
`docs/protocol.md`), with no third-party code. One `Session` is one task: the
evaluator opens the WebSocket, sends `{"type": "task", ...}`, and then answers
the requests this session sends until the harness finishes with `done` (or
`error`).

The session never runs more than one request at a time and never queues a
one-way message behind a request slot: `done` must not be delayed by an
outstanding request (docs/protocol.md §2).
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import time
from typing import Any

from websockets.exceptions import ConnectionClosed

MAX_FRAME = 16 << 20
MAX_WRITE_BYTES = 10_000_000
MAX_TIMEOUT_SEC = 600


class Cancelled(Exception):
    """The evaluator cancelled the task or closed the connection."""


class TaskError(Exception):
    """The evaluator refused a request (ok: false) or the request was invalid."""


def _text(label: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise TaskError(f"{label} must be a non-empty string")
    if "\x00" in value:
        raise TaskError(f"{label} must not contain a NUL byte")
    return value


def _seconds(value: Any) -> int:
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        return 120
    return max(1, min(seconds, MAX_TIMEOUT_SEC))


class Session:
    """One task's connection to the evaluator."""

    def __init__(self, ws: Any, task: dict[str, Any]):
        self.ws = ws
        self.task = task
        self.session_id = str(task.get("session") or "")
        self.instruction = str(task.get("instruction") or "")
        self.workdir = str(task.get("workdir") or "/")
        limits = task.get("limits") if isinstance(task.get("limits"), dict) else {}
        self.limits: dict[str, Any] = limits
        self.exec_timeout_cap = _seconds(limits.get("exec_timeout_sec", 600))
        self.max_output_bytes = int(limits.get("max_output_bytes") or 100_000)
        budget = limits.get("agent_timeout_sec")
        self.deadline = (
            time.monotonic() + float(budget)
            if isinstance(budget, (int, float)) and budget > 0
            else None
        )
        servers = task.get("mcp_servers")
        self.mcp_servers = [s for s in servers if isinstance(s, dict)] if isinstance(servers, list) else []

        self.cancelled = asyncio.Event()
        self._ids = itertools.count(1)
        self._waiting: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._send_lock = asyncio.Lock()
        self._request_lock = asyncio.Lock()
        self.written: list[str] = []
        self.executed = 0
        self.read_paths: list[str] = []
        self.model_calls = 0

    # ---------------------------------------------------------------- reading
    async def read_loop(self) -> None:
        """Dispatches result frames to the requests waiting for them."""
        try:
            async for frame in self.ws:
                try:
                    message = json.loads(frame)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get("type") == "result":
                    request_id = message.get("id")
                    future = self._waiting.pop(str(request_id), None)
                    if future is not None and not future.done():
                        future.set_result(message)
                elif message.get("type") == "cancel":
                    break
        except ConnectionClosed:
            pass
        finally:
            self.cancelled.set()
            for future in list(self._waiting.values()):
                if not future.done():
                    future.set_exception(Cancelled())
            self._waiting.clear()

    # --------------------------------------------------------------- sending
    async def _send(self, message: dict[str, Any], force: bool = False) -> None:
        if self.cancelled.is_set() and not force:
            raise Cancelled()
        frame = json.dumps(message, ensure_ascii=False)
        if len(frame.encode()) > MAX_FRAME:
            raise TaskError("frame exceeds the 16 MiB protocol limit")
        try:
            async with self._send_lock:
                await self.ws.send(frame)
        except ConnectionClosed:
            self.cancelled.set()
            raise Cancelled() from None

    async def request(self, kind: str, **fields: Any) -> dict[str, Any]:
        if self.cancelled.is_set():
            raise Cancelled()
        request_id = str(next(self._ids))
        message = {"type": kind, "id": request_id, **{k: v for k, v in fields.items() if v is not None}}
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        async with self._request_lock:
            self._waiting[request_id] = future
            try:
                await self._send(message)
                return await future
            finally:
                self._waiting.pop(request_id, None)

    # -------------------------------------------------------------- requests
    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        timeout = min(_seconds(timeout_sec), self.exec_timeout_cap)
        result = await self.request("exec", command=_text("command", command), timeout_sec=timeout)
        if result.get("ok") is False:
            raise TaskError(str(result.get("error") or "exec failed"))
        self.executed += 1
        output = str(result.get("output") or "")
        limit = max(1000, min(self.max_output_bytes, 40_000))
        if len(output) > limit:
            output = output[: limit // 2] + "\n... [output truncated] ...\n" + output[-limit // 2:]
        return {
            "exit_code": result.get("exit_code"),
            "output": output,
            "truncated": bool(result.get("truncated")),
            "timed_out": bool(result.get("timed_out")),
        }

    async def read_bytes(self, path: str) -> dict[str, Any]:
        result = await self.request("read_file", path=_text("path", path))
        if result.get("ok") is False:
            raise TaskError(str(result.get("error") or f"cannot read {path}"))
        data = base64.b64decode(result.get("content_b64") or "")
        self.read_paths.append(path)
        return {"data": data, "size": result.get("size", len(data)), "truncated": bool(result.get("truncated"))}

    async def read_text(self, path: str, max_bytes: int = 2_000_000) -> str:
        result = await self.read_bytes(path)
        if result["size"] > max_bytes:
            raise TaskError(f"{path} is {result['size']} bytes, over the {max_bytes} the harness reads as text")
        return result["data"].decode("utf-8", errors="replace")

    async def write_bytes(self, path: str, data: bytes, append: bool = False) -> int:
        if not isinstance(data, (bytes, bytearray)):
            raise TaskError("write_file needs bytes")
        if len(data) <= MAX_WRITE_BYTES:
            result = await self.request(
                "write_file",
                path=_text("path", path),
                content_b64=base64.b64encode(bytes(data)).decode("ascii"),
                append=bool(append),
            )
            if result.get("ok") is False:
                raise TaskError(str(result.get("error") or f"cannot write {path}"))
            self._remember(path)
            return int(result.get("size") or len(data))
        total = 0
        for offset in range(0, len(data), MAX_WRITE_BYTES):
            chunk = data[offset: offset + MAX_WRITE_BYTES]
            result = await self.request(
                "write_file",
                path=_text("path", path),
                content_b64=base64.b64encode(chunk).decode("ascii"),
                append=bool(append) or offset > 0,
            )
            if result.get("ok") is False:
                raise TaskError(str(result.get("error") or f"cannot write {path}"))
            total += len(chunk)
        self._remember(path)
        return total

    async def write_text(self, path: str, text: str, append: bool = False) -> int:
        return await self.write_bytes(path, text.encode("utf-8"), append=append)

    async def http(self, method: str, url: str, headers: dict[str, str] | None = None,
                   body: bytes | None = None, timeout_sec: int = 120) -> dict[str, Any]:
        result = await self.request(
            "http",
            method=method.upper(),
            url=_text("url", url),
            headers=headers or {},
            body_b64=base64.b64encode(body).decode("ascii") if body else None,
            timeout_sec=_seconds(timeout_sec),
        )
        if result.get("ok") is False:
            raise TaskError(str(result.get("error") or "http request failed"))
        return {
            "status": result.get("status"),
            "headers": result.get("headers") or {},
            "body": base64.b64decode(result.get("body_b64") or ""),
            "truncated": bool(result.get("truncated")),
        }

    # ---------------------------------------------------------- one-way sends
    async def log(self, text: str) -> None:
        await self._send({"type": "log", "text": str(text)[:8000]})

    async def usage(self, model: str, input_tokens: int, output_tokens: int,
                    cache_read_tokens: int = 0) -> None:
        self.model_calls += 1
        await self._send({
            "type": "usage",
            "model": model,
            "input_tokens": max(0, int(input_tokens)),
            "output_tokens": max(0, int(output_tokens)),
            "cache_read_tokens": max(0, int(cache_read_tokens)),
        })

    async def done(self, final_message: str) -> None:
        # force: a cancelled task still ends with `done` (docs/protocol.md §3)
        await self._send({"type": "done", "final_message": str(final_message)[:100_000]}, force=True)

    async def error(self, message: str) -> None:
        await self._send({"type": "error", "message": str(message)[:4000]}, force=True)

    # ------------------------------------------------------------------ misc
    def _remember(self, path: str) -> None:
        if path not in self.written:
            self.written.append(path)

    def time_left(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def partial_final_message(self) -> str:
        files = ", ".join(self.written) if self.written else "none"
        return (
            "Task ended before the agent finished (cancelled or out of time). "
            f"Files written so far: {files}. Tool calls: {self.executed}; model calls: {self.model_calls}."
        )
