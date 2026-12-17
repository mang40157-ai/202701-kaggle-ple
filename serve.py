#!/usr/bin/env python3
"""WebSocket entry point for the PLE harness (serve protocol version 1).

The evaluator starts this file through `submission.yaml`'s `serve` command and
connects one client per task. The server binds `0.0.0.0:$PORT` immediately and
accepts connections for as long as the container lives; each connection is one
task, handled by `harness.solve`.

A task always ends with a `done` frame, including when the evaluator cancels
it: the partial deliverables are graded, so the harness never leaves the run
without a final message.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from harness import solve
from ple_agent.protocol import Cancelled, Session

MAX_FRAME = 16 << 20
FIRST_MESSAGE_TIMEOUT_SEC = 300


def _log(message: str) -> None:
    print(f"serve: {message}", file=sys.stderr, flush=True)


async def handle(ws) -> None:
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=FIRST_MESSAGE_TIMEOUT_SEC)
    except (asyncio.TimeoutError, ConnectionClosed):
        return
    try:
        task = json.loads(raw)
        if not isinstance(task, dict) or task.get("type") != "task":
            raise ValueError("the first frame is not a task message")
    except ValueError as exc:
        _log(f"rejected the first frame: {exc}")
        try:
            await ws.send(json.dumps({"type": "error", "message": f"harness expected a task message: {exc}"}))
        except ConnectionClosed:
            pass
        return

    session = Session(ws, task)
    _log(f"task {session.session_id or '(no id)'}: workdir={session.workdir} "
         f"budget={session.time_left()}s mcp={len(session.mcp_servers)}")

    reader = asyncio.create_task(session.read_loop())
    runner = asyncio.create_task(solve(session))
    cancel_watch = asyncio.create_task(session.cancelled.wait())
    final_message = ""
    try:
        await asyncio.wait({runner, cancel_watch}, return_when=asyncio.FIRST_COMPLETED)
        if runner.done():
            final_message = runner.result()
        else:
            _log(f"task {session.session_id}: cancelled by the evaluator; finishing with what exists")
            runner.cancel()
            try:
                await runner
            except (asyncio.CancelledError, Exception):
                pass
            final_message = session.partial_final_message()
    except Exception as exc:  # never leave the task without a final message
        _log(f"task {session.session_id}: harness error {type(exc).__name__}: {exc}")
        final_message = session.partial_final_message() + f"\nHarness error: {type(exc).__name__}: {exc}"
    finally:
        cancel_watch.cancel()
        reader.cancel()

    try:
        await session.done(final_message or "Task finished without a written summary.")
    except (Cancelled, ConnectionClosed):
        pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


async def main() -> int:
    port = int(os.environ.get("PORT") or 8080)
    stop = asyncio.Future()

    def _stop(*_args):
        if not stop.done():
            stop.set_result(None)

    loop = asyncio.get_running_loop()
    for signame in ("SIGTERM", "SIGINT"):
        try:
            loop.add_signal_handler(getattr(signal, signame), _stop)
        except (AttributeError, NotImplementedError, RuntimeError):
            pass

    async with serve(
        handle,
        "0.0.0.0",
        port,
        ping_interval=None,
        max_size=MAX_FRAME,
        max_queue=16,
        close_timeout=10,
    ):
        _log(f"listening on 0.0.0.0:{port} (model={os.environ.get('MODEL_API', 'unset')})")
        await stop
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(0)
