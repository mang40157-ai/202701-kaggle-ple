#!/usr/bin/env python3
"""Local pilot: the entry's own harness, six tasks, the local $0 model.

Why this exists: the public dev set (`google/physical-engineerings-last-exam`) is a
gated Hugging Face dataset — its task folders answer `401` to anyone without a signed-in
account that accepted its terms, so `eval/run.py` cannot start before that one-time step.
This runner measures the same things the pilot was planned to measure (wall time, model
calls, tokens, completion, failure type) on six self-contained tasks written to the dev
set's disciplines, with the harness running exactly as `serve.py` runs it and the model
answering through the same OpenAI-compatible proxy the kit uses.

It is NOT the dev set: files land in `pilot/results/<timestamp>/`, never in `artifacts/`,
and the numbers are not comparable to the leaderboard's score. Two of the six tasks hold
their data in an MCP server, so the MCP client (ple_agent/mcp.py) is exercised with the
real model, not only with the scripted one in `tests/`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

ENTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENTRY))

import harness  # noqa: E402


# --------------------------------------------------------------- evaluator side
class PilotEvaluator:
    """The serve protocol's exec/read_file/write_file/http against a temp directory."""

    def __init__(self, root: Path):
        self.root = root
        self.requests = 0
        self.kinds: dict[str, int] = {}
        self.errors: list[str] = []

    def path(self, path: str) -> Path:
        if path.startswith("/app"):
            relative = path[len("/app"):].lstrip("/")
            return self.root / relative if relative else self.root
        return self.root / path.lstrip("/")

    async def exec(self, command: str, timeout_sec: int = 120, cwd: str = "/app") -> dict:
        self.requests += 1
        self.kinds["exec"] = self.kinds.get("exec", 0) + 1
        workdir = self.path(cwd or "/app")
        workdir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            done = await asyncio.to_thread(
                subprocess.run, ["bash", "-lc", command], cwd=str(workdir),
                capture_output=True, text=True, timeout=max(1, timeout_sec),
            )
        except subprocess.TimeoutExpired as exc:
            return {"exit_code": 124, "output": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    "truncated": False, "timed_out": True}
        output = (done.stdout or "") + (done.stderr or "")
        return {"exit_code": done.returncode, "output": output, "truncated": False,
                "timed_out": False, "_sec": time.monotonic() - started}

    async def read_file(self, path: str) -> dict:
        self.requests += 1
        self.kinds["read_file"] = self.kinds.get("read_file", 0) + 1
        target = self.path(path)
        if not target.is_file():
            return {"ok": False, "error": f"no such file: {path}"}
        data = target.read_bytes()
        return {"ok": True, "content_b64": base64.b64encode(data).decode(), "size": len(data)}

    async def write_file(self, path: str, content: bytes, append: bool) -> dict:
        self.requests += 1
        self.kinds["write_file"] = self.kinds.get("write_file", 0) + 1
        target = self.path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab" if append else "wb") as handle:
            handle.write(content)
        return {"ok": True, "size": len(content)}

    async def http(self, method: str, url: str, headers: dict, body: bytes, timeout_sec: int) -> dict:
        self.requests += 1
        self.kinds["http"] = self.kinds.get("http", 0) + 1
        return await asyncio.to_thread(self._http, method, url, headers, body, timeout_sec)

    @staticmethod
    def _http(method, url, headers, body, timeout_sec):
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=max(1, timeout_sec)) as response:
                return {"status": response.status, "headers": dict(response.headers),
                        "body": response.read(), "truncated": False}
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, "headers": dict(exc.headers), "body": exc.read(),
                    "truncated": False}
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"could not connect to {url}: {exc}") from None


class PilotSession:
    """The subset of ple_agent.protocol.Session the harness uses."""

    def __init__(self, evaluator: PilotEvaluator, task: dict):
        self.evaluator = evaluator
        self.session_id = task["id"]
        self.instruction = task["instruction"]
        self.workdir = "/app"
        limits = {"agent_timeout_sec": task.get("timeout_sec", 900), "exec_timeout_sec": 300,
                  "max_output_bytes": 100000, "max_write_bytes": 10000000}
        self.limits = limits
        self.mcp_servers = task.get("mcp_servers", [])
        self.deadline = time.monotonic() + float(limits["agent_timeout_sec"])
        self.written: list[str] = []
        self.executed = 0
        self.read_paths: list[str] = []
        self.model_calls = 0
        self.logs: list[str] = []
        self.usage_records: list[dict] = []

    async def log(self, text: str) -> None:
        self.logs.append(str(text))

    async def usage(self, model: str, input_tokens: int, output_tokens: int,
                    cache_read_tokens: int = 0) -> None:
        self.model_calls += 1
        self.usage_records.append({"model": model, "in": int(input_tokens), "out": int(output_tokens)})

    async def exec(self, command: str, timeout_sec: int = 120) -> dict:
        self.executed += 1
        result = await self.evaluator.exec(command, timeout_sec=min(timeout_sec, 300))
        result.pop("_sec", None)
        return result

    async def read_bytes(self, path: str) -> dict:
        result = await self.evaluator.read_file(path)
        if result.get("ok") is False:
            raise RuntimeError(result.get("error") or f"cannot read {path}")
        data = base64.b64decode(result.get("content_b64") or "")
        self.read_paths.append(path)
        return {"data": data, "size": len(data), "truncated": False}

    async def read_text(self, path: str, max_bytes: int = 2_000_000) -> str:
        result = await self.read_bytes(path)
        if result["size"] > max_bytes:
            raise RuntimeError(f"{path} is larger than {max_bytes} bytes")
        return result["data"].decode("utf-8", errors="replace")

    async def write_bytes(self, path: str, data: bytes, append: bool = False) -> int:
        result = await self.evaluator.write_file(path, data, append)
        if path not in self.written:
            self.written.append(path)
        return int(result.get("size") or len(data))

    async def write_text(self, path: str, text: str, append: bool = False) -> int:
        return await self.write_bytes(path, text.encode(), append=append)

    async def http(self, method: str, url: str, headers=None, body: bytes | None = None,
                   timeout_sec: int = 120) -> dict:
        try:
            return await self.evaluator.http(method, url, headers or {}, body or b"",
                                             min(timeout_sec, 120))
        except RuntimeError as exc:
            from ple_agent.protocol import TaskError
            raise TaskError(str(exc)) from None

    def time_left(self):
        return self.deadline - time.monotonic()

    def partial_final_message(self) -> str:
        return f"stopped: files written {self.written}; tool calls {self.executed}"


# ----------------------------------------------------------------- task MCP data
class StubMcp:
    """A project-data MCP server: one or more read-only tools over a dict."""

    def __init__(self, tools: dict[str, dict], name: str = "apps"):
        self.name = name
        self.tools = tools
        self.calls: list[str] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                batch = body if isinstance(body, list) else [body]
                answers = [stub.answer(message) for message in batch if "id" in message]
                if not answers:
                    return self.reply(202, b"")
                data = answers if isinstance(body, list) else answers[0]
                self.reply(200, b"event: message\ndata: " + json.dumps(data).encode() + b"\n\n")

            def do_GET(self):
                self.reply(405, b"")

            def reply(self, code, body):
                self.send_response(code)
                self.send_header("Content-Type", "text/event-stream" if body else "application/json")
                self.send_header("Mcp-Session-Id", "pilot-session")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp/"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def answer(self, message):
        method = message.get("method")
        params = message.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": self.name, "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [
                {"name": name, "description": spec["description"],
                 "inputSchema": {"type": "object", "properties": {
                     key: {"type": "string"} for key in spec.get("arguments", {})}}}
                for name, spec in self.tools.items()
            ]}
        elif method == "tools/call":
            name = params.get("name")
            spec = self.tools.get(name)
            if spec is None:
                return {"jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32602, "message": f"unknown tool: {name}"}}
            self.calls.append(name)
            arguments = params.get("arguments") or {}
            data = spec["data"](arguments)
            result = {"content": [{"type": "text",
                                   "text": json.dumps(data, ensure_ascii=False, indent=1)}],
                      "isError": False}
        else:
            return {"jsonrpc": "2.0", "id": message["id"],
                    "error": {"code": -32601, "message": "unknown"}}
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# -------------------------------------------------------------------- the tasks
def _chiller_data(arguments):
    return {"chillers": [{"id": "CH-1", "capacity_tr": 500, "status": "available"},
                         {"id": "CH-2", "capacity_tr": 500, "status": "available"},
                         {"id": "CH-3", "capacity_tr": 250, "status": "available"}],
            "peak_load_tr": 950}


def _feeder_data(arguments):
    feeder = (arguments or {}).get("feeder") or "F-12"
    return {"feeder": feeder, "voltage_kv": 4.16, "ampacity_a": 600,
            "requested_mva": 4.5}


TASKS: list[dict] = [
    {
        "id": "pilot-wind-diaphragm",
        "domain": "structural",
        "timeout_sec": 900,
        "instruction": (
            "A single-storey data hall is 120 ft long by 80 ft deep, with a roof 24 ft above "
            "grade. The design wind pressure on the long wall is 20 psf, applied uniformly. "
            "The roof diaphragm spans between three shear wall lines, at 0 ft, 40 ft and 80 ft "
            "measured along the 120 ft direction, so their tributary widths are 20 ft, 40 ft and "
            "20 ft. The diaphragm depth is 80 ft.\n\n"
            "Compute (1) the total lateral force (kip), (2) the roof diaphragm unit shear (plf), "
            "and (3) the force collected by each shear wall line (kip).\n\n"
            "Write /app/shear.json with keys `total_shear_kip`, `diaphragm_shear_plf` and "
            "`wall_line_kip` (a list of three numbers, in the order 0 ft, 40 ft, 80 ft). Show the "
            "arithmetic in /app/shear.md, and verify every number with the calculate tool."
        ),
        "files": {},
        "deliverables": ["/app/shear.json"],
        "check": lambda root: _check_json(root / "shear.json", {
            "total_shear_kip": 28.8, "diaphragm_shear_plf": 360.0,
            "wall_line_kip": [9.6, 19.2, 9.6],
        }, tolerance=0.02),
    },
    {
        "id": "pilot-footing-settlement",
        "domain": "civil",
        "timeout_sec": 900,
        "instruction": (
            "A 30 ft by 40 ft building pad carries a spread footing group that loads a 4.5 m thick "
            "normally consolidated clay layer. At mid-depth the effective overburden is 75 kPa and "
            "the footing group adds 35 kPa. The clay has an initial void ratio e0 = 0.9 and a "
            "compression index Cc = 0.28; the secondary compression and the sand layers below are "
            "negligible for this check. The project's allowable long-term settlement is 25 mm.\n\n"
            "Compute the primary consolidation settlement (mm) with "
            "S = Cc*H/(1+e0)*log10((s0+ds)/s0) and decide whether it is within the allowable.\n\n"
            "Write /app/settlement.json with keys `settlement_mm`, `allowable_mm` and `passes` "
            "(true or false), and /app/settlement.md with the calculation and a one-paragraph "
            "engineering conclusion."
        ),
        "files": {},
        "deliverables": ["/app/settlement.json"],
        "check": lambda root: _check_json(root / "settlement.json", {
            "settlement_mm": 110.3, "allowable_mm": 25, "passes": False,
        }, tolerance=0.02, exact_keys=("passes",)),
    },
    {
        "id": "pilot-cable-sizing",
        "domain": "electrical",
        "timeout_sec": 900,
        "instruction": (
            "Size the feeder conductor for one 480 V, three-phase, 200 A non-continuous load on a "
            "150 ft run in steel conduit, with three current-carrying conductors at 30 C ambient "
            "and 75 C terminals. The project allows a maximum voltage drop of 3 percent.\n\n"
            "Use the tables in /app/design_basis.md. Choose the smallest copper conductor that "
            "meets BOTH the ampacity and the voltage-drop limit, and keep the smallest that meets "
            "them even when a larger one also would.\n\n"
            "Write /app/cable.json with keys `size`, `ampacity_a`, `voltage_drop_v` and "
            "`voltage_drop_percent`, and /app/cable.md showing both checks."
        ),
        "files": {
            "design_basis.md": """# Feeder design basis (project)

Voltage: 480 V, three-phase. Voltage drop (three-phase) = sqrt(3) * I * R * L, with
L in thousands of feet and R in ohm per 1000 ft. Allowable drop: 3 percent.

| Conductor (copper, THHN, 75 C) | Ampacity in conduit, 3 ccc, 30 C | R (ohm/1000 ft) |
|---|---|---|
| 2/0 AWG | 175 A | 0.0967 |
| 3/0 AWG | 200 A | 0.0766 |
| 4/0 AWG | 230 A | 0.0608 |

Ampacity is taken from the table as-is (no further correction for 30 C ambient).
""",
        },
        "deliverables": ["/app/cable.json"],
        "check": lambda root: _check_json(root / "cable.json", {
            "size": "3/0 AWG", "ampacity_a": 200, "voltage_drop_v": 3.98,
            "voltage_drop_percent": 0.83,
        }, tolerance=0.03, exact_keys=("size",)),
    },
    {
        "id": "pilot-heat-rejection-lcc",
        "domain": "mechanical",
        "timeout_sec": 900,
        "instruction": (
            "A federal campus must replace its condenser-water heat rejection. Compare two cooling "
            "towers over a 20-year study period and recommend the lower life-cycle cost.\n\n"
            "Use /app/economics.md for the rates. Both towers serve the same duty; the only "
            "differences are first cost, annual energy, annual makeup water, annual maintenance, "
            "and Tower A's fan replacement in year 12.\n\n"
            "Write /app/lcc.json with keys `recommended_tower` (\"A\" or \"B\"), `lcc_a_usd` and "
            "`lcc_b_usd`, and /app/lcc.md with the present-value arithmetic and the recommendation."
        ),
        "files": {
            "economics.md": """# Study basis

- Electricity: 0.11 USD/kWh, constant.
- Makeup water: 3.10 USD per m3, constant.
- Discount rate: 5 percent per year; all annual costs are end-of-year.
- Present value of 20 equal annual payments at 5 percent: 12.4622.
- Present value of a single cost in year 12 at 5 percent: 0.5568.

| Item | Tower A | Tower B |
|---|---|---|
| First cost (USD) | 420,000 | 560,000 |
| Annual energy (kWh) | 780,000 | 610,000 |
| Annual makeup water (m3) | 14,000 | 21,000 |
| Annual maintenance (USD) | 9,000 | 7,500 |
| Year-12 cost (USD) | 90,000 fan replacement | none |
""",
        },
        "deliverables": ["/app/lcc.json"],
        "check": lambda root: _check_json(root / "lcc.json", {
            "recommended_tower": "A", "lcc_a_usd": 2192390, "lcc_b_usd": 2300970,
        }, tolerance=0.02, exact_keys=("recommended_tower",)),
    },
    {
        "id": "pilot-chiller-redundancy",
        "domain": "mechanical",
        "timeout_sec": 900,
        "mcp": {"chiller_plant_data": {
            "description": "Returns the chiller list (id, capacity_tr, status) and the plant peak load in tons.",
            "arguments": {},
            "data": _chiller_data,
        }},
        "instruction": (
            "The task's MCP server `apps` holds the chiller plant data in the tool "
            "`chiller_plant_data`: the chillers with their capacities and the plant peak load in "
            "tons. Read the data with that tool (do not guess it), then decide whether the plant "
            "meets N+1 redundancy at peak load, where N+1 means the plant still meets the peak "
            "load with the largest single chiller out of service.\n\n"
            "Write /app/redundancy.json with keys `peak_load_tr`, `largest_chiller_tr`, "
            "`capacity_with_largest_out_tr`, `meets_n_plus_1` (true or false) and "
            "`shortfall_tr`, and /app/redundancy.md explaining the check."
        ),
        "files": {},
        "deliverables": ["/app/redundancy.json"],
        "check": lambda root: _check_json(root / "redundancy.json", {
            "peak_load_tr": 950, "largest_chiller_tr": 500,
            "capacity_with_largest_out_tr": 750, "meets_n_plus_1": False, "shortfall_tr": 200,
        }, tolerance=0.01, exact_keys=("meets_n_plus_1",)),
    },
    {
        "id": "pilot-feeder-capacity",
        "domain": "electrical",
        "timeout_sec": 900,
        "mcp": {"feeder_capacity": {
            "description": "Returns a feeder's voltage (kV), ampacity (A) and the requested load (MVA).",
            "arguments": {"feeder": "feeder id, default F-12"},
            "data": _feeder_data,
        }},
        "instruction": (
            "A community solar developer asks whether feeder F-12 can take a 4.5 MVA backfeed. The "
            "task's MCP server `apps` holds the feeder data in the tool `feeder_capacity`: call it "
            "with the feeder id and use the voltage and ampacity it returns (three-phase available "
            "capacity in MVA = sqrt(3) * kV * A / 1000).\n\n"
            "Write /app/capacity.json with keys `feeder`, `voltage_kv`, `ampacity_a`, "
            "`available_mva`, `requested_mva`, `can_take_backfeed` (true or false) and "
            "`shortfall_mva`, and /app/capacity.md with the calculation and the reply you would "
            "send the developer."
        ),
        "files": {},
        "deliverables": ["/app/capacity.json"],
        "check": lambda root: _check_json(root / "capacity.json", {
            "feeder": "F-12", "voltage_kv": 4.16, "ampacity_a": 600, "available_mva": 4.323,
            "requested_mva": 4.5, "can_take_backfeed": False, "shortfall_mva": 0.177,
        }, tolerance=0.02, exact_keys=("feeder", "can_take_backfeed")),
    },
]


def _check_json(path: Path, expected: dict, tolerance: float = 0.02,
                exact_keys: tuple[str, ...] = ()) -> dict:
    if not path.is_file():
        return {"score": 0.0, "missing": str(path.name)}
    try:
        got = json.loads(path.read_text())
    except ValueError as exc:
        return {"score": 0.0, "error": f"not JSON: {exc}"}
    if not isinstance(got, dict):
        return {"score": 0.0, "error": "not a JSON object"}
    results = {}
    passed = 0
    for key, want in expected.items():
        have = got.get(key)
        if key in exact_keys:
            ok = str(have).strip().lower() == str(want).strip().lower()
        else:
            ok = _numbers_close(have, want, tolerance)
        results[key] = {"want": want, "got": have, "ok": ok}
        passed += 1 if ok else 0
    return {"score": round(passed / max(1, len(expected)), 2), "fields": results}


def _numbers_close(have, want, tolerance: float) -> bool:
    if isinstance(want, list):
        if not isinstance(have, list) or len(have) != len(want):
            return False
        return all(_numbers_close(h, w, tolerance) for h, w in zip(have, want))
    try:
        h, w = float(have), float(want)
    except (TypeError, ValueError):
        return False
    if w == 0:
        return abs(h) < 1e-9
    return abs(h - w) <= abs(w) * tolerance + 1e-9


# ------------------------------------------------------------------------ runner
async def run_task(task: dict, args) -> dict:
    import tempfile

    os.environ["MODEL_NAME"] = args.model
    os.environ["OPENAI_BASE_URL"] = args.base_url
    os.environ["OPENAI_API_KEY"] = args.api_key
    os.environ.setdefault("PLE_MAX_MODEL_CALLS", str(args.max_calls))
    os.environ.setdefault("PLE_MAX_REFLECTIONS", str(args.reflections))

    stub = None
    mcp_servers = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, content in task.get("files", {}).items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(content)
        if task.get("mcp"):
            stub = StubMcp(task["mcp"])
            mcp_servers = [{"name": "apps", "url": stub.url, "transport": "streamable-http"}]
        evaluator = PilotEvaluator(root)
        session = PilotSession(evaluator, {**task, "mcp_servers": mcp_servers})
        started = time.monotonic()
        error = ""
        try:
            final_message = await harness.solve(session)
        except Exception as exc:  # a pilot must still record what happened
            final_message = ""
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        wall = time.monotonic() - started
        check = task["check"](root)
        files = {}
        for path in session.written:
            target = evaluator.path(path)
            if target.is_file():
                files[path] = target.read_text(errors="replace")[:4000]
        record = {
            "id": task["id"], "domain": task["domain"], "wall_sec": round(wall),
            "model_calls": session.model_calls,
            "input_tokens": sum(u["in"] for u in session.usage_records),
            "output_tokens": sum(u["out"] for u in session.usage_records),
            "tool_calls": session.executed, "requests": evaluator.kinds,
            "files": sorted(session.written), "score": check.get("score"),
            "check": check, "error": error,
            "final_message": (final_message or "")[:1500],
            "mcp_calls": stub.calls if stub else [],
        }
        if stub:
            stub.close()
        return record


async def main_async(args) -> int:
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d-%H%M")
    out = Path(args.out or (ENTRY / "pilot" / "results" / stamp))
    out.mkdir(parents=True, exist_ok=True)
    tasks = TASKS if not args.tasks else [t for t in TASKS if t["id"] in set(args.tasks.split(","))]
    records = []
    print(f"pilot: {len(tasks)} task(s) -> {out} (model {args.model} at {args.base_url})", flush=True)
    for task in tasks:
        print(f"[start] {task['id']}", flush=True)
        record = await run_task(task, args)
        records.append(record)
        (out / f"{task['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        print(f"[done ] {task['id']}: score {record['score']} wall {record['wall_sec']}s "
              f"calls {record['model_calls']} tok {record['input_tokens']}/{record['output_tokens']} "
              f"err {record['error'][:80]}", flush=True)
    summary = {
        "model": args.model, "base_url": args.base_url, "at": stamp,
        "tasks": len(records),
        "mean_score": round(statistics.mean([r["score"] or 0 for r in records]), 3) if records else 0,
        "completed": sum(1 for r in records if r["score"] == 1.0),
        "wall_sec_total": sum(r["wall_sec"] for r in records),
        "input_tokens_total": sum(r["input_tokens"] for r in records),
        "output_tokens_total": sum(r["output_tokens"] for r in records),
        "records": [{k: r[k] for k in ("id", "domain", "score", "wall_sec", "model_calls",
                                       "input_tokens", "output_tokens", "error")} for r in records],
    }
    (out / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1"),
                        help="OpenAI-compatible base URL; a bare host:port is accepted")
    parser.add_argument("--model", default="gemma-4-26b")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--proxy-config", default="",
                        help="the kit's proxy env file; its MODEL_PROXY_KEY is used as the API key, "
                             "so no secret is written on a command line")
    parser.add_argument("--tasks", default="", help="comma-separated task ids (default: all six)")
    parser.add_argument("--out", default="")
    parser.add_argument("--max-calls", type=int, default=30)
    parser.add_argument("--reflections", type=int, default=2)
    args = parser.parse_args()
    if args.proxy_config:
        for line in Path(args.proxy_config).read_text(encoding="utf-8", errors="replace").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "MODEL_PROXY_KEY" and value.strip():
                args.api_key = value.strip().strip("'\"")
                break
        else:
            print(f"no MODEL_PROXY_KEY in {args.proxy_config}", file=sys.stderr)
            return 2
    if "://" not in args.base_url:
        args.base_url = "http://" + args.base_url
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
