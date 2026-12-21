"""The task loop: deterministic first, model second, reflection at most twice.

One task runs as:

1. survey      - list what the container holds (no model call);
2. MCP         - if the task gave `mcp_servers`, initialize them and read their
                 tool catalogs (no model call; a down server only logs);
3. structure   - `parse_input` on the instruction, so quantities, constraint
                 sentences, citations and deliverable paths are explicit;
4. work loop   - the model plans and calls tools; every number it reports is
                 meant to come from `calculate` or `convert_units`, not from
                 mental arithmetic; an MCP answer comes from the task's own
                 server through `mcp_call` or that tool's own name;
5. verify      - `check_constraints` scans the draft answer for wrong unit
                 equalities, contradicted clauses and open force/moment sums;
6. reflection  - up to two rounds feeding only the violations back; the loop
                 stops early when a round changes nothing, when the call budget
                 is spent, or when the task's time is nearly up;
7. finish      - make sure the deliverables exist, then send `done` with the
                 final message the grader reads.
"""

from __future__ import annotations

import json
import os
import shlex
import time

from ple_agent import constraints as constraints_module
from ple_agent import parse as parse_module
from ple_agent.mcp import McpClient
from ple_agent.model import ModelClient, ModelError, dump_tool_arguments
from ple_agent.protocol import Cancelled, TaskError
from ple_agent.tools import ToolRunner, env_int, to_json

MAX_MODEL_CALLS = env_int("PLE_MAX_MODEL_CALLS", 40)
MAX_REFLECTIONS = env_int("PLE_MAX_REFLECTIONS", 2)
TIME_RESERVE_SEC = env_int("PLE_TIME_RESERVE_SEC", 150)
MAX_TOOL_ROUNDS_PER_CALL = 8
# 2026-12-21 밤샘 1차 분석(0점 2과제: 30콜을 탐색에 다 쓰고 파일 0개): 과제 벽시계 상한과
# 강제 write 안내. TASK_TIME_CAP_SEC=0이면 끔. 상한 600초 전부터는 미작성 딜리버러블이
# 있으면 write_file을 먼저 쓰라고 user 메시지로 요구한다(도구를 막지는 않는다).
TASK_TIME_CAP_SEC = env_int("PLE_TASK_TIME_CAP_SEC", 0)
FORCE_WRITE_CALLS_LEFT = env_int("PLE_FORCE_WRITE_CALLS_LEFT", 6)
FORCE_WRITE_TIME_LEFT = env_int("PLE_FORCE_WRITE_TIME_LEFT", 600)
ENSURE_EXTRA_CALLS = env_int("PLE_ENSURE_EXTRA_CALLS", 3)

SYSTEM_PROMPT = """You are an engineering agent solving one long-horizon task from a benchmark of \
structural, civil, electrical and mechanical engineering problems. You work inside the task's own \
container through the tools you are given. There is no web access and no external API: only the \
task's files, its MCP servers and your own reasoning.

How to work:
- Read the task and the provided files before computing anything. `parse_input` gives you the \
quantities, units, constraints, citations and deliverable paths it found.
- If the task lists MCP servers, their tools hold the project's data (documents, spreadsheets, \
email, CAD). Call the tool the task names, or `mcp_list_tools` to find it and `mcp_call` to run it. \
A value a tool returns is the task's answer: copy it exactly, do not retype or reformat it.
- Plan briefly, then work step by step. Use `exec` to inspect and convert files; for binary \
files (.xlsx, .xls, .pdf, .docx, .zip) use python3 inside `exec` (openpyxl, pandas, pypdf or \
zipfile) and print only what you need, because `read_file` reads text only and refuses binary \
content. Use `read_file` for plain-text inputs and `write_file` for deliverables.
- Never do engineering arithmetic in your head. Every number you report must come from \
`calculate`, and every unit change from `convert_units`. If a tool refuses, fix the input; do not \
adopt an unverified value.
- Cite only what you verified with `lookup_reference` against the provided material. If a value is \
not in the material, say it is unconfirmed instead of inventing a clause, a table value or a page.
- Check force and moment closure and the sign convention before you finalize: pass the sums to \
`check_constraints` with `equilibrium`.
- Write every deliverable as a real file at the path the task names, in a format the grader can \
read (plain text, CSV, JSON, YAML, DOCX, XLSX, PPTX, PDF). Relative paths resolve against the \
task workdir.
- Do not repeat a listing, a search or a command you already ran: reuse what the earlier result showed. \
If a tool result says it was truncated, narrow the next call (grep, head, a specific path) instead of \
re-running it whole.
- Finish with a short summary: what you produced, where each file is, which values you verified, \
and what remains uncertain. The grader reads that summary together with your files.

Do not hard-code answers and do not read your own artifacts: the entry is re-run and re-graded \
from scratch.
- Keep chat replies short (a few sentences). Never paste a deliverable into the chat: call \
`write_file` with its content. A reply that reaches the output limit is cut off; continue by \
calling tools, not by restating yourself."""


def _user_prompt(session, survey: dict, parsed: dict, mcp: McpClient | None = None) -> str:
    limits = session.limits or {}
    budget = limits.get("agent_timeout_sec")
    budget_text = f"{int(budget)} seconds of task time" if isinstance(budget, (int, float)) else "no fixed limit"
    mcp_text = mcp.catalog_text() if mcp is not None else "none"
    return (
        f"Task instruction:\n{session.instruction.strip()}\n\n"
        f"Workdir: {session.workdir}\n"
        f"Time budget: {budget_text}\n"
        f"MCP servers and their tools:\n{mcp_text}\n\n"
        f"Initial listing:\n{survey['listing']}\n\n"
        f"Structured reading of the instruction (deterministic):\n"
        f"{json.dumps({k: parsed[k] for k in ('quantities', 'unrecognized_units', 'constraints', 'citations', 'deliverables', 'missing')}, ensure_ascii=False)[:6000]}\n\n"
        "Start by inspecting the files the task provides, then plan and execute. "
        "Write the deliverables to their paths before you finish."
    )


async def solve(session, model: ModelClient | None = None) -> str:
    """Runs one task and returns the final message to send with `done`."""
    client = model or ModelClient(session)
    mcp = await _start_mcp(session)
    tools = ToolRunner(session, mcp=mcp)
    started_at = time.monotonic()
    await session.log(f"harness start: session={session.session_id or 'unknown'} workdir={session.workdir}")

    survey = await tools.survey()
    parsed = parse_module.parse_input(session.instruction)
    tools.default_paths = _document_candidates(survey["files"], parsed["deliverables"])

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_prompt(session, survey, parsed, mcp)},
    ]

    model_calls = 0
    reflections = 0
    capped_rounds = 0
    last_violation_signature = ""
    previous_verdict: dict | None = None
    draft = ""
    stop_reason = "budget"
    last_error = ""
    last_write_nudge = -99

    while model_calls < MAX_MODEL_CALLS:
        if _out_of_time(session) or _past_task_cap(started_at):
            stop_reason = "time"
            break
        if (_should_nudge_write(parsed, session, model_calls, started_at)
                and model_calls - last_write_nudge >= 3):
            messages.append({"role": "user", "content": _write_nudge(parsed, session, model_calls)})
            last_write_nudge = model_calls
        try:
            reply = await client.chat(messages, tools.schemas())
        except Cancelled:
            raise
        except ModelError as exc:
            last_error = str(exc)
            await session.log(f"model call failed after retries: {exc}")
            stop_reason = "model_error"
            break
        model_calls += 1
        await _report_usage(session, client.model, reply)

        if reply.tool_calls:
            messages.append(reply.as_assistant_message())
            rounds = 0
            for call in reply.tool_calls:
                if rounds >= MAX_TOOL_ROUNDS_PER_CALL:
                    break
                rounds += 1
                arguments, error = dump_tool_arguments(call.arguments)
                if error:
                    result = {"ok": False, "error": "bad_arguments", "message": error}
                else:
                    result = await tools.run(call.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": to_json(result),
                })
            await _refresh_written(session, tools, parsed)
            continue

        draft = (reply.content or "").strip()
        if reply.finish_reason == "length":
            # The reply was cut off by the output cap. One cut-off answer can be a long
            # derivation; two in a row with no tool call means the model is writing prose
            # instead of working (measured on gemma4:26b: 18 capped replies, no tool call).
            capped_rounds += 1
            messages.append({"role": "assistant", "content": draft or "(cut off)"})
            if capped_rounds >= 2:
                guidance = (
                    "Stop writing prose. Your next message must be one tool call and nothing else: "
                    "`calculate` for a number, `convert_units` for a unit change, `write_file` for "
                    "a deliverable. Do not explain the answer in the chat."
                )
            else:
                guidance = (
                    "Your reply hit the output limit and was cut off. Do not repeat it: put the "
                    "content in a file with write_file (append=true if the file is already started) "
                    "and keep the chat reply to a few sentences."
                )
            messages.append({"role": "user", "content": guidance})
            continue
        if not draft:
            messages.append({"role": "user", "content": "Your last message was empty. Either call a tool or write the final answer."})
            continue

        verdict = constraints_module.check_constraints(text=draft)
        blocking = verdict.get("blocking", [])
        signature = constraints_module.violation_signature(verdict)
        if blocking and reflections < MAX_REFLECTIONS and signature != last_violation_signature:
            if previous_verdict is not None and not _improved(previous_verdict, verdict):
                # a round that adds violations, or removes none, is not progress
                stop_reason = "reflection_no_progress"
                break
            reflections += 1
            last_violation_signature = signature
            previous_verdict = verdict
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": _reflection_prompt(verdict)})
            continue

        if blocking:
            stop_reason = "unresolved_violations"
        else:
            stop_reason = "verified"
        break

    if not draft and stop_reason != "model_error":
        draft = await _ask_for_summary(client, messages, session)

    draft = await _ensure_deliverables(client, messages, tools, session, parsed, draft, model_calls)
    return _final_message(session, tools, parsed, draft, stop_reason, reflections, model_calls, last_error,
                         mcp)


async def _start_mcp(session) -> McpClient:
    """Builds the task's MCP client; a server that cannot answer is logged, not fatal."""
    client = McpClient(session, getattr(session, "mcp_servers", []) or [])
    if not client.servers:
        return client
    await client.start()
    tool_count = len(client.tools)
    direct = sum(1 for tool in client.tools if tool.native)
    await session.log(
        f"mcp: {len(client.servers)} server(s), {tool_count} tool(s), {direct} offered directly; "
        f"issues: {len(client.errors) + len(client.notes)}"
    )
    for issue in client.errors + client.notes:
        await session.log(f"mcp: {issue}")
    return client


def _out_of_time(session) -> bool:
    left = session.time_left()
    return left is not None and left < TIME_RESERVE_SEC


def _past_task_cap(started_at: float) -> bool:
    """TRUE when the harness's own wall-clock cap for one task has been reached."""
    return TASK_TIME_CAP_SEC > 0 and (time.monotonic() - started_at) >= TASK_TIME_CAP_SEC


def _missing_deliverables(parsed: dict, session) -> list:
    return [path for path in parsed["deliverables"] if not _is_written(session, path)]


async def _refresh_written(session, tools, parsed: dict) -> None:
    """Remembers deliverables that already exist in the container (e.g. a zip built with exec).

    write_file is not the only way a deliverable is produced: frame-extension-method asks for
    output/submission.zip, which the model builds in python. Without this probe the loop would
    keep demanding write_file for a file that is already on disk.
    """
    for path in parsed.get("deliverables", []):
        if _is_written(session, path):
            continue
        probe = "test -s " + shlex.quote(path) + " && echo __ple_present__ || echo __ple_absent__"
        try:
            result = await tools.run("exec", {"command": probe, "timeout_sec": 30})
        except Exception:
            continue
        if "__ple_present__" in json.dumps(result, ensure_ascii=False):
            try:
                session._remember(path)
            except Exception:
                pass


def _should_nudge_write(parsed: dict, session, model_calls: int, started_at: float) -> bool:
    """Missing deliverables with few calls or few seconds of the task cap left."""
    if not _missing_deliverables(parsed, session):
        return False
    if FORCE_WRITE_CALLS_LEFT > 0 and (MAX_MODEL_CALLS - model_calls) <= FORCE_WRITE_CALLS_LEFT:
        return True
    if (TASK_TIME_CAP_SEC > 0 and FORCE_WRITE_TIME_LEFT > 0
            and (TASK_TIME_CAP_SEC - (time.monotonic() - started_at)) <= FORCE_WRITE_TIME_LEFT):
        return True
    return False


def _write_nudge(parsed: dict, session, model_calls: int) -> str:
    missing = _missing_deliverables(parsed, session)
    return ("Your call budget or task time is nearly used and these named deliverables are still missing: "
            + ", ".join(missing[:5])
            + ". Create them NOW: write_file for text deliverables, and for an archive (.zip) build it with "
              "exec + python3 (zipfile) and leave it at the exact path. Then use any calls left to improve it. "
              "Do not keep exploring.")


def _improved(previous: dict, current: dict) -> bool:
    """True when the new draft has fewer blocking violations and no new kind."""
    before = previous.get("blocking", [])
    after = current.get("blocking", [])
    if len(after) >= len(before):
        return False
    new_kinds = {v.get("kind") for v in after} - {v.get("kind") for v in before}
    return not new_kinds


def _reflection_prompt(verdict: dict) -> str:
    lines = ["Deterministic checks rejected part of your draft answer. Fix exactly these and return the corrected work:"]
    for violation in verdict.get("blocking", [])[:8]:
        lines.append(f"- [{violation.get('kind')}] {violation.get('detail', '')}")
    lines.append(
        "Use convert_units and calculate to recompute every number you restate, use lookup_reference for "
        "any cited clause, and re-run check_constraints on the corrected text before you answer. "
        "If a violation is in a file you wrote, correct the file too."
    )
    return "\n".join(lines)


async def _report_usage(session, model: str, reply) -> None:
    try:
        await session.usage(model, reply.input_tokens, reply.output_tokens, reply.cache_read_tokens)
    except Cancelled:
        raise
    except Exception:
        pass


async def _ask_for_summary(client: ModelClient, messages: list[dict], session) -> str:
    """When the loop ends without a final text, ask for one short summary."""
    if _out_of_time(session):
        return ""
    messages.append({
        "role": "user",
        "content": "Stop working and answer with one short summary: what you produced, where the files are, "
                   "which values you verified, and what remains uncertain.",
    })
    try:
        reply = await client.chat(messages)
    except (ModelError, Cancelled):
        return ""
    await _report_usage(session, client.model, reply)
    return (reply.content or "").strip()


async def _ensure_deliverables(client: ModelClient, messages: list[dict], tools: ToolRunner, session,
                               parsed: dict, answer: str, model_calls: int) -> str:
    """Forced write rounds when a named deliverable was never written.

    Runs regardless of model_calls (2026-12-21 fix: a task that spent all 30 calls exploring
    skipped this block because model_calls >= MAX_MODEL_CALLS and ended with no files at all).
    Up to ENSURE_EXTRA_CALLS calls outside the normal budget, only while task time remains.
    """
    missing = _missing_deliverables(parsed, session)
    if not missing or _out_of_time(session):
        return answer
    messages.append({"role": "assistant", "content": answer or "(no answer yet)"})
    for _attempt in range(max(1, ENSURE_EXTRA_CALLS)):
        messages.append({
            "role": "user",
            "content": (
                "The task names these deliverables that do not exist yet: "
                + ", ".join(missing[:5])
                + ". Create them now — write_file for text files; for an archive (.zip) build it with exec + "
                  "python3 (zipfile) at the exact path — then reply with a one-paragraph summary."
            ),
        })
        try:
            reply = await client.chat(messages, tools.schemas())
        except (ModelError, Cancelled):
            break
        await _report_usage(session, client.model, reply)
        if reply.tool_calls:
            messages.append(reply.as_assistant_message())
            for call in reply.tool_calls:
                if call.name != "write_file":
                    continue
                arguments, error = dump_tool_arguments(call.arguments)
                if error:
                    continue
                await tools.run(call.name, arguments)
        else:
            messages.append({"role": "assistant", "content": reply.content or "(empty)"})
        summary = (reply.content or "").strip()
        if summary and not reply.tool_calls:
            answer = summary
        await _refresh_written(session, tools, parsed)
        missing = _missing_deliverables(parsed, session)
        if not missing:
            break
    return answer


def _final_message(session, tools: ToolRunner, parsed: dict, answer: str, stop_reason: str,
                   reflections: int, model_calls: int, last_error: str,
                   mcp: McpClient | None = None) -> str:
    files = ", ".join(session.written) if session.written else "none"
    parts = [answer.strip() or "(the agent produced no written answer)"]
    parts.append("")
    parts.append(f"Files written: {files}")
    missing = [path for path in parsed["deliverables"] if not _is_written(session, path)]
    if missing:
        parts.append("Deliverables not written: " + ", ".join(missing[:5]))
    parts.append(f"Verification: {stop_reason}; reflection rounds: {reflections}; model calls: {model_calls}.")
    if parsed["missing"]["no_named_deliverable_path"] and not session.written:
        parts.append("Note: the task did not name a deliverable path and no file was written.")
    if mcp is not None and mcp.servers:
        parts.append(
            f"MCP: {len(mcp.servers)} server(s), {len(mcp.tools)} tool(s) listed, "
            f"{sum(server.requests for server in mcp.servers)} request(s)."
        )
    if tools.errors:
        unique = list(dict.fromkeys(tools.errors))[:5]
        parts.append("Tool issues: " + "; ".join(unique))
    if last_error:
        parts.append(f"Model issue: {last_error}")
    return "\n".join(parts)[:100_000]


def _is_written(session, path: str) -> bool:
    if path in session.written:
        return True
    if path.startswith("/"):
        return False
    return any(written.endswith("/" + path) or written == path for written in session.written)


def _document_candidates(files: list[str], deliverables: list[str]) -> list[str]:
    """Files worth searching for citations: text-like inputs, not the deliverables."""
    wanted = (".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".xml", ".html")
    candidates = []
    for path in files:
        lowered = path.lower()
        if lowered.startswith("./"):
            path = path[2:]
            lowered = path.lower()
        if path in deliverables:
            continue
        if lowered.endswith(wanted) and os.path.basename(lowered) not in {"submission.yaml"}:
            candidates.append(path)
    return candidates[:20]
