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
import posixpath
import re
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
# 2026-12-22 밤샘 2차(0점: 40콜 중 19회만 도구호출·전부 탐색, write_file 0회, ensure 3회도 실패):
# 탐색→작성 전환 게이트. 남은 딜리버러블이 비어 있으면 이 콜 수(또는 경과 초)부터 write 계열 도구만 노출한다.
WRITE_GATE_CALL = env_int("PLE_WRITE_GATE_CALL", 12)
WRITE_GATE_SEC = env_int("PLE_WRITE_GATE_SEC", 1500)
WRITE_GATE_TOOLS = frozenset({"write_file", "exec", "calculate", "convert_units", "check_constraints", "lookup_reference"})
MAX_ANSWER_REFUSALS = env_int("PLE_MAX_ANSWER_REFUSALS", 2)
_PROJECT_ROOT_RE = re.compile(r"You are working in `(/[^`\n]+)`")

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
read (plain text, CSV, JSON, YAML, DOCX, XLSX, PPTX, PDF). Use the exact absolute path listed \
under Named deliverables. Relative paths resolve against the task root (the project directory).
- Create a first COMPLETE version of every named deliverable within your first 8 model calls, \
before you have read every document: `write_file` for text files, and for an archive (.zip) \
build it with `exec` + python3 (zipfile) and leave it at the exact path. Then improve it in \
place with the remaining calls. Never spend more than six consecutive calls reading without \
writing a deliverable.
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


def _user_prompt(session, survey: dict, parsed: dict, mcp: McpClient | None = None,
                 project_root: str | None = None) -> str:
    limits = session.limits or {}
    budget = limits.get("agent_timeout_sec")
    budget_text = f"{int(budget)} seconds of task time" if isinstance(budget, (int, float)) else "no fixed limit"
    mcp_text = mcp.catalog_text() if mcp is not None else "none"
    root = project_root or session.workdir
    named = parsed.get("deliverables") or []
    return (
        f"Task instruction:\n{session.instruction.strip()}\n\n"
        f"Task root: {root} (the shell starts here and relative paths resolve here)\n"
        f"Session workdir: {session.workdir}\n"
        f"Named deliverables (write to these exact paths): {', '.join(named) if named else 'none named'}\n"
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
    project_root = _project_root(session.instruction, session.workdir)
    tools = ToolRunner(session, mcp=mcp, project_root=project_root)
    started_at = time.monotonic()
    await session.log(f"harness start: session={session.session_id or 'unknown'} workdir={session.workdir} root={project_root}")

    survey = await tools.survey()
    parsed = parse_module.parse_input(session.instruction)
    parsed["deliverables"] = _resolve_deliverables(parsed.get("deliverables") or [], project_root)
    tools.default_paths = _document_candidates(survey["files"], parsed["deliverables"])

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_prompt(session, survey, parsed, mcp, project_root)},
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
    gate_announced = False
    refused_answers = 0

    while model_calls < MAX_MODEL_CALLS:
        if _out_of_time(session) or _past_task_cap(started_at):
            stop_reason = "time"
            break
        gate = _write_gate_active(parsed, session, model_calls, started_at)
        if gate and not gate_announced:
            messages.append({"role": "user", "content": _gate_prompt(parsed, session, model_calls)})
            gate_announced = True
            await session.log(f"write gate ON at call {model_calls}: tools={sorted(WRITE_GATE_TOOLS)} "
                              f"missing={_missing_deliverables(parsed, session)}")
        elif (not gate and _should_nudge_write(parsed, session, model_calls, started_at)
                and model_calls - last_write_nudge >= 3):
            messages.append({"role": "user", "content": _write_nudge(parsed, session, model_calls)})
            last_write_nudge = model_calls
            await session.log(f"write nudge at call {model_calls}: missing={_missing_deliverables(parsed, session)}")
        offered = _gate_tools(tools.schemas()) if gate else tools.schemas()
        try:
            reply = await client.chat(messages, offered)
        except Cancelled:
            raise
        except ModelError as exc:
            last_error = str(exc)
            await session.log(f"model call failed after retries: {exc}")
            stop_reason = "model_error"
            break
        model_calls += 1
        await _report_usage(session, client.model, reply)
        await _log_call(session, f"call {model_calls}", reply, gate=gate)

        if reply.tool_calls:
            messages.append(reply.as_assistant_message())
            rounds = 0
            for call in reply.tool_calls:
                if rounds >= MAX_TOOL_ROUNDS_PER_CALL:
                    break
                rounds += 1
                arguments, error = dump_tool_arguments(call.arguments)
                if error:
                    await session.log(f"bad arguments for {call.name} at call {model_calls}: {error[:120]}")
                    result = {"ok": False, "error": "bad_arguments", "message": error}
                else:
                    result = await tools.run(call.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": to_json(result),
                })
            if any(call.name in ("exec", "write_file") for call in reply.tool_calls):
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

        # 2026-12-22: an answer that leaves a named deliverable missing is not a final answer.
        missing_now = _missing_deliverables(parsed, session)
        if missing_now and refused_answers < MAX_ANSWER_REFUSALS:
            refused_answers += 1
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": _missing_answer_prompt(parsed, session, missing_now)})
            await session.log(f"answer refused at call {model_calls}: missing={missing_now}")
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


def _write_gate_active(parsed: dict, session, model_calls: int, started_at: float) -> bool:
    """TRUE when exploration must stop and the missing deliverable must be written now."""
    if not _missing_deliverables(parsed, session):
        return False
    if WRITE_GATE_CALL > 0 and model_calls >= WRITE_GATE_CALL:
        return True
    if WRITE_GATE_SEC > 0 and (time.monotonic() - started_at) >= WRITE_GATE_SEC:
        return True
    return False


def _gate_tools(schemas: list[dict]) -> list[dict]:
    """Only the tools that can create or finish a deliverable."""
    kept = []
    for schema in schemas:
        name = (schema.get("function") or {}).get("name")
        if name in WRITE_GATE_TOOLS:
            kept.append(schema)
    return kept


def _gate_prompt(parsed: dict, session, model_calls: int) -> str:
    missing = _missing_deliverables(parsed, session)
    return (
        f"STOP EXPLORING. You have used {model_calls} of {MAX_MODEL_CALLS} model calls and these named "
        f"deliverables still do not exist: {', '.join(missing[:5])}. From now on you can only use "
        "write_file, exec, calculate, convert_units, check_constraints and lookup_reference. Create a first "
        "COMPLETE version RIGHT NOW in this next reply: write_file for each text file (CSV, JSON, Markdown), "
        "and for an archive (.zip) write its member files with write_file under a folder next to the zip, "
        "then build the zip at the exact path with exec + python3 (zipfile). After the file exists you may "
        "read and improve it. Do not answer with prose only."
    )


def _missing_answer_prompt(parsed: dict, session, missing: list[str]) -> str:
    return (
        "That cannot be your final answer: these named deliverables do not exist yet: "
        + ", ".join(missing[:5])
        + ". Create them now — write_file for text files; for an archive (.zip) write the member files and "
          "build it with exec + python3 (zipfile) at the exact path — then reply with a short summary. "
          "An answer without the file scores zero."
    )


async def _log_call(session, label: str, reply, gate: bool = False) -> None:
    """One line per model call: what came back (finish reason, tools, sizes) for the next analysis."""
    names = [call.name for call in (reply.tool_calls or [])]
    tail = " [gated]" if gate else ""
    try:
        await session.log(
            f"model {label}{tail}: finish={reply.finish_reason or '?'} tools={names or 'none'} "
            f"text_chars={len(reply.content or '')} in={reply.input_tokens} out={reply.output_tokens}"
        )
    except Exception:
        pass


def _project_root(instruction: str, workdir: str) -> str:
    """The project directory the task tells the agent it is working in (inside the session workdir)."""
    wd = posixpath.normpath(workdir or "/")
    match = _PROJECT_ROOT_RE.search(instruction or "")
    if match:
        root = posixpath.normpath(match.group(1).strip())
        if root != wd and (wd == "/" or root.startswith(wd.rstrip("/") + "/")):
            return root
    return wd


def _resolve_deliverables(deliverables: list[str], project_root: str) -> list[str]:
    """Named deliverables as absolute paths from the task root."""
    resolved: list[str] = []
    for path in deliverables:
        fixed = posixpath.normpath(path) if path.startswith("/") else posixpath.normpath(
            posixpath.join(project_root or "/", path))
        if fixed not in resolved:
            resolved.append(fixed)
    return resolved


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
    2026-12-22 fix: every tool call is executed (not only write_file — the model was told to build
    the .zip with exec + python3), and only write-capable tools are offered (no more reading).
    """
    missing = _missing_deliverables(parsed, session)
    if not missing or _out_of_time(session):
        return answer
    messages.append({"role": "assistant", "content": answer or "(no answer yet)"})
    offered = _gate_tools(tools.schemas()) or tools.schemas()
    for attempt in range(max(1, ENSURE_EXTRA_CALLS)):
        messages.append({
            "role": "user",
            "content": (
                "The task names these deliverables that do not exist yet: "
                + ", ".join(missing[:5])
                + ". Create them now — write_file for text files; for an archive (.zip) write the member files "
                  "with write_file and build the zip at the exact path with exec + python3 (zipfile) — then "
                  "reply with a one-paragraph summary."
            ),
        })
        try:
            reply = await client.chat(messages, offered)
        except (ModelError, Cancelled):
            break
        await _report_usage(session, client.model, reply)
        await _log_call(session, f"ensure {attempt + 1}", reply, gate=True)
        if reply.tool_calls:
            messages.append(reply.as_assistant_message())
            for call in reply.tool_calls:
                if call.name not in ("write_file", "exec"):
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": to_json({"ok": False, "error": "not_allowed_in_ensure",
                                                         "message": "only write_file and exec are allowed now"})})
                    continue
                arguments, error = dump_tool_arguments(call.arguments)
                if error:
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": to_json({"ok": False, "error": "bad_arguments", "message": error})})
                    continue
                result = await tools.run(call.name, arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": to_json(result)})
        else:
            messages.append({"role": "assistant", "content": reply.content or "(empty)"})
        summary = (reply.content or "").strip()
        if summary and not reply.tool_calls:
            answer = summary
        await _refresh_written(session, tools, parsed)
        missing = _missing_deliverables(parsed, session)
        if not missing:
            break
    if missing:
        # Last resort: package files the model did write next to a missing .zip deliverable.
        # The harness adds no content of its own: it only zips model-written files.
        await _package_zip_from_sibling_files(tools, session, parsed)
    return answer


def _zip_helper(path: str, directory: str) -> str:
    """A python3 one-liner that zips the files under `directory` into `path` (no content created)."""
    script = (
        "import os, zipfile; d = %r; out = %r; "
        "files = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs]; "
        "files = [f for f in files if os.path.abspath(f) != os.path.abspath(out)]; "
        "assert files, 'no files to package'; "
        "z = zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED); "
        "[z.write(f, os.path.relpath(f, d)) for f in files]; z.close(); "
        "print('packed', len(files))") % (directory, path)
    return "mkdir -p %s && python3 -c %s" % (shlex.quote(posixpath.dirname(path)), shlex.quote(script))


async def _package_zip_from_sibling_files(tools: ToolRunner, session, parsed: dict) -> None:
    """If a missing deliverable is a .zip and files exist in its folder, zip exactly those files."""
    for path in _missing_deliverables(parsed, session):
        if not path.lower().endswith(".zip"):
            continue
        directory = posixpath.dirname(path)
        candidate_dirs = [directory]
        root = getattr(tools, "project_root", None) or session.workdir
        for extra in (posixpath.join(root, "output"), posixpath.join(session.workdir or "/", "output")):
            if extra not in candidate_dirs:
                candidate_dirs.append(extra)
        for candidate in candidate_dirs:
            check = ("test -d %s && find %s -type f ! -name %s | head -1"
                     % (shlex.quote(candidate), shlex.quote(candidate), shlex.quote(posixpath.basename(path))))
            try:
                probe = await tools.run("exec", {"command": check, "timeout_sec": 30})
            except Exception:
                continue
            if not probe.get("ok") or not str(probe.get("output") or "").strip():
                continue
            try:
                packed = await tools.run("exec", {"command": _zip_helper(path, candidate), "timeout_sec": 120})
            except Exception:
                continue
            await session.log(f"package zip {path} from {candidate}: ok={packed.get('ok')}")
            await _refresh_written(session, tools, parsed)
            if not _missing_deliverables(parsed, session):
                return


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
    norm = posixpath.normpath(path)
    for written in session.written:
        if posixpath.normpath(written) == norm:
            return True
        if written and norm.endswith("/" + written.lstrip("/")) and "/" in written.lstrip("/"):
            return True
        if norm and written.endswith("/" + norm.lstrip("/")):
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
