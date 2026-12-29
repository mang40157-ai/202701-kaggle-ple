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

from ple_agent import profile as profile_module

# Before anything reads a PLE_* setting: size the budgets for the model the evaluator injected.
PROFILE = profile_module.apply()

from ple_agent import constraints as constraints_module
from ple_agent import contract as contract_module
from ple_agent import parse as parse_module
from ple_agent.mcp import McpClient
from ple_agent.model import (ModelClient, ModelError, context_window, dump_tool_arguments,
                             guarded_output_cap, next_input_estimate)
from ple_agent.protocol import Cancelled, TaskError
from ple_agent.tools import ToolRunner, env_int, to_json
from ple_agent.vision import strip_images

MAX_MODEL_CALLS = env_int("PLE_MAX_MODEL_CALLS", 60)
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
# 2026-12-27 P0-4b: P0-3 smoke ran the gate from call 12 and wrote only 4 of 7 members (calls 14-17)
# before the 32k context ran out. Start the gate at call 8 so the first headers land while there is
# still room to fill and fix them.
WRITE_GATE_CALL = env_int("PLE_WRITE_GATE_CALL", 8)
WRITE_GATE_SEC = env_int("PLE_WRITE_GATE_SEC", 1500)
WRITE_GATE_TOOLS = frozenset({"write_file", "exec", "calculate", "convert_units", "check_constraints", "lookup_reference"})
MAX_ANSWER_REFUSALS = env_int("PLE_MAX_ANSWER_REFUSALS", 2)
# Stage 2 ends a task at 100M tokens, cached input included. 0 switches the harness's own stop off.
TASK_TOKEN_CAP = env_int("PLE_TASK_TOKEN_CAP", 0)
# An archive problem the model cannot clear (a false positive of the check) must not eat a budget
# of hundreds of calls. 0 keeps the old behaviour: refuse until the calls run out.
MAX_ZIP_REFUSALS = env_int("PLE_MAX_ZIP_REFUSALS", 0)
# Off only for an ablation run: what the archive check is worth.
SUBMISSION_CHECK = env_int("PLE_SUBMISSION_CHECK", 1) > 0
# Characters of the prompt given to the output contract (ple_agent/contract.py). 0 switches it off.
CONTRACT_CHARS = env_int("PLE_CONTRACT_CHARS", 3500)
# 1 appends the run statistics to the final message, which a reviewer reads as part of the work.
FINAL_REPORT = env_int("PLE_FINAL_REPORT", 1) > 0
STRONG_PROMPT = (os.environ.get("PLE_PROMPT") or "").strip().lower() == "strong"
# 2026-12-28 P0-5b: once fewer than this many tokens remain in the context window (measured on the
# last reply's input tokens), tell the model to stop running big exec heredocs and only patch
# deliverables with short write_file calls. The output cap for the next call is already shrunk by
# ple_agent.model.guarded_output_cap (from 28,000 input tokens on, floor 512).
LOW_CONTEXT_REMAINING = env_int("PLE_LOW_CONTEXT_REMAINING", 3000)
# 2026-12-22 밤샘 3차(wind-diaphragm-shear: 369초·17콜 만에 5개 중 2개만 든 zip을 "verified"로 수락해 0점):
# zip 딜리버러블이 생기면 지시문이 백틱으로 명시한 필수 멤버를 zip 내부에서 대조하고 형식까지 검사한다.
ZIP_REQUIRED_MEMBER_EXTS = ("xlsx", "xls", "dxf", "pdf", "docx", "pptx", "md", "csv", "json", "txt", "yaml", "yml")
ZIP_CHECK_SKIP_NAMES = frozenset({"task.md", "readme.md", "instruction.md", "instructions.md"})
_ZIP_CHECK_MARKER = "PLE_ZIP_CHECK="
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
files (.xlsx, .xls, .pdf, .docx, .zip) use python3 inside `exec` (openpyxl, ezdxf, reportlab, \
pdfplumber, pymupdf or zipfile — the task brief lists the packages installed) and print only \
what you need, because `read_file` reads text only and refuses binary content. Use `read_file` \
for plain-text inputs and `write_file` for deliverables.
- A `python3 -c` one-liner cannot contain a compound statement (`with`, `for`, `if`) after a \
semicolon: use a heredoc (`python3 - <<'PY' ... PY`) or put real newlines inside the quoted \
code. Check whether a library exists only when the brief does not name it: unlisted packages \
(pandas, pypdf) are not installed and cost a wasted call.
- Never do engineering arithmetic in your head. Every number you report must come from \
`calculate`, and every unit change from `convert_units`. If a tool refuses, fix the input; do not \
adopt an unverified value.
- Cite only what you verified with `lookup_reference` against the provided material. If a value is \
not in the material, say it is unconfirmed instead of inventing a clause, a table value or a page.
- Check force and moment closure and the sign convention before you finalize: pass the sums to \
`check_constraints` with `equilibrium`.
- Write every deliverable as a real file at the path the task names, in a format the grader can \
read (plain text, CSV, JSON, YAML, DOCX, XLSX, PPTX, PDF). Use the exact absolute path listed \
under Named deliverables. Relative paths resolve against the task root (the project directory). \
A workbook whose sheets hold only the header row fails grading: every worksheet must carry its \
computed data rows before you finish.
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


STRONG_SYSTEM_PROMPT = """You are a senior engineer completing one long task (structural, civil, electrical or \
mechanical) inside a Linux container with no internet access. Your tools act inside that container. Your work is \
graded by automated checks on the files you leave and by a reviewer who reads them with your final message.

Work in this order:
1. Read. Open the task text and every project document that can govern the work: specifications, drawings, \
schedules, memos, reference tables, correspondence. Use python3 in `exec` for .xlsx, .docx, .pdf and .dxf. When a \
PDF page has no text layer, or the information is drawn, use `view_image`: the whole sheet first, then regions. If \
the task has MCP servers, the project's data and applications are behind their tools.
2. List the requirements before you design. For each one note the document, the clause or table, the value with its \
unit, and whether it is mandatory. Where documents disagree, the later or higher-ranking one governs: a superseded, \
cancelled or draft document is never an authority.
3. Compute with code. Write scripts and keep them, so a changed input can be recomputed. Never estimate a number \
you can calculate, and carry units through.
4. Meet every mandatory requirement first, then improve cost or quality. One broken mandatory requirement usually \
costs more than all the optimisation is worth. Choose products, sizes and designations only from the task's own \
tables, and copy them exactly as written there.
5. Write every deliverable at the exact path, name, format, sheet, column and layer the task gives. Leave no \
placeholder, empty sheet or empty drawing. If the task asks for a register or matrix of requirements, give every \
requirement you applied its own row: governing document, exact clause, value with unit, and what it controls.
6. Check the files, not your memory. Reopen each deliverable with a script that recomputes the governing values from \
the source documents and compares them with what is written, requirement by requirement. Fix what fails and check again.

Judgement: when a record, a request or a colleague's figure conflicts with the governing documents, say so with the \
basis, and do not adopt it. State what you could not confirm. Do not sign or seal for a named person.

Work only from the task's files. Do not look for graders, tests or reference answers. Finish by replying without a \
tool call: what you delivered and where, the key results with their basis, and anything unresolved."""


def _system_prompt() -> str:
    return STRONG_SYSTEM_PROMPT if STRONG_PROMPT else SYSTEM_PROMPT


def _user_prompt(session, survey: dict, parsed: dict, mcp: McpClient | None = None,
                 project_root: str | None = None, contract: str = "") -> str:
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
        + (f"Output contract, read from the task's own templates and instruction. Every key, sheet, column and "
           f"layer below must be in your deliverable under exactly this name; start from the template file where "
           f"there is one:\n{contract}\n\n" if contract else "") +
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
    parsed["deliverables"] = await _without_inputs(
        session, _resolve_deliverables(parsed.get("deliverables") or [], project_root))
    tools.default_paths = _document_candidates(survey["files"], parsed["deliverables"])

    contract = await _read_contract(session, project_root)

    messages: list[dict] = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": _user_prompt(session, survey, parsed, mcp, project_root, contract)},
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
    zip_refusals = 0
    tokens_used = 0
    advisory_refusals = 0
    stale_nudges = 0
    zip_problem_history: set[str] = set()
    last_tool_error = ""
    tool_error_repeat = 0
    truncated_tool_rounds = 0
    last_input_tokens = 0
    last_output_tokens = 0
    last_output_appended = True
    low_context_announced = False

    while model_calls < MAX_MODEL_CALLS:
        if _out_of_time(session) or _past_task_cap(started_at):
            stop_reason = "time"
            break
        if TASK_TOKEN_CAP and tokens_used >= TASK_TOKEN_CAP:
            stop_reason = "token_budget"
            await session.log(f"token budget reached at call {model_calls}: {tokens_used} tokens")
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
        # 2026-12-28 P0-5b: predict the next call's input from the last reply (input + output) and
        # shrink the output cap once the window gets close (floor 512, see model.guarded_output_cap).
        est_input = (next_input_estimate(last_input_tokens, last_output_tokens, last_output_appended)
                     if last_input_tokens else 0)
        # 2026-12-29 P0-9: when the window is nearly full (P0-8d: call 18 input 31,922 → output cap
        # 623/512 → calls 18-20 cut off mid tool call and no edit landed), shorten older tool results
        # so the remaining calls can still emit a full tool call. The last CONTEXT_RELIEF_KEEP tool
        # messages stay intact.
        if est_input and est_input > context_window() - CONTEXT_RELIEF_TRIGGER:
            freed = _relieve_context(messages)
            if freed:
                est_input = max(0, est_input - freed)
                await session.log(f"context relief at call {model_calls}: freed ~{freed} tokens")
        next_cap = guarded_output_cap(est_input) if last_input_tokens else None
        if (last_input_tokens and not low_context_announced
                and context_window() - last_input_tokens < LOW_CONTEXT_REMAINING):
            remaining = context_window() - last_input_tokens
            messages.append({"role": "user", "content": _low_context_prompt(remaining)})
            low_context_announced = True
            await session.log(f"low context guard at call {model_calls}: remaining={remaining} tokens "
                              f"next_output_cap={next_cap}")
        try:
            reply = await client.chat(messages, offered, max_output_tokens=next_cap)
        except Cancelled:
            raise
        except ModelError as exc:
            if await _recover_refused_request(exc, messages, tools, session):
                continue
            last_error = str(exc)
            await session.log(f"model call failed after retries: {exc}")
            stop_reason = "model_error"
            break
        model_calls += 1
        last_input_tokens = int(reply.input_tokens or 0)
        last_output_tokens = int(reply.output_tokens or 0)
        tokens_used += last_input_tokens + last_output_tokens
        truncated_call = bool(reply.tool_calls) and reply.finish_reason == "length"
        last_output_appended = (bool(reply.tool_calls) and not truncated_call) or bool(
            (reply.content or "").strip())
        await _report_usage(session, client.model, reply)
        await _log_call(session, f"call {model_calls}", reply, gate=gate)

        if reply.tool_calls and reply.finish_reason == "length":
            # 2026-12-27 P0-2: the reply was cut off at the output cap in the middle of a tool
            # call. Executing the half-written call (smoke run: a cut-off exec heredoc) put a
            # malformed tool exchange in the conversation and Ollama answered 500
            # ("gemma4 tool call parsing failed") four times in a row. Do not run it and do not
            # append the broken assistant tool_calls message: tell the model to split the work.
            truncated_tool_rounds += 1
            names = [call.name for call in reply.tool_calls]
            messages.append({"role": "assistant", "content": (reply.content or "").strip() or "(tool call cut off)"})
            messages.append({"role": "user",
                             "content": _truncated_tool_call_prompt(
                                 names, truncated_tool_rounds,
                                 context_window() - last_input_tokens if last_input_tokens else None)})
            await session.log(
                f"truncated tool call blocked at call {model_calls}: tools={names} "
                f"out={reply.output_tokens} text_chars={len(reply.content or '')}"
            )
            continue

        if reply.tool_calls:
            truncated_tool_rounds = 0
            messages.append(reply.as_assistant_message())
            rounds = 0
            tool_error_sig = ""
            pictures: list[dict] = []
            for call in reply.tool_calls:
                if rounds >= MAX_TOOL_ROUNDS_PER_CALL:
                    # Every call in the history needs an answer: a strict endpoint refuses (400)
                    # the next request otherwise.
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": to_json({
                        "ok": False, "error": "not_run",
                        "message": f"only {MAX_TOOL_ROUNDS_PER_CALL} tool calls run per reply; send this one again"})})
                    continue
                rounds += 1
                arguments, error = dump_tool_arguments(call.arguments)
                if error:
                    await session.log(f"bad arguments for {call.name} at call {model_calls}: {error[:120]}")
                    result = {"ok": False, "error": "bad_arguments", "message": error}
                else:
                    result = await tools.run(call.name, arguments)
                if call.name == "view_image" and isinstance(result, dict) and result.get("image"):
                    pictures.append({"type": "text", "text": f"{result['path']} page {result['page']} "
                                                             f"region {arguments.get('region') or 'whole'}:"})
                    pictures.append({"type": "image_url", "image_url": {"url": result.pop("image")}})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": to_json(result),
                })
                sig = _tool_error_signature(call.name, result)
                if sig:
                    tool_error_sig = sig
            if STRONG_PROMPT:
                messages[-1]["content"] += _budget_line(session, started_at, model_calls)
            if pictures:
                messages.append({"role": "user", "content": pictures})
            if any(call.name in ("exec", "write_file") for call in reply.tool_calls):
                # 2026-12-22 밤샘 4차: problems가 비어 있는 것만으로는 "통과"를 감지하지 못했다
                # (zip이 없을 때도 problems=[], 첫 통과 직후에도 problems=[] → after != before가 거짓).
                # checked·problems 상태 전이로 판정해 첫 통과 안내를 반드시 주입한다.
                before_state = _zip_state(session)
                before_problems = list(before_state.get("problems") or [])
                before_ok = bool(before_state.get("checked")) and not before_problems
                await _refresh_written(session, tools, parsed)
                after_state = _zip_state(session)
                after_zip = list(after_state.get("problems") or [])
                after_ok = bool(after_state.get("checked")) and not after_zip
                if after_zip:
                    if after_zip != before_problems:
                        # P0-11: a problem seen in an earlier check that is back after this edit is
                        # flagged as a REGRESSION in the fix prompt (4th smoke call 20 rebuilt
                        # schedule.csv and resurrected the accepted-HYDRO rows fixed at call 18).
                        regressed = [p for p in after_zip
                                     if p in zip_problem_history and p not in before_problems]
                        if regressed:
                            await session.log(f"zip regression at call {model_calls}: "
                                              + "; ".join(regressed[:3])[:400])
                        messages.append({"role": "user",
                                         "content": _zip_fix_prompt(after_zip, model_calls, regressed,
                                                                    (_register_info_from_state(after_state) or {}).get("file"))})
                        await session.log(f"zip check at call {model_calls}: " + "; ".join(after_zip[:6]))
                    elif before_state.get("checked") and stale_nudges < 3:
                        # P0-8b: the model edited submission_temp/*.csv but never rebuilt the archive,
                        # so the check kept returning the same problems and no prompt was injected.
                        blob = " ".join(str(getattr(c, "arguments", "") or "") for c in reply.tool_calls)
                        if any(k in blob for k in ("submission", "zipfile", "zip")):
                            stale_nudges += 1
                            messages.append({"role": "user", "content": _zip_stale_prompt(after_zip, model_calls)})
                            await session.log(f"zip check at call {model_calls}: archive unchanged, stale nudge")
                elif after_ok and not before_ok:
                    calls_left = max(0, MAX_MODEL_CALLS - model_calls)
                    if calls_left > 0:
                        messages.append({"role": "user", "content": _zip_passed_prompt(
                            calls_left, _register_info_from_state(after_state),
                            after_state.get("advisories"))})
                    await session.log(f"zip check at call {model_calls}: ok"
                                      + (" | unverified: " + "; ".join(after_state.get("advisories") or [])[:200]
                                         if after_state.get("advisories") else ""))
                zip_problem_history.update(after_zip)
            # 2026-12-22 밤샘 5차: 같은 실패가 두 번 연속 나오면(실측: DXF 경계 추출에 7콜 소진)
            # 같은 경로를 반복하지 말고 다른 입력·방법으로 전환하도록 한 번만 안내한다.
            if tool_error_sig:
                if tool_error_sig == last_tool_error:
                    tool_error_repeat += 1
                else:
                    last_tool_error = tool_error_sig
                    tool_error_repeat = 1
                if tool_error_repeat == 2:
                    messages.append({"role": "user", "content": _pivot_prompt(tool_error_sig)})
                    await session.log(f"pivot prompt at call {model_calls}: {tool_error_sig[:100]}")
            else:
                last_tool_error = ""
                tool_error_repeat = 0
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
        # 2026-12-22 밤샘 3차: a submission archive that fails the member/format check is not
        # final either. No refusal counter: each refusal costs one of the remaining model calls.
        zip_now = _zip_problems(session)
        if zip_now and not missing_now and not (MAX_ZIP_REFUSALS and zip_refusals >= MAX_ZIP_REFUSALS):
            zip_refusals += 1
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": _zip_answer_prompt(zip_now, model_calls)})
            await session.log(f"answer refused (zip incomplete) at call {model_calls}: " + "; ".join(zip_now[:6]))
            continue
        # P0-15: a deliverable code that appears in no task document is not final either — one
        # round, only while calls remain, pointing the model at the task's own tables.
        adv_now = _zip_advisories(session)
        if (adv_now and not missing_now and advisory_refusals < 1
                and (MAX_MODEL_CALLS - model_calls) >= 3 and not _out_of_time(session)):
            advisory_refusals += 1
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": _advisory_answer_prompt(adv_now, model_calls)})
            await session.log(f"answer refused (unverified values) at call {model_calls}: "
                              + "; ".join(adv_now[:3])[:300])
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
    if _zip_problems(session) and stop_reason == "verified":
        stop_reason = "submission_incomplete"
    report = _final_message(session, tools, parsed, draft, stop_reason, reflections, model_calls, last_error, mcp)
    await session.log("run report:\n" + report)
    return report if FINAL_REPORT else _reader_message(session, parsed, draft)


_OUTPUT_DIR_RE = re.compile(r"/(?:output|outputs|out|submission|submissions|deliverables?|results?)/", re.I)


async def _without_inputs(session, paths: list[str]) -> list[str]:
    """Drops paths that already hold a file: an instruction names its inputs too.

    Counting an input as a deliverable still to be written made the loop ask for it, and the
    model overwrote project data. A starter file in an output folder stays a deliverable.
    """
    asked = [p for p in paths if not _OUTPUT_DIR_RE.search(p)]
    if not asked:
        return paths
    command = "for p in " + " ".join(shlex.quote(p) for p in asked) + '; do [ -s "$p" ] && echo "PLE_INPUT=$p"; done; true'
    try:
        result = await session.exec(command, timeout_sec=30)
    except TaskError:
        return paths
    present = {line[len("PLE_INPUT="):] for line in str(result.get("output") or "").splitlines()
               if line.startswith("PLE_INPUT=")}
    if present:
        await session.log(f"inputs, not deliverables: {sorted(present)}")
    return [p for p in paths if p not in present]


async def _read_contract(session, project_root: str) -> str:
    """The deliverables' required names, from the task's templates and instruction (no model call)."""
    session.contract_columns = contract_module.named_columns(session.instruction or "")
    if CONTRACT_CHARS <= 0:
        return ""
    try:
        result = await session.exec(contract_module.script(project_root), timeout_sec=60)
        found = contract_module.parse(result.get("output"))
    except TaskError as exc:
        await session.log(f"contract: templates not read ({str(exc)[:120]})")
        found = []
    text = contract_module.describe(found, session.contract_columns, CONTRACT_CHARS)
    await session.log(f"contract: {len(found)} template(s), {len(session.contract_columns)} column list(s), "
                      f"{len(text)} characters")
    return text


async def _contract_problems(session, tools, archive: str) -> list[str]:
    """Required names the archive misses. The template of a file the archive lacks is not its business."""
    if CONTRACT_CHARS <= 0:
        return []
    command = contract_module.script(getattr(tools, "project_root", None) or session.workdir, archive,
                                     getattr(session, "contract_columns", None))
    try:
        result = await session.exec(command, timeout_sec=60)
    except TaskError:
        return []
    return [str(p) for p in contract_module.parse(result.get("output"))][:8]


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


async def _recover_refused_request(exc: ModelError, messages: list[dict], tools, session) -> bool:
    """TRUE when a refused request (HTTP 400) was changed and is worth sending again."""
    if exc.status != 400:
        return False
    if strip_images(messages):
        tools.vision = False
        await session.log("request refused with pictures in it: pictures removed, view_image switched off")
        return True
    if _CONTEXT_FULL_RE.search(str(exc)) and _relieve_context(messages):
        await session.log("context full: older tool results shortened")
        return True
    return False


_CONTEXT_FULL_RE = re.compile(r"context|too many tokens|token count|maximum.{0,20}length|too long", re.I)


def _budget_line(session, started_at: float, model_calls: int) -> str:
    left = session.time_left()
    seconds = [left - _time_reserve(session)] if left is not None else []
    if TASK_TIME_CAP_SEC > 0:
        seconds.append(TASK_TIME_CAP_SEC - (time.monotonic() - started_at))
    minutes = f"{max(0, int(min(seconds) // 60))} minutes and " if seconds else ""
    return f"\n[{minutes}{max(0, MAX_MODEL_CALLS - model_calls)} replies left]"


def _out_of_time(session) -> bool:
    left = session.time_left()
    return left is not None and left < _time_reserve(session)


def _time_reserve(session) -> float:
    """Seconds kept for the ending: a tenth of a short task, never more than TIME_RESERVE_SEC."""
    budget = (getattr(session, "limits", None) or {}).get("agent_timeout_sec")
    if isinstance(budget, (int, float)) and budget > 0:
        return min(TIME_RESERVE_SEC, max(30.0, budget / 10))
    return TIME_RESERVE_SEC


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
    await _refresh_zip_check(session, tools, parsed)


def _zip_state(session) -> dict:
    state = getattr(session, "_zip_state", None)
    if not isinstance(state, dict):
        state = {"checked": False, "problems": [], "report": {}}
        try:
            session._zip_state = state
        except Exception:
            pass
    return state


def _zip_problems(session) -> list[str]:
    """Member/format problems of the submission archive; empty when it is complete or not checked."""
    return list(_zip_state(session).get("problems") or [])


def _zip_advisories(session) -> list[str]:
    """P0-15: deliverable codes that appear in no task document (provenance advisory, not a blocker)."""
    return list(_zip_state(session).get("advisories") or [])


def _register_info_from_state(state: dict) -> dict | None:
    """Row count and cited document codes of constraint_register.csv from the last zip check."""
    for payload in (state.get("report") or {}).values():
        info = (payload or {}).get("register_info")
        if isinstance(info, dict) and info:
            return info
    return None


def _required_zip_members(instruction: str, zip_paths: list[str]) -> dict[str, list[str]]:
    """Files the instruction names (in backticks, bare file names) that must sit inside the archive.

    2026-12-22 밤샘 3차: the instruction names `lateral_schedule.xlsx`, `diaphragm_plan.dxf`, ...
    plus `task.md` (an input) and `output/submission.zip` (the archive itself). Bare names with a
    file extension are the members; input housekeeping files and paths are ignored.
    """
    wanted: list[str] = []
    for token in re.findall(r"`([^`\n]+)`", instruction or ""):
        name = token.strip()
        if not name or any(ch.isspace() for ch in name) or "/" in name or "\\" in name:
            continue
        lower = name.lower()
        ext = lower.rsplit(".", 1)[-1] if "." in lower else ""
        if ext not in ZIP_REQUIRED_MEMBER_EXTS or lower in ZIP_CHECK_SKIP_NAMES:
            continue
        if name not in wanted:
            wanted.append(name)
    return {path: list(wanted) for path in zip_paths} if wanted else {}


_ZIP_CHECK_TEMPLATE = r'''
import base64, csv, html, io, json, os, re, zipfile, zlib
zip_path = __ZIP_PATH__
members = __MEMBERS__
task_root = __TASK_ROOT__
res = {"zip": zip_path, "missing": [], "invalid": [], "members": {}}

_PLACEHOLDER_RE = re.compile(r"(placeholder|lorem ipsum|dummy|your content here|example data)")
_WORD_RE = re.compile(r"\b(tbd|tba|todo)\b")
_BARE_DUMMY_RE = re.compile(r"(header|col|column|field|val|value|row|data|example|item|entry)[ _-]?\d+")
# P0-7: bracketed template placeholders such as [Circuit ID] or [Governing Constraint]; a markdown
# link [text](url) is not a match (the negative lookahead on '(' skips it).
_BRACKET_PLACEHOLDER_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9 _/.-]{1,40}\](?!\()")

def _placeholder_hit(val):
    v = str(val).strip().lower()
    if not v:
        return False
    if _PLACEHOLDER_RE.search(v) or _WORD_RE.search(v):
        return True
    return bool(_BARE_DUMMY_RE.fullmatch(v))

# P0-3 (2026-12-27): the P0-2 smoke zip passed with a header row plus two data rows of
# `--` in every cell and a JSON of empty objects / total_usd 0. The instruction allows
# `--`/N/A/NONE/blank as "not applicable" for a cell a row does not use, so a single
# `--` is fine; a table or a numeric column with nothing but `--` is an unfilled template.
_FILLER_TOKENS = frozenset({"", "-", "--", "---", "—", "–", "n/a", "na", "none",
                           "null", "nan", "tbd", "tba", "todo", "?"})
_NUMERIC_HEADER_RE = re.compile(
    r"(gpm|fps|_ft$|_gal$|_h$|_hp$|_kw$|_kwh$|_ppm$|_ph$|_temp|_psig$|_psi$|_kpa$|_mpa$|_vol"
    r"|volume|reynolds|duration|passes|quantity|_qty|start|finish|_cost$|_usd$|total|_rate$"
    r"|_count$|_value$|_flow|flow_|velocity|_speed$|_mass$|_weight$|_load$|_stress$|_ratio$"
    r"|_area$|_length$|_diameter$|_thickness$|_power$|_energy$)")

def _is_filler(v):
    return str(v).strip().lower() in _FILLER_TOKENS

def _xlsx_book_tables(data):
    """P0-16: read every sheet of an .xlsx workbook with the stdlib only -> {sheet: rows of strings}.

    The zip check compares a workbook's tables with the same cross-file rules as CSV members; the
    openpyxl block stays the structural gate, this reader feeds the table checks (and still works
    where openpyxl is absent). Cell references give the column so a sparse row never shifts."""
    out = {}
    try:
        zz = zipfile.ZipFile(io.BytesIO(data))
        names = zz.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            raw = zz.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            for si in re.findall(r"<si[^>]*>(.*?)</si>", raw, re.S):
                shared.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
        wb = zz.read("xl/workbook.xml").decode("utf-8", "replace")
        rels = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rr = zz.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
            for m in re.finditer(r'<Relationship[^>]*?Id="([^"]+)"[^>]*?Target="([^"]+)"', rr):
                rels[m.group(1)] = m.group(2)
            for m in re.finditer(r'<Relationship[^>]*?Target="([^"]+)"[^>]*?Id="([^"]+)"', rr):
                rels[m.group(2)] = m.group(1)
        sheets = re.findall(r'<sheet[^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', wb)
        for sname, rid in sheets:
            tgt = rels.get(rid, "")
            t = tgt.lstrip("/")
            path = t if t.startswith("xl/") else "xl/" + t
            if path not in names:
                cand = [n for n in names if tgt and n.endswith(os.path.basename(tgt))]
                path = cand[0] if cand else ""
            if not path:
                continue
            raw = zz.read(path).decode("utf-8", "replace")
            rows = []
            for rm in re.finditer(r"<row[^>]*>(.*?)</row>", raw, re.S):
                cells = {}
                for cm in re.finditer(r'<c([^>]*?)(?:/>|>(.*?)</c>)', rm.group(1), re.S):
                    attrs, inner = cm.group(1) or "", cm.group(2) or ""
                    tm = re.search(r't="([^"]*)"', attrs)
                    tp = tm.group(1) if tm else ""
                    refm = re.search(r'r="([A-Z]+)\d+"', attrs)
                    col = 0
                    if refm:
                        for ch in refm.group(1):
                            col = col * 26 + (ord(ch) - 64)
                        col -= 1
                    t = re.search(r"<t[^>]*>(.*?)</t>", inner, re.S)
                    v = re.search(r"<v>(.*?)</v>", inner, re.S)
                    if t is not None:
                        val = html.unescape(t.group(1))
                    elif v is not None:
                        vv = v.group(1)
                        if tp == "s":
                            try:
                                val = shared[int(vv)]
                            except Exception:
                                val = vv
                        else:
                            val = html.unescape(vv)
                    else:
                        val = ""
                    cells[col] = str(val)
                if cells and any(str(x).strip() for x in cells.values()):
                    rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
            if rows:
                out[html.unescape(sname)] = rows
    except Exception:
        return {}
    return out

def _text_problem(name, low, txt):
    """P0-2: csv/json/md/txt/yaml members need real content, not 25-byte dummy rows."""
    if low.endswith(".csv"):
        rows = [r for r in csv.reader(io.StringIO(txt)) if any(str(c).strip() for c in r)]
        if len(rows) < 3:
            return name + ": CSV needs a header row and at least 2 data rows (found " + str(len(rows)) + " row(s))"
        if max(len(r) for r in rows) < 2:
            return name + ": CSV has fewer than 2 columns"
        for r in rows:
            for c in r:
                if _placeholder_hit(c):
                    return name + ": placeholder/dummy value in CSV: " + str(c)[:40]
        header = [str(c).strip() for c in rows[0]]
        data = rows[1:]
        width = max(len(r) for r in rows)
        filler_cells = 0
        for i, r in enumerate(data, 2):
            cells = [str(c) for c in r]
            fill = sum(1 for c in cells if _is_filler(c)) + (width - len(cells))
            filler_cells += fill
            if fill >= width:
                return name + ": unfilled template — data row " + str(i) + " has only '--'/empty cells"
        if width and filler_cells * 100 >= width * len(data) * 70:
            return (name + ": unfilled template — " + str(filler_cells) + " of " + str(width * len(data))
                    + " data cells are '--'/empty (values were not computed)")
        for j, h in enumerate(header):
            hl = h.strip().lower()
            if not hl or not _NUMERIC_HEADER_RE.search(hl):
                continue
            vals = [str(r[j]).strip() for r in data if j < len(r)]
            if vals and all(_is_filler(v) for v in vals):
                return name + ": numeric column '" + hl + "' has no computed values (all '--'/empty)"
        return None
    if low.endswith(".json"):
        try:
            obj = json.loads(txt)
        except Exception as exc:
            return name + ": not valid JSON (" + str(exc)[:60] + ")"
        leaves = []
        empties = 0

        def _walk(o):
            nonlocal empties
            if isinstance(o, dict):
                if not o:
                    empties += 1
                for k in o:
                    _walk(o[k])
            elif isinstance(o, list):
                if not o:
                    empties += 1
                for v in o:
                    _walk(v)
            else:
                leaves.append(o)

        _walk(obj)
        if not leaves or (len(leaves) < 2 and len(txt.strip()) < 80):
            return name + ": JSON has too little content (dummy/placeholder)"
        for leaf in leaves:
            if _placeholder_hit(leaf):
                return name + ": placeholder value in JSON: " + str(leaf)[:40]
        substantive = 0
        for leaf in leaves:
            if leaf is None:
                continue
            if isinstance(leaf, bool):
                substantive += 1
                continue
            if isinstance(leaf, (int, float)):
                if leaf != 0:
                    substantive += 1
                continue
            if not _is_filler(leaf):
                substantive += 1
        if substantive < 2:
            return (name + ": JSON has no computed values (empty objects/lists: " + str(empties)
                    + ", zero/blank leaves: " + str(len(leaves) - substantive) + ")")
        return None
    if low.endswith((".md", ".txt")):
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        body = "\n".join(lines)
        if len(body) < 120 or len(lines) < 3:
            return name + ": too short to be a real document (" + str(len(body)) + " chars, " + str(len(lines)) + " line(s))"
        if _PLACEHOLDER_RE.search(body.lower()) or _WORD_RE.search(body.lower()):
            return name + ": placeholder text in document"
        brackets = _BRACKET_PLACEHOLDER_RE.findall(body)
        if brackets:
            return (name + ": unfilled template placeholder(s) in document: " + ", ".join(brackets[:6])
                    + " — replace every bracketed placeholder with the actual value")
        return None
    if low.endswith((".yaml", ".yml")):
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        body = "\n".join(lines)
        if len(body) < 80 or len(lines) < 3:
            return name + ": too short to be a real YAML file (" + str(len(body)) + " chars, " + str(len(lines)) + " line(s))"
        if _PLACEHOLDER_RE.search(body.lower()) or _WORD_RE.search(body.lower()):
            return name + ": placeholder text in YAML"
        return None
    return None

_DOC_EXTS = (".docx", ".pdf", ".xlsx", ".xls", ".dxf", ".csv")
_DOC_SKIP_DIRS = frozenset({"output", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_SUPERSEDED_RE = re.compile(r"(superseded|cancelled|canceled|non[ _-]?adopted|obsolete|void)", re.I)
_FILE_EXT_TOKENS = frozenset({"docx", "pdf", "xlsx", "xls", "dxf", "csv", "md", "txt", "doc"})

def _norm_key(name):
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower()).strip("_")


def _col(header, exact=(), contains=()):
    norm = [_norm_key(h) for h in header]
    for want in exact:
        if want in norm:
            return norm.index(want)
    for i, h in enumerate(norm):
        if any(k in h for k in contains):
            return i
    return -1


def _documents(root):
    docs = []
    if not root or not os.path.isdir(root):
        return docs
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in files:
            if fn.lower() == "task.md":
                continue
            if os.path.splitext(fn)[1].lower() in _DOC_EXTS:
                docs.append(fn)
    return docs

def _doc_tokens(text):
    return [t for t in re.split(r"[^a-z0-9]+", str(text).lower())
            if t and t not in _FILE_EXT_TOKENS]

def _match_document(citation, docs):
    """The task document file a register 'document' cell names (token overlap), or None."""
    cite = _doc_tokens(citation)
    if not cite:
        return None
    cset = set(cite)
    best, best_score = None, 0.0
    for fn in docs:
        ftoks = set(t for t in re.split(r"[^a-z0-9]+", os.path.splitext(fn)[0].lower()) if t)
        if not ftoks:
            continue
        shared = len(cset & ftoks)
        if shared == 0:
            continue
        full = shared == len(cset)
        score = 1.0 if full else (shared / float(len(cset)) if shared >= 2 else 0.0)
        if score < 0.5:
            continue
        superseded = bool(_SUPERSEDED_RE.search(fn))
        if full and not superseded:
            return fn
        if score > best_score:
            best, best_score = fn, score
    return best

def _doc_code(fn):
    """Short code at the start of a document filename (e.g. AB_12_... -> 'AB 12')."""
    stem = os.path.splitext(fn)[0]
    toks = [t for t in re.split(r"[_\s]+", stem) if t]
    keep = []
    for i, t in enumerate(toks):
        nxt_numeric = i + 1 < len(toks) and bool(re.search(r"\d", toks[i + 1]))
        if re.search(r"\d", t) or (t.isupper() and len(t) <= 4 and (not keep or nxt_numeric)):
            keep.append(t)
        else:
            break
    return " ".join(keep) if keep else stem

def _current_doc_codes(docs):
    codes = []
    for d in sorted(docs):
        if _SUPERSEDED_RE.search(d):
            continue
        code = _doc_code(d)
        if code and code not in codes:
            codes.append(code)
    return codes

_REGISTER_HELP_GENERIC = (
    "hard requirement missing from the register → its families do not count; a "
    "superseded/cancelled/non-adopted document as authority fails the register. Keep the columns and "
    "row order your template defines — one row per requirement you applied, with the governing "
    "document code (never SPEC), its clause/section/table, the value with units and what it binds"
)


def _register_check(tables):
    problems = []
    docs = _documents(task_root)
    codes = _current_doc_codes(docs)
    for name, rows in tables.items():
        if not rows:
            continue
        header = rows[0]
        di = _col(header, ("document", "doc", "document_id", "source_doc"), ("document",))
        cl = _col(header, ("clause", "clause_no", "clause_id", "section", "source_clause"), ("clause",))
        if di < 0 or cl < 0:
            continue
        norm = [_norm_key(h) for h in header]
        if not any(k in norm for k in ("requirement", "value", "items_bound")):
            continue
        data = [r for r in rows[1:] if any(str(c).strip() for c in r)]
        notes = []
        if len(data) < 3:
            notes.append("only " + str(len(data)) + " requirement row(s)")
        width = len(header)
        ii = _col(header, ("id", "no", "req_id"))
        unmatched, superseded, shifted = [], [], []
        for idx, r in enumerate(data, 2):
            doc = str(r[di]).strip() if di < len(r) else ""
            clause = str(r[cl]).strip() if cl < len(r) else ""
            idv = str(r[ii]).strip() if 0 <= ii < len(r) else ""
            if len(r) < width or (ii >= 0 and docs and _match_document(idv, docs) is not None
                                  and _match_document(doc, docs) is None):
                shifted.append(str(idx))
                continue
            if _is_filler(doc) or _is_filler(clause):
                notes.append("row " + str(idx) + " has no document/clause citation")
                continue
            if not docs:
                continue
            match = _match_document(doc, docs)
            if match is None:
                unmatched.append(str(idx) + ":" + doc[:40])
            elif _SUPERSEDED_RE.search(match):
                superseded.append(str(idx) + ":" + doc[:40] + " -> " + match[:60])
        if shifted:
            notes.append("row(s) " + ", ".join(shifted[:6]) + " are shifted — the id column is missing "
                         "(row order is id,document,clause,requirement,value,items_bound; put the id first)")
        if unmatched:
            notes.append("row(s) " + ", ".join(unmatched[:6])
                         + " cite a document that matches no task document file")
        if superseded:
            notes.append("row(s) " + ", ".join(superseded[:4])
                         + " cite a superseded/cancelled document — cite the current revision instead")
        if docs:
            cited = []
            for r in data:
                doc = str(r[di]).strip() if di < len(r) else ""
                if _is_filler(doc):
                    continue
                m2 = _match_document(doc, docs)
                if m2 is not None and not _SUPERSEDED_RE.search(m2):
                    code = _doc_code(m2)
                    if code not in cited:
                        cited.append(code)
            if len(cited) < min(3, len(_current_doc_codes(docs))):
                notes.append("cites only " + str(len(cited)) + " current task document(s)"
                             + (" (" + ", ".join(cited[:4]) + ")" if cited else "")
                             + " — the register is scored on recall: add one row per requirement you "
                               "applied, with the governing document code, clause and value")
        if notes:
            # P0-7c: one combined line per file; P0-8: the help is the compressed hard-row table.
            problems.append(name + ": " + "; ".join(notes) + " — " + _REGISTER_HELP_GENERIC)
    return problems

def _register_info(tables):
    """Row count and current document codes cited by the register (shown in the passed prompt)."""
    docs = _documents(task_root)
    for name, rows in tables.items():
        if not rows:
            continue
        header = rows[0]
        di = _col(header, ("document", "doc", "document_id", "source_doc"), ("document",))
        if di < 0:
            continue
        norm = [_norm_key(h) for h in header]
        if not any(k in norm for k in ("requirement", "value", "items_bound")):
            continue
        data = [r for r in rows[1:] if any(str(c).strip() for c in r)]
        cited = []
        for r in data:
            doc = str(r[di]).strip() if di < len(r) else ""
            if _is_filler(doc) or not docs:
                continue
            match = _match_document(doc, docs)
            if match is None or _SUPERSEDED_RE.search(match):
                continue
            code = _doc_code(match)
            if code not in cited:
                cited.append(code)
        return {"file": name.split("[")[0], "rows": len(data), "documents": cited}
    return {}


def _cross_checks(tables, task_root=None):
    try:
        return _register_check(tables)
    except Exception as exc:
        return ["register check failed: " + str(exc)[:100]]

# --- P0-15: general deliverable integrity (no task names or values) ----------------------------
# 1) A CAD member must hold geometry: an empty DXF (SECTION/ENTITIES with no entity) parsed cleanly
#    and passed the old check.
# 2) Value provenance advisory: code-like tokens a deliverable introduces (e.g. "WIDGET-Q", "24/6")
#    that appear in no task document are reported back so the model checks the source catalogue or
#    table instead of inventing a designation.
_CODE_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]*[-/][A-Za-z0-9][A-Za-z0-9/-]*|\d+/\d+)$")
_CODE_STOP = frozenset({"n/a", "na", "none", "tbd", "tba", "todo", "true", "false", "yes", "no"})
_REF_SKIP_DIRS = frozenset({"output", ".git", "__pycache__", "node_modules", ".venv", "venv",
                            "submission_files", "artifacts"})
_REF_TEXT_EXTS = (".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml", ".dxf", ".py")

def _ref_corpus(root, limit_chars=6000000, pdf_limit=200000):
    """Lower-cased text of the task's own documents, for the deliverable-code provenance check."""
    parts, total = [], 0
    if not root or not os.path.isdir(root):
        return ""
    pdfs = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in _REF_SKIP_DIRS]
        for fn in sorted(files):
            low = fn.lower()
            p = os.path.join(cur, fn)
            try:
                if os.path.getsize(p) > 4 * 1024 * 1024:
                    continue
            except OSError:
                continue
            txt = ""
            try:
                if low.endswith(_REF_TEXT_EXTS):
                    with open(p, "r", encoding="utf-8", errors="replace") as fh:
                        txt = fh.read(600000)
                elif low.endswith(".docx"):
                    zz = zipfile.ZipFile(p)
                    raw = zz.read("word/document.xml").decode("utf-8", "replace")
                    txt = html.unescape(re.sub(r"<[^>]+>", " ", raw))
                elif low.endswith(".xlsx"):
                    zz = zipfile.ZipFile(p)
                    for nm in zz.namelist():
                        if nm.startswith("xl/") and nm.endswith(".xml"):
                            raw = zz.read(nm).decode("utf-8", "replace")
                            txt += " " + html.unescape(re.sub(r"<[^>]+>", " ", raw))[:200000]
                elif low.endswith(".pdf"):
                    pdfs.append(p)
            except Exception:
                continue
            if txt:
                parts.append(txt)
                total += len(txt)
                if total >= limit_chars:
                    break
        if total >= limit_chars:
            break
    if pdfs and total < limit_chars and pdf_limit > 0:
        try:
            import pdfplumber
        except Exception:
            pdfplumber = None
        if pdfplumber is not None:
            space = pdf_limit
            for p in pdfs[:6]:
                if space <= 0:
                    break
                try:
                    with pdfplumber.open(p) as pdf:
                        for page in pdf.pages[:30]:
                            t = page.extract_text() or ""
                            parts.append(t)
                            space -= len(t)
                            if space <= 0:
                                break
                except Exception:
                    continue
    return "\n".join(parts).lower()

def _code_tokens(values):
    cnt = {}
    for val in values:
        s = str(val).strip()
        if not s or len(s) > 40:
            continue
        for tok in re.split(r"[\s,;()\[\]]+", s):
            t = tok.strip(".")
            if not (3 <= len(t) <= 16) or not _CODE_TOKEN_RE.match(t):
                continue
            if not (any(ch.isupper() for ch in t) or any(ch.isdigit() for ch in t)):
                continue
            if t.lower() in _CODE_STOP:
                continue
            cnt[t] = cnt.get(t, 0) + 1
    return cnt

def _unverified_codes(values, root):
    toks = _code_tokens(values)
    if not toks:
        return []
    corpus = _ref_corpus(root)
    if not corpus:
        return []
    miss = [(t, n) for t, n in toks.items() if t.lower() not in corpus]
    miss.sort(key=lambda x: (-x[1], x[0]))
    return [t for t, _ in miss][:10]

def check():
    if not zipfile.is_zipfile(zip_path):
        res["invalid"].append("not a zip archive")
        return
    csv_tables = {}
    xlsx_tables = {}
    member_text = []
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    for name in members:
        cands = [n for n in names if n == name or n.endswith("/" + name)]
        if not cands:
            res["missing"].append(name)
            continue
        data = z.read(cands[0])
        res["members"][name] = len(data)
        if not data:
            res["invalid"].append(name + ": empty file")
            continue
        low = name.lower()
        if low.endswith((".xlsx", ".docx", ".pptx")):
            inner = {"xlsx": "xl/workbook.xml", "docx": "word/document.xml", "pptx": "ppt/presentation.xml"}[low.rsplit(".", 1)[-1]]
            try:
                zz = zipfile.ZipFile(io.BytesIO(data))
                if inner not in zz.namelist():
                    res["invalid"].append(name + ": file missing " + inner)
            except Exception:
                res["invalid"].append(name + ": not a real workbook (File is not a zip file)")
            else:
                if low.endswith(".xlsx"):
                    try:
                        import openpyxl

                        def _has_data_rows(ws):
                            for i, row in enumerate(ws.iter_rows(values_only=True)):
                                if i == 0:
                                    continue
                                for cell in row:
                                    if cell is not None and str(cell).strip() != "":
                                        return True
                            return False

                        def _has_placeholder(ws):
                            for i, row in enumerate(ws.iter_rows(values_only=True)):
                                if i == 0:
                                    continue
                                for cell in row:
                                    if cell is None:
                                        continue
                                    val = str(cell).strip().lower()
                                    if (val in ("tbd", "tba", "placeholder", "representative", "pending")
                                            or "placeholder" in val or "representative value" in val
                                            or re.search(r"\btbd\b", val)):
                                        return True
                            return False

                        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
                        try:
                            for ws in wb.worksheets:
                                for row in ws.iter_rows(values_only=True):
                                    for cell in row:
                                        if isinstance(cell, str) and cell.strip():
                                            member_text.append(cell)
                        except Exception:
                            pass
                        if not wb.sheetnames:
                            res["invalid"].append(name + ": workbook has no sheets")
                        else:
                            empty = [ws.title for ws in wb.worksheets if not _has_data_rows(ws)]
                            if empty:
                                # Cached-value read shows None for uncached formulas: re-check with
                                # data_only=False so a formula row is not reported as empty.
                                wb2 = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=False)
                                empty = [ws.title for ws in wb2.worksheets
                                         if ws.title in empty and not _has_data_rows(ws)]
                            if empty:
                                res["invalid"].append(name + ": empty sheet(s) with no data rows: "
                                                      + ", ".join(empty[:12]))
                            else:
                                ph = [ws.title for ws in wb.worksheets if _has_placeholder(ws)]
                                if ph:
                                    res["invalid"].append(name + ": placeholder/TBD values in sheet(s): "
                                                          + ", ".join(ph[:12]))
                    except ImportError:
                        pass
                    except Exception as exc:
                        res["invalid"].append(name + ": workbook failed to open (" + str(exc)[:80] + ")")
                    try:
                        for _sname, _srows in _xlsx_book_tables(data).items():
                            xlsx_tables[name + "[" + _sname + "]"] = _srows
                    except Exception:
                        pass
        elif low.endswith(".pdf"):
            if data[:5] != b"%PDF-" or data.rstrip()[-5:] != b"%%EOF":
                res["invalid"].append(name + ": not a valid PDF (header/trailer)")
        elif low.endswith(".dxf"):
            try:
                import ezdxf
                doc = ezdxf.read(io.StringIO(data.decode("utf-8", "replace")))
                if doc.audit().has_errors:
                    res["invalid"].append(name + ": DXF audit found errors")
                else:
                    try:
                        n_ent = sum(len(list(layout)) for layout in doc.layouts)
                    except Exception:
                        n_ent = 0
                    if n_ent == 0:
                        res["invalid"].append(name + ": DXF has no entities — the drawing is empty; "
                                                          "draw the geometry the instruction names")
            except ImportError:
                if b"SECTION" not in data:
                    res["invalid"].append(name + ": not a DXF (no SECTION)")
                else:
                    txt_dxf = data.decode("utf-8", "replace").replace("\r", "")
                    mm = re.search(r"ENTITIES\s*\n(.*?)\n\s*0\s*\n\s*ENDSEC", txt_dxf, re.S)
                    body = mm.group(1).strip() if mm else ""
                    if not mm or not body:
                        res["invalid"].append(name + ": DXF has no entities — the drawing is empty; "
                                                          "draw the geometry the instruction names")
            except Exception as exc:
                res["invalid"].append(name + ": not a valid DXF (" + str(exc)[:80] + ")")
        elif low.endswith((".csv", ".json", ".md", ".txt", ".yaml", ".yml")):
            txt = data.decode("utf-8", "replace")
            problem = _text_problem(name, low, txt)
            if problem:
                res["invalid"].append(problem)
            if low.endswith(".csv"):
                try:
                    csv_tables[name] = [r for r in csv.reader(io.StringIO(txt))
                                        if any(str(c).strip() for c in r)]
                    member_text.extend(str(c) for r in csv_tables[name] for c in r)
                except Exception:
                    pass
    res["invalid"].extend(_cross_checks(csv_tables, task_root))
    # P0-16: a register held in a workbook sheet is checked by the same register rules as a CSV
    # register. One sheet per workbook: the one named Register, else the workbook's first sheet
    # (the sheet a grader reads for a register). Other cross-file checks stay on the CSV tables.
    xreg = {}
    _by_file = {}
    for _k in xlsx_tables:
        _fn, _sep, _sn = _k.partition("[")
        _by_file.setdefault(_fn, []).append((_sn.rstrip("]"), _k))
    for _fn, _items in _by_file.items():
        _pick = next((k for sn, k in _items if sn.strip().lower() == "register"), _items[0][1])
        xreg[_pick] = xlsx_tables[_pick]
    try:
        res["invalid"].extend(_register_check(xreg))
    except Exception as exc:
        res["invalid"].append("register check failed: " + str(exc)[:100])
    try:
        reg_tables = dict(csv_tables)
        reg_tables.update(xreg)
        res["register_info"] = _register_info(reg_tables)
    except Exception:
        res["register_info"] = {}
    try:
        res["unverified"] = _unverified_codes(member_text, task_root)
    except Exception:
        res["unverified"] = []

try:
    check()
except Exception as exc:
    res["invalid"].append("zip check failed: " + str(exc)[:120])
# P0-10b: the exec tool clips output over 4,500 chars (head + tail), which cut the PLE_ZIP_CHECK
# line in half on a skeleton archive (5,229 chars at call 28 -> "check returned no result" and 12
# calls lost). Keep the line small: at most 8 problems (the register help stays whole), and drop
# items from the end until the JSON fits under 4,000 chars.
_inv = [str(x) for x in res.get("invalid", [])]
res["invalid_total"] = len(_inv)
res["invalid"] = _inv[:8]
_s = json.dumps(res, ensure_ascii=False)
while len(_s) > 4000 and len(res["invalid"]) > 1:
    res["invalid"] = res["invalid"][:-1]
    _s = json.dumps(res, ensure_ascii=False)
print("PLE_ZIP_CHECK=" + _s)
'''


def _zip_check_script(path: str, members: list[str], task_root: str | None = None) -> str:
    return (_ZIP_CHECK_TEMPLATE.replace("__ZIP_PATH__", repr(path))
            .replace("__MEMBERS__", repr(list(members)))
            .replace("__TASK_ROOT__", repr(task_root) if task_root else "None"))


def _extract_zip_check(result) -> dict | None:
    if not isinstance(result, dict):
        return None
    text = str(result.get("output") or "")
    for line in text.splitlines():
        if line.strip().startswith(_ZIP_CHECK_MARKER):
            try:
                return json.loads(line.strip()[len(_ZIP_CHECK_MARKER):])
            except ValueError:
                return None
    return None


async def _refresh_zip_check(session, tools, parsed: dict) -> None:
    """Check a written .zip deliverable against the members and formats its instruction names."""
    state = _zip_state(session)
    if not SUBMISSION_CHECK:
        return
    zip_paths = [path for path in parsed.get("deliverables", [])
                 if str(path).lower().endswith(".zip") and _is_written(session, path)]
    required = _required_zip_members(getattr(session, "instruction", "") or "", zip_paths)
    if not zip_paths or not required:
        state["checked"], state["problems"], state["report"], state["advisories"] = False, [], {}, []
        return
    problems: list[str] = []
    advisories: list[str] = []
    report: dict[str, dict] = {}
    task_root = getattr(tools, "project_root", None)
    for path in zip_paths:
        script = _zip_check_script(path, required.get(path) or [], task_root=task_root)
        command = "python3 -c " + shlex.quote(script)
        try:
            result = await tools.run("exec", {"command": command, "timeout_sec": 120})
        except Cancelled:
            raise
        except Exception as exc:
            problems.append(f"{posixpath.basename(path)}: check could not run ({type(exc).__name__})")
            continue
        payload = _extract_zip_check(result)
        if payload is None:
            problems.append(f"{posixpath.basename(path)}: check returned no result")
            continue
        report[path] = payload
        unv = payload.get("unverified")
        if isinstance(unv, list) and unv:
            advisories.append(f"{posixpath.basename(path)}: " + ", ".join(str(x) for x in unv[:6]))
        # first: a file the grader cannot parse makes every other fix worthless
        problems.extend(await _contract_problems(session, tools, path))
        for name in payload.get("missing", []):
            problems.append(f"{name} missing from {posixpath.basename(path)}")
        for item in payload.get("invalid", []):
            problems.append(str(item))
    state["checked"] = True
    state["report"] = report
    state["problems"] = problems
    state["advisories"] = advisories


def _tool_error_signature(name: str, result) -> str:
    if not isinstance(result, dict):
        return ""
    text = str(result.get("output") or result.get("message") or result.get("error") or "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1] if lines else ""
    low = (tail + " " + str(result.get("error") or "")).lower()
    failed = result.get("ok") is False or any(
        k in low for k in ("not found", "traceback", "error", "no such"))
    if not failed:
        return ""
    return name + ": " + (re.sub(r"\s+", " ", tail)[:120] or str(result.get("error") or "failure"))


def _pivot_prompt(signature: str) -> str:
    return (
        "The same failure has just happened twice in a row (" + signature[:120] + "). Do not retry that "
        "approach again: switch to a different source document or parsing method, or proceed with the "
        "numbers you already have, and write the deliverable with real computed values."
    )


def _zip_fix_prompt(problems: list[str], model_calls: int, regressed: list[str] | None = None,
                    reg_file: str | None = None) -> str:
    left = max(0, MAX_MODEL_CALLS - model_calls)
    # P0-9: compressed (1,445 -> ~950 chars) — two consecutive zip messages in P0-8d pushed the
    # input to 31,922/32,768 tokens and calls 18-20 were cut off before they could edit anything.
    # P0-11: a problem that had been fixed and came back after the last edit is marked REGRESSION;
    # the fix must edit the named rows in place, never rebuild a whole CSV (4th smoke call 20).
    reg = ("REGRESSION — your last edit brought back a problem that was already fixed: "
           + "; ".join(str(r)[:160] for r in (regressed or [])[:2]) + ". Undo that edit or fix only it. "
           if regressed else "")
    # Only a task that has a register hears about one, under the name its own file has.
    reg_sentence = ""
    if reg_file or any("register" in str(p).lower() for p in problems):
        reg_sentence = ("For " + str(reg_file or "the requirements register") + " add one row for every "
                        "requirement you applied: take the document code (never SPEC), clause/section/table, the "
                        "value with units and what it binds from the task documents — a hard requirement "
                        "missing from the register forfeits every family it governs. ")
    return (
        "SUBMISSION CHECK FAILED — the archive is not a complete submission yet: "
        + "; ".join(problems[:8])
        + ". " + reg
        + f"Fix every item now ({left} model calls left) and rebuild the zip in the SAME exec call. "
          "Keep each fix SHORT — do NOT rewrite all the files in one large exec heredoc (it is cut off): "
          "Fix ONLY the files named above, one short call each — a small write_file patch (append=true for "
          "rows) or a python3 script under ~15 lines that reads the member, edits it and rebuilds "
          "output/submission.zip (zipfile) in the same call; an edit saved only to a temp folder is not "
          "inside the archive and is not graded. Patch only the named rows and keep every other row "
          "as it is: NEVER rebuild a whole table from another file. "
          "Real formats: xlsx=openpyxl, dxf=ezdxf, pdf=reportlab, "
          "csv/json/md=text. Replace every `--`/blank skeleton row and every empty JSON object or zero "
          "total with numbers you actually computed in python3. " + reg_sentence + "Use stdlib "
          "csv/json/zipfile + openpyxl; pandas is NOT installed."
    )


def _advisory_answer_prompt(advisories: list[str], model_calls: int) -> str:
    """P0-15: refuse an answer whose deliverables carry codes found in no task document."""
    left = max(0, MAX_MODEL_CALLS - model_calls)
    return (
        "Before you finish: these codes in your deliverables do not appear in any task document: "
        + "; ".join(str(a) for a in advisories[:4])
        + f". Confirm each one against the task's own documents or reference tables (a catalogue may "
          f"be a PDF) and correct any designation the documents do not list; you still have {left} "
          "model calls — read the source table, fix the deliverable and rebuild the archive in a "
          "short exec call, then finish."
    )


def _zip_passed_prompt(calls_left: int, register_info: dict | None = None,
                       advisories: list[str] | None = None) -> str:
    # 2026-12-22 밤샘 4차(페이블 지적): "PASSED"라는 말이 완료로 읽혀 모델이 멈췄다.
    # 형식·행 검사만 통과했다는 점과 아직 내용은 채점 전이라는 점을 분명히 한다.
    # P0-9: compressed (1,097 -> ~700 chars) for context headroom.
    reg = ""
    if isinstance(register_info, dict):
        rows = register_info.get("rows")
        docs = register_info.get("documents") or []
        fname = str(register_info.get("file") or "constraint_register.csv")
        if isinstance(rows, int) and rows < 10:
            tail = ("real document code, clause, requirement, value and items_bound "
                    "(stdlib csv/json/zipfile or openpyxl; pandas is NOT installed)."
                    if fname.lower().endswith(".csv") else
                    "governing document code, clause/section/table, value with units and what it binds, "
                    "in the columns your template defines (openpyxl for .xlsx; pandas is NOT installed).")
            reg = (f" Your {fname} has only {rows} row(s) citing {len(docs)} document(s) "
                   f"({', '.join(docs[:5]) or 'none'}): the register is scored on recall and a hard requirement "
                   "missing from it makes every family it governs not passed. Add one row for every "
                   "requirement you applied — " + tail)
    adv = ""
    if advisories:
        adv = (" VALUE CHECK: these codes in your deliverables appear in no task document — confirm "
               "each against the project's own tables or catalogue (and replace any designation that "
               "is not listed there): " + "; ".join(str(a) for a in advisories[:3]) + ".")
    return (
        "FORMAT CHECK PASSED — CONTENT NOT YET VERIFIED. Every named file is inside the archive and holds "
        "data rows, but the grader still checks the engineering values inside those files. Only values you "
        "actually computed with python3 in `exec` or `calculate` count: a CSV whose data rows are "
        "`--`/blank skeletons (an unfilled template) or a JSON of empty objects and zero totals is not a "
        "submission and scores zero; `--`/N/A is only for a cell a row genuinely does not use. "
        f"You still have {calls_left} model calls: fill the real computed values in every row of every "
        "table, keep the files consistent, rebuild the archive after each change, and do not "
        "stop while calls remain. Keep each change short (a write_file patch or a command under ~15 lines) "
        "so it is not cut off." + reg + adv
    )


def _zip_stale_prompt(problems: list[str], model_calls: int) -> str:
    """P0-8b: the archive gave the same problems as the previous check — the last edit never
    reached output/submission.zip (it was saved to a temp folder or the rebuild was skipped)."""
    left = max(0, MAX_MODEL_CALLS - model_calls)
    return (
        "SUBMISSION ARCHIVE UNCHANGED — the check still reports the same problems: "
        + "; ".join(str(p)[:90] for p in problems[:2])
        + ". An edit saved outside the archive (e.g. in submission_temp/) is not inside "
          "output/submission.zip and is not graded. In your next exec call, patch the member (append rows; "
          f"keep every existing row) AND rebuild the zip in the SAME script (zipfile.ZipFile(path, 'w')), "
          f"then the check runs again ({left} model calls left)."
    )


def _zip_answer_prompt(problems: list[str], model_calls: int) -> str:
    left = max(0, MAX_MODEL_CALLS - model_calls)
    return (
        "That cannot be your final answer: the submission archive has not passed the submission check: "
        + "; ".join(problems[:8])
        + f". Fix these now — you still have {left} model calls. Put the missing files into the archive in "
          "their real formats (openpyxl workbook for .xlsx, ezdxf for .dxf, PDF for .pdf) and rebuild it. "
          "Keep each fix short (a small write_file patch or a python3 script under ~15 lines; do not "
          "rewrite every file in one large exec heredoc) and let the check run again after each rebuild. "
          "Do not answer with prose only."
    )



def _truncated_tool_call_prompt(names: list[str] | None = None, repeat: int = 1,
                                remaining_tokens: int | None = None) -> str:
    """Recovery guidance when the output cap cut a tool call in the middle (never executed)."""
    used = ", ".join(names or []) or "a tool"
    again = " Your tool call was cut off again — " if repeat >= 2 else " "
    tail = ""
    if remaining_tokens is not None and remaining_tokens < LOW_CONTEXT_REMAINING:
        tail = (f" Only about {max(0, remaining_tokens)} tokens of context are left: do not send another "
                "long exec/heredoc. Patch the deliverables with short write_file calls (append=true, a few "
                "lines each) or a short command, then finish.")
    return (
        f"Your last reply hit the output limit in the middle of a tool call ({used}) and was cut off." + again
        + "The incomplete tool call was NOT executed. Do not resend it as one long call: split the work into "
        "short calls — write the file in parts with write_file (append=true for every later part, each part "
        "a few dozen lines), keep every exec command or heredoc short (under ~15 lines), and run it as a "
        "separate short call afterwards." + tail
    )


def _low_context_prompt(remaining_tokens: int) -> str:
    """P0-5b: guidance when the context window is nearly full (fewer than LOW_CONTEXT_REMAINING)."""
    return (
        f"CONTEXT IS NEARLY FULL (~{max(0, remaining_tokens)} tokens left of the {context_window()}-token "
        "window). Do NOT run another large exec heredoc or reprint a file. Make only short, targeted "
        "patches with write_file (append=true, a few lines each) or a short exec command (under ~10 lines), "
        "keep the chat reply to one or two sentences, and finish."
    )


# P0-9: context relief. P0-8d reached 31,922/32,768 input tokens at call 18, the output cap fell to its
# 512-token floor and calls 18-20 were cut off in the middle of a tool call (no edit landed). When the
# predicted next input passes `window - CONTEXT_RELIEF_TRIGGER`, older tool results (all but the last
# CONTEXT_RELIEF_KEEP tool messages) are shortened to a head + tail with a note; the model can re-run
# the command if it needs the content again.
CONTEXT_RELIEF_TRIGGER = 3500
CONTEXT_RELIEF_KEEP = 4
CONTEXT_RELIEF_MIN_CHARS = 1500
# P0-11: the ensure rounds run after the last model call, when the window is nearly full (4th smoke:
# ensure 1-3 at in 30,549/31,147/31,745 of 32,768 -> every tool call cut off at 2,118/819/512 tokens
# and the accepted-HYDRO fix never landed). ensure now applies a stronger relief before each chat:
# older assistant tool-call arguments (each exec heredoc is ~2,000 chars) are replaced with a short
# note and older tool results shrink to head+tail, keeping only the last ENSURE_RELIEF_KEEP of each.
ENSURE_RELIEF_KEEP = 2
ENSURE_RELIEF_MIN_CHARS = 300
CONTEXT_RELIEF_ARG_MIN_CHARS = 400
CONTEXT_RELIEF_NOTE = "\n…[older tool output shortened to free context — re-run the command if you need it again]\n"
CONTEXT_RELIEF_ARG_NOTE = "{\"note\": \"(older tool call arguments omitted to free context; re-run a short command if needed)\"}"


def _relieve_context(messages: list[dict], keep_recent: int = CONTEXT_RELIEF_KEEP,
                     min_chars: int = CONTEXT_RELIEF_MIN_CHARS, head: int = 500, tail: int = 300,
                     trim_arguments: bool = False) -> int:
    """Shorten older tool results in place; returns the estimated number of tokens freed.

    P0-11: with trim_arguments=True the arguments of older assistant tool calls are also replaced
    by a short valid JSON note (never truncated mid-string), keeping the last keep_recent calls.
    """
    tool_idx = [i for i, m in enumerate(messages)
                if isinstance(m, dict) and m.get("role") == "tool"]
    keep = set(tool_idx[-keep_recent:]) if keep_recent > 0 else set()
    freed = 0
    for i in tool_idx:
        if i in keep:
            continue
        content = str(messages[i].get("content") or "")
        if len(content) <= min_chars:
            continue
        new = content[:head] + CONTEXT_RELIEF_NOTE + (content[-tail:] if tail > 0 else "")
        freed += max(0, (len(content) - len(new)) // 4)
        messages[i]["content"] = new
    if trim_arguments:
        call_idx = [i for i, m in enumerate(messages)
                    if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")]
        keep_calls = set(call_idx[-keep_recent:]) if keep_recent > 0 else set()
        for i in call_idx:
            if i in keep_calls:
                continue
            for call in messages[i].get("tool_calls") or []:
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if not isinstance(args, str) or len(args) <= CONTEXT_RELIEF_ARG_MIN_CHARS:
                    continue
                freed += max(0, (len(args) - len(CONTEXT_RELIEF_ARG_NOTE)) // 4)
                fn["arguments"] = CONTEXT_RELIEF_ARG_NOTE
    return freed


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
    if not _missing_deliverables(parsed, session) and not _zip_problems(session):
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
    # P0-7b: a register hint added to the call-8 gate prompt changed the greedy trajectory so much that
    # the P0-7 smoke wrote one-row C2-only skeletons (valid 0.0). The gate prompt stays byte-identical
    # to P0-6; the register guidance goes only into the zip fix/passed prompts that follow a zip check.
    missing = _missing_deliverables(parsed, session)
    if not missing:
        problems = _zip_problems(session)
        return (
            f"STOP EXPLORING. You have used {model_calls} of {MAX_MODEL_CALLS} model calls and the "
            f"submission archive is still incomplete: {'; '.join(problems[:8])}. From now on you can only "
            "use write_file, exec, calculate, convert_units, check_constraints and lookup_reference. "
            "Fix every item RIGHT NOW: create the missing member files with write_file (text) or exec + "
            "python3 (openpyxl workbook, ezdxf drawing, PDF), put them inside the archive at its named "
            "path, and rebuild the zip. Do not answer with prose only. First write only the schema the "
            "instructions name for each deliverable (CSV header row, JSON keys, section headings), then "
            "fill in the values you computed; copy rented unit IDs exactly as written in the task documents "
            "(e.g. `FS-1200-A`, not `FS-1200`)."
        )
    return (
        f"STOP EXPLORING. You have used {model_calls} of {MAX_MODEL_CALLS} model calls and these named "
        f"deliverables still do not exist: {', '.join(missing[:5])}. From now on you can only use "
        "write_file, exec, calculate, convert_units, check_constraints and lookup_reference. Create a first "
        "COMPLETE version RIGHT NOW in this next reply: write_file for each text file (CSV, JSON, Markdown), "
        "and for an archive (.zip) write its member files with write_file under a folder next to the zip, "
        "then build the zip at the exact path with exec + python3 (zipfile). After the file exists you may "
        "read and improve it. Do not answer with prose only. First write only the schema the instructions "
        "name for each deliverable (CSV header row, JSON keys, section headings), then fill in the values "
        "you computed; copy rented unit IDs exactly as written in the task documents (e.g. `FS-1200-A`, "
        "not `FS-1200`)."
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
    if _out_of_time(session):
        return answer
    if not missing and not _zip_problems(session):
        return answer
    messages.append({"role": "assistant", "content": answer or "(no answer yet)"})
    offered = _gate_tools(tools.schemas()) or tools.schemas()
    for attempt in range(max(1, ENSURE_EXTRA_CALLS)):
        problems = _zip_problems(session)
        if missing:
            content = (
                "The task names these deliverables that do not exist yet: "
                + ", ".join(missing[:5])
                + ". Create them now — write_file for text files; for an archive (.zip) write the member files "
                  "with write_file and build the zip at the exact path with exec + python3 (zipfile) — then "
                  "reply with a one-paragraph summary."
            )
        else:
            content = (
                "The submission archive is still incomplete: " + "; ".join(problems[:8])
                + ". Fix every item now — create the missing member files in their real formats and rebuild "
                  "the archive at its exact path with exec + python3 (zipfile) — then reply with a one-paragraph summary."
            )
        messages.append({"role": "user", "content": content})
        # P0-11: ensure runs with the window nearly full (4th smoke: in 30,549 -> out cut at 2,118,
        # then 819, then 512; no edit landed). Free context first, then size the output cap to it.
        ensure_est = 0
        if getattr(client, "last_input_tokens", 0):
            ensure_est = next_input_estimate(client.last_input_tokens, client.last_output_tokens,
                                              getattr(client, "last_output_appended", True))
            if ensure_est > context_window() - CONTEXT_RELIEF_TRIGGER:
                freed = _relieve_context(messages, keep_recent=ENSURE_RELIEF_KEEP,
                                         min_chars=ENSURE_RELIEF_MIN_CHARS, head=200, tail=120,
                                         trim_arguments=True)
                if freed:
                    ensure_est = max(0, ensure_est - freed)
                    await session.log(f"ensure {attempt + 1} context relief: freed ~{freed} tokens "
                                      f"est_input={ensure_est}")
        try:
            reply = await client.chat(messages, offered,
                                      max_output_tokens=guarded_output_cap(ensure_est) if ensure_est else None)
        except (ModelError, Cancelled):
            break
        await _report_usage(session, client.model, reply)
        await _log_call(session, f"ensure {attempt + 1}", reply, gate=True)
        if reply.tool_calls and reply.finish_reason == "length":
            names = [call.name for call in reply.tool_calls]
            messages.append({"role": "assistant", "content": (reply.content or "").strip() or "(tool call cut off)"})
            remaining = (context_window() - reply.input_tokens) if reply.input_tokens else None
            messages.append({"role": "user", "content": _truncated_tool_call_prompt(names, 2, remaining)})
            await session.log(
                f"truncated tool call blocked at ensure {attempt + 1}: tools={names} out={reply.output_tokens}"
            )
            continue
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
        if not missing and not _zip_problems(session):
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


def _reader_message(session, parsed: dict, answer: str) -> str:
    """What the reviewer reads with the files: the answer, and what is honestly unfinished.

    Tool and call statistics stay in the run log. The reviewer of a memo is not their reader.
    """
    parts = [answer.strip()] if answer.strip() else []
    missing = [path for path in parsed["deliverables"] if not _is_written(session, path)]
    if not parts:
        written = ", ".join(session.written) if session.written else "none"
        parts.append(f"The work ended before a summary was written. Files delivered: {written}.")
    if missing:
        parts.append("Not delivered: " + ", ".join(missing[:5]) + ".")
    issues = _zip_problems(session)
    if issues:
        parts.append("Known defects in the package: " + "; ".join(issues[:8]) + ".")
    return "\n\n".join(parts)[:100_000]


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
    zip_issues = _zip_problems(session)
    if zip_issues:
        parts.append("Submission check: FAILED — " + "; ".join(zip_issues[:8]))
    elif _zip_state(session).get("checked"):
        parts.append("Submission check: ok")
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
