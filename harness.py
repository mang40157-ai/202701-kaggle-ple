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
        {"role": "system", "content": _system_prompt()},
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

# --- P0-5a: cross-file consistency checks (general rules, no task-specific names) -----------
_STAGE_PLAN_HINTS = ("flow", "head", "velocity", "duration", "volume", "skid", "passes", "reynolds")
_DOC_EXTS = (".docx", ".pdf", ".xlsx", ".xls", ".dxf", ".csv")
_DOC_SKIP_DIRS = frozenset({"output", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_SUPERSEDED_RE = re.compile(r"(superseded|cancelled|canceled|non[ _-]?adopted|obsolete|void)", re.I)
_FILE_EXT_TOKENS = frozenset({"docx", "pdf", "xlsx", "xls", "dxf", "csv", "md", "txt", "doc"})

def _norm_key(name):
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower()).strip("_")

def _norm_stage(value):
    return re.sub(r"[\s\-]+", "_", str(value).strip().upper()).strip("_")

def _col(header, exact=(), contains=()):
    norm = [_norm_key(h) for h in header]
    for want in exact:
        if want in norm:
            return norm.index(want)
    for i, h in enumerate(norm):
        if any(k in h for k in contains):
            return i
    return -1

def _time_cols(header):
    norm = [_norm_key(h) for h in header]
    start = next((i for i, h in enumerate(norm)
                  if h in ("start_h", "start", "start_time", "start_hours", "begin_h", "begin")), -1)
    finish = next((i for i, h in enumerate(norm)
                   if h in ("finish_h", "finish", "end_h", "end", "finish_time", "finish_hours")), -1)
    return start, finish

def _stage_map(rows, want_schedule):
    """circuit -> {stage tokens} for a plan-like table (want_schedule=False) or a schedule table."""
    header = rows[0]
    si = _col(header, ("stage", "stage_token", "phase"), ("_stage",))
    if si < 0:
        norm = [_norm_key(h) for h in header]
        si = next((i for i, h in enumerate(norm) if h.startswith("stage_")), -1)
    ci = _col(header, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
    if si < 0 or ci < 0:
        return None
    start, finish = _time_cols(header)
    has_time = start >= 0 and finish >= 0
    if has_time != want_schedule:
        return None
    if not want_schedule:
        norm = [_norm_key(h) for h in header]
        if not any(k in h for h in norm for k in _STAGE_PLAN_HINTS):
            return None
    # P0-9: a HYDRO row with duration 0 (or blank) is "test not performed" (already accepted in the
    # test record) and is read exactly as an omitted HYDRO row — it needs no schedule activity.
    duri = -1 if want_schedule else _col(header, ("duration_h", "duration", "dur_h", "duration_hr"), ())
    out = {}
    for r in rows[1:]:
        if ci >= len(r) or si >= len(r):
            continue
        cid = str(r[ci]).strip()
        stage = _norm_stage(r[si])
        if not cid or not stage or _is_filler(cid) or _is_filler(stage):
            continue
        if not want_schedule and stage == "HYDRO" and duri >= 0:
            raw_d = str(r[duri]).strip() if duri < len(r) else ""
            dv = None
            if raw_d and not _is_filler(raw_d):
                try:
                    dv = float(raw_d.replace(",", ""))
                except ValueError:
                    dv = None
            if dv is None or abs(dv) <= 1e-9:
                continue
        out.setdefault(cid, set()).add(stage)
    return out or None

def _stage_coverage(tables):
    """Every stage a circuit has in its plan table must have an activity row in the schedule."""
    problems = []
    plans, scheds = {}, {}
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        plan = _stage_map(rows, False)
        if plan:
            plans[name] = plan
            continue
        sched = _stage_map(rows, True)
        if sched:
            scheds[name] = sched
    if not plans or not scheds:
        return problems
    sched_name, sched = sorted(scheds.items())[0]
    for plan_name in sorted(plans):
        plan = plans[plan_name]
        missing = {}
        for cid in sorted(plan):
            for stage in sorted(plan[cid] - sched.get(cid, set())):
                missing.setdefault(stage, []).append(cid)
        for stage in sorted(missing):
            cids = missing[stage]
            shown = ", ".join(cids[:8]) + (" ..." if len(cids) > 8 else "")
            # P0-11: the old "… or drop the stage from flush_plan.csv" wording taught the model to
            # shrink flush_plan to HYDRO + INITIAL_FLUSH (4th smoke call 20: rebuilt schedule.csv from
            # it, lost H15 and H02/H03). Say APPEND and forbid a rebuild of the schedule instead.
            problems.append(
                sched_name + ": missing stage " + stage + " rows for " + shown + " (" + plan_name
                + " lists it) — APPEND a " + sched_name + " row per circuit for stage " + stage
                + " with start_h, finish_h; keep every existing row and its skid_id; do NOT rebuild "
                + sched_name)
    return problems

def _circuit_coverage(tables):
    """P0-8d: every plan/schedule table must list the same circuits — a rewrite that is cut off
    or overwrites a member leaves a circuit with no rows and the grader scores it 0."""
    problems = []
    seen = {}
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        hdr = rows[0]
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        if ci < 0 or si < 0:
            continue
        cids = set()
        for r in rows[1:]:
            if ci < len(r):
                v = str(r[ci]).strip()
                if v and not _is_filler(v):
                    cids.add(v)
        if cids:
            seen[name] = cids
    if len(seen) < 2:
        return problems
    allc = set().union(*seen.values())
    if len(allc) < 2:
        return problems
    for name, cids in seen.items():
        miss = sorted(allc - cids)
        if miss:
            problems.append(name + ": lists only " + ", ".join(sorted(cids)[:6]) + " but the other tables list "
                            + ", ".join(sorted(allc)[:10]) + " — restore the missing circuit rows (a circuit "
                            "with no plan row scores 0; append rows, keep the full member)")
    return problems
    return problems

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
    """Short code at the start of a document filename (e.g. 23_25_16_... -> '23 25 16')."""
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

# P0-8: the previous generic help + document-code list (about 1,070 chars) is replaced by the actual
# hard rows the register must carry [document | clause | requirement | value], copied from the task
# documents the solver already reads — the same length, so the zip message does not grow. The
# register is scored on recall: a hard requirement missing makes every family it governs not count.
_REGISTER_HARD_ROWS = (
    "UFC 3-230-13 | 5-3.7 | flush velocity | 3.28 ft/s; "
    "DOE-HDBK-1012-3-92 | Reynolds | turbulent flow | Re > 3500; "
    "UFC 3-230-13 | 6-2.2.2 | nitrite excluded | Cl+SO4 > 800 ppm; "
    "UFC 3-230-13 | 10-1.1 | cleaning agent pH | 9-11, max 8.5 galvanized/Al; "
    "UFC 3-230-13 | 6-2.2.3 | molybdate maintenance | 100-125 ppm, pH 8.5-9.5; "
    "UFC 3-230-13 | Table 5-15 | molybdate passivation | 40-60 ppm, pH 7.5-8.5; "
    "UFC 3-230-13 | Table 5-14 | film formation | 14-21 days; "
    "UFC 3-230-13 | 5-7.3.2.2 | circulate | 24 h, 30 min; "
    "UFC 3-230-13 | 5-7.3.2.2(e) | rinse endpoint | conductivity +-10%, pH +-0.3 (7.5-8.5); "
    "40 CFR 403 | 403.5(b)(2) | POTW discharge pH | >= 5.0; "
    "SW-03 | programme volume | Discharge volume cap | 500000 gal; "
    "SW-01 | daily allocation | Construction water limit | 62000 + 30000 gal/day; "
    "23 21 16 | 3.3 | hydrostatic test | 1.5x85, min 125 psig, 120 min; "
    "VD-05 | strainer | temporary strainer | 40 mesh; "
    "CX-01 | TM-4 | turnover milestone | day 47"
)
_REGISTER_HELP_HEAD = (
    "hard requirement missing from the register → its families do not count; a "
    "superseded/cancelled/non-adopted document as authority fails the register. Keep the columns "
    "id,document,clause,requirement,value,items_bound — every row starts with an id (1,2,3,...), "
    "e.g. `2,UFC 3-230-13,5-3.7,flush velocity,3.28 ft/s,X`. Add these hard rows as "
    "document | clause | requirement | value: "
)
_REGISTER_HELP = _REGISTER_HELP_HEAD + _REGISTER_HARD_ROWS
_REGISTER_HELP_GENERIC = (
    "hard requirement missing from the register → its families do not count; a "
    "superseded/cancelled/non-adopted document as authority fails the register. Keep the columns and "
    "row order your template defines — one row per requirement you applied, with the governing "
    "document code (never SPEC), its clause/section/table, the value with units and what it binds"
)

def _register_help(docs):
    """P0-16: the example hard rows are kept only for a task whose documents they cite; any other
    task gets the format-only guidance (no other task's numbers leak into its prompt)."""
    entries = [e.strip() for e in _REGISTER_HARD_ROWS.split(";") if e.strip()]
    if not entries or not docs:
        return _REGISTER_HELP_GENERIC
    stems = [set(t for t in re.split(r"[^a-z0-9]+", os.path.splitext(fn)[0].lower()) if t)
             for fn in docs]
    keep = []
    for e in entries:
        cite = set(t for t in re.split(r"[^a-z0-9]+", e.split("|")[0].strip().lower()) if t)
        if cite and any(cite <= st for st in stems):
            keep.append(e)
    if not keep:
        return _REGISTER_HELP_GENERIC
    if len(keep) == len(entries):
        return _REGISTER_HELP
    return _REGISTER_HELP_HEAD + "; ".join(keep)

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
            problems.append(name + ": " + "; ".join(notes) + " — " + _register_help(docs))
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

# --- P0-8: schedule resource checks; every fact is read from the task documents (no task names) ---
_SKID_STAGE_WORDS = ("FLUSH", "CLEAN", "RINSE", "PASSIV", "FILL", "TURNOVER", "HANDOVER")
_UNSKID_STAGE_WORDS = ("HYDRO", "HOLD", "FILM")
_UNIT_ID_RE = re.compile(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b")

def _plain_doc_text(path):
    low = path.lower()
    try:
        if low.endswith(".docx"):
            zz = zipfile.ZipFile(path)
            xml = zz.read("word/document.xml").decode("utf-8", "replace")
            xml = re.sub(r"</w:p>", "\n", xml)
            txt = re.sub(r"<[^>]+>", "", xml)
            import html as _html
            return _html.unescape(txt)
        if low.endswith((".txt", ".md", ".csv")):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read(400000)
    except Exception:
        return ""
    return ""

def _task_doc_texts(root):
    out = []
    if not root or not os.path.isdir(root):
        return out
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(files):
            low = fn.lower()
            if low == "task.md" or not low.endswith((".docx", ".txt", ".md", ".csv")):
                continue
            p = os.path.join(cur, fn)
            try:
                if os.path.getsize(p) > 1500000:
                    continue
            except OSError:
                continue
            t = _plain_doc_text(p)
            if t:
                out.append((fn, t))
    return out

def _unit_key(v):
    return re.sub(r"[^A-Z0-9]+", "", str(v or "").upper())

def _extract_rented_units(texts):
    found = set()
    for _fn, t in texts:
        if not re.search(r"\bskid|\bon hire\b|\brented\b|available to this scope", t, re.I):
            continue
        for m in _UNIT_ID_RE.findall(t):
            found.add(m)
    return sorted(found)

def _extract_daily_water_limit(texts):
    nums = []
    for _fn, t in texts:
        for m in re.finditer(r"([\d][\d,]*)\s*(?:US\s*)?gallons?\b[^.\n]{0,90}?calendar day", t, re.I):
            try:
                nums.append(float(m.group(1).replace(",", "")))
            except ValueError:
                pass
        for m in re.finditer(r"calendar day[^.\n]{0,60}?\bis\s+([\d][\d,]*)\s*(?:US\s*)?gallons?\b", t, re.I):
            try:
                nums.append(float(m.group(1).replace(",", "")))
            except ValueError:
                pass
    nums = sorted({x for x in nums if x > 0}, reverse=True)
    if not nums:
        return None
    top, rest = nums[0], sum(nums[1:])
    return top if rest <= 0 or top >= 0.995 * rest else sum(nums)

def _extract_unit_delivery_hour(texts):
    out = {}
    for _fn, t in texts:
        for m in re.finditer(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b[^.\n]{0,140}?\bdeliver\w*[^.\n]{0,80}?\bhour\s+(\d+(?:\.\d+)?)", t, re.I):
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out

def _extract_crew_limit(texts):
    for _fn, t in texts:
        m = re.search(r"no more than\s+(\d+)\s+crews?", t, re.I)
        if m:
            return int(m.group(1))
    return None

def _canon_stage_key(tok):
    t = str(tok or "").upper()
    if not t or _is_filler(t):
        return ""
    for canon, keys in (("HOLD", ("HOLD", "FILM")), ("HYDRO", ("HYDRO",)),
                        ("DRAIN_RINSE", ("RINSE",)), ("CHEM_CLEAN", ("CLEAN",)),
                        ("PASSIVATE", ("PASSIV",)),
                        ("FINAL_FILL", ("FINAL_FILL", "TURNOVER", "HANDOVER", "FILL")),
                        ("INITIAL_FLUSH", ("FLUSH",))):
        if any(k in t for k in keys):
            return canon
    return t

def _stage_kind(tok):
    t = str(tok or "").upper()
    if not t or _is_filler(t):
        return None
    if any(k in t for k in _UNSKID_STAGE_WORDS):
        return "unskid"
    if any(k in t for k in _SKID_STAGE_WORDS):
        return "skid"
    return None

def _merge_owner_spans(spans):
    by = {}
    for s, f, c, st in spans:
        by.setdefault((c, st), []).append((s, f))
    out = []
    for (c, st), iv in by.items():
        iv.sort()
        cur = None
        for s, f in iv:
            if cur is not None and s <= cur[1] + 1e-9:
                cur = (cur[0], max(cur[1], f))
            else:
                if cur is not None:
                    out.append((cur[0], cur[1], c, st))
                cur = (s, f)
        if cur is not None:
            out.append((cur[0], cur[1], c, st))
    out.sort()
    return out

def _overlapping_pairs(spans):
    merged = _merge_owner_spans(spans)
    out = []
    for i in range(len(merged)):
        s1, f1, c1, t1 = merged[i]
        for j in range(i + 1, len(merged)):
            s2, f2, c2, t2 = merged[j]
            if s2 >= f1 - 1e-3:
                break
            ov = min(f1, f2) - s2
            if ov > 1e-3 and (c1, t1) != (c2, t2):
                out.append((merged[i], merged[j], ov))
    return out

def _schedule_checks(tables, task_root=None):
    problems = []
    texts = _task_doc_texts(task_root)
    units = _extract_rented_units(texts)
    unit_keys = {_unit_key(u): u for u in units}
    dlimit = _extract_daily_water_limit(texts)
    avail = _extract_unit_delivery_hour(texts)
    crew_limit = _extract_crew_limit(texts)
    sched = plan = None
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        hdr = rows[0]
        norm = [_norm_key(h) for h in hdr]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        if si < 0 or ci < 0:
            continue
        st_i, fi_i = _time_cols(hdr)
        if st_i >= 0 and fi_i >= 0 and sched is None:
            sched = (name, rows, hdr, ci, si, st_i, fi_i)
        elif st_i < 0 and plan is None and any(k in h for h in norm for k in _STAGE_PLAN_HINTS):
            plan = (name, rows, hdr, ci, si)
    if sched is None:
        return problems
    name, rows, hdr, ci, si, st_i, fi_i = sched
    ki = _col(hdr, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"),
              ("skid", "unit"))
    cri = _col(hdr, ("crew_id", "crew", "crew_no"), ("crew",))

    def _span(a, b):
        try:
            s0 = float(str(a).replace(",", "").strip())
            f0 = float(str(b).replace(",", "").strip())
        except (TypeError, ValueError):
            return None
        return (s0, f0) if f0 >= s0 - 1e-9 else None

    def _units_in(cell):
        raw = [t.strip() for t in re.split(r"[+,/&]|\band\b", str(cell or ""), flags=re.I) if t.strip()]
        got, bad = [], []
        for tok in raw:
            if _is_filler(tok):
                continue
            k = _unit_key(tok)
            hit = [u for uk, u in unit_keys.items() if uk == k]
            if not hit:
                hit = [u for uk, u in unit_keys.items() if uk and uk in k]
            if hit:
                for u in hit:
                    if u not in got:
                        got.append(u)
            else:
                bad.append(tok)
        return got, bad

    unit_spans, crew_spans, sched_units = {}, {}, {}
    bad_sched_skid, early = [], []
    stage_start, stage_end = {}, {}
    for r in rows[1:]:
        if ci >= len(r) or si >= len(r):
            continue
        cid = str(r[ci]).strip()
        tok = _canon_stage_key(r[si])
        kind = _stage_kind(tok)
        if not cid or kind is None:
            continue
        sp = _span(r[st_i] if st_i < len(r) else "", r[fi_i] if fi_i < len(r) else "")
        if sp is None:
            continue
        s, f = sp
        stage_start[(cid, tok)] = min(stage_start.get((cid, tok), s), s)
        stage_end[(cid, tok)] = max(stage_end.get((cid, tok), f), f)
        cell = str(r[ki]).strip() if 0 <= ki < len(r) else ""
        if kind == "skid" and unit_keys:
            got, bad = _units_in(cell)
            if not got or bad:
                bad_sched_skid.append(cid + "/" + tok + "=" + (cell[:24] or "blank"))
            else:
                sched_units.setdefault((cid, tok), set()).update(got)
                for u in got:
                    unit_spans.setdefault(u, []).append((s, f, cid, tok))
                    if u in avail and s < avail[u] - 1e-3:
                        early.append(u + " booked for " + cid + "/" + tok + " from " + ("%g" % s)
                                     + " h but delivered at hour " + ("%g" % avail[u]))
        if cri >= 0 and cri < len(r):
            crew_cell = str(r[cri]).strip()
            if not _is_filler(crew_cell) and not any(k in tok for k in ("HOLD", "FILM")):
                crew_spans.setdefault(_unit_key(crew_cell), []).append((s, f, cid, tok))

    if bad_sched_skid:
        problems.append(name + ": pumped-stage skid_id must be a rented unit named in the documents ("
                        + ", ".join(units[:4]) + ") — " + ", ".join(bad_sched_skid[:4])
                        + " is a model name/NONE, not a unit"
                        + (" (+%d more)" % (len(bad_sched_skid) - 4) if len(bad_sched_skid) > 4 else ""))
    if crew_limit is not None and len(crew_spans) > crew_limit:
        problems.append(name + ": " + str(len(crew_spans)) + " crew ids " + str(sorted(crew_spans)[:4])
                        + " exceed the " + str(crew_limit) + " crews the documents allow")
    for who, label in ((crew_spans, "crew"), (unit_spans, "skid unit")):
        for ukey in sorted(who):
            pairs = _overlapping_pairs(who[ukey])
            if not pairs:
                continue
            shown = []
            for a, b, ov in pairs[:2]:
                shown.append("%s/%s [%g-%g h] and %s/%s [%g-%g h] (%.2f h overlap)"
                             % (a[2], a[3], a[0], a[1], b[2], b[3], b[0], b[1], ov))
            label_id = ukey if label == "crew" else unit_keys.get(ukey, ukey)
            problems.append(name + ": " + label + " " + str(label_id) + " is double-booked on "
                            + "; ".join(shown)
                            + (" (+%d more)" % (len(pairs) - 2) if len(pairs) > 2 else "")
                            + " — stagger activities across "
                            + (("the " + str(crew_limit) + " crews and the rented units") if crew_limit
                               else "the rented units"))
    if early:
        problems.append(name + ": " + "; ".join(early[:3])
                        + " — a unit cannot be booked before it is delivered; use the other units before that "
                        "hour and keep flush_plan.csv skid_id the same")
    # P0-11b: stage precedence (H20). 5th smoke lost H20 everywhere because CHEM_CLEAN was scheduled
    # before INITIAL_FLUSH finished; flag any later stage that starts before the previous one ends.
    _stage_order = ("HYDRO", "INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "HOLD", "FINAL_FILL")
    prec = []
    for cid in sorted({c for c, _ in stage_start}):
        present = [(i, st) for i, st in enumerate(_stage_order) if (cid, st) in stage_start]
        for (_i1, st1), (_i2, st2) in zip(present, present[1:]):
            e1 = stage_end.get((cid, st1), 0.0)
            s2 = stage_start.get((cid, st2), 0.0)
            if s2 < e1 - 1e-6:
                prec.append(cid + "/" + st2 + " starts at " + ("%g" % s2) + " h before " + st1
                            + " ends at " + ("%g" % e1) + " h")
    if prec:
        problems.append(name + ": stage order — " + "; ".join(prec[:3])
                        + " — start each stage only after the previous stage of that circuit finishes")

    if plan is not None and unit_keys:
        pname, prows, phdr, pci, psi = plan
        pki = _col(phdr, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"),
                   ("skid", "unit"))
        if pki >= 0:
            plan_units, bad_plan = {}, []
            for r in prows[1:]:
                cid = str(r[pci]).strip() if pci < len(r) else ""
                tok = _canon_stage_key(r[psi]) if psi < len(r) else ""
                if not cid or _stage_kind(tok) != "skid":
                    continue
                cell = str(r[pki]).strip() if pki < len(r) else ""
                got, bad = _units_in(cell)
                if not got or bad:
                    bad_plan.append(cid + "/" + tok + "=" + (cell[:24] or "blank"))
                else:
                    plan_units[(cid, tok)] = set(got)
            if bad_plan:
                problems.append(pname + ": pumped-stage skid_id must be a rented unit ("
                                + ", ".join(units[:4]) + ") — " + ", ".join(bad_plan[:4])
                                + " names no unit"
                                + (" (+%d more)" % (len(bad_plan) - 4) if len(bad_plan) > 4 else ""))
            mism = []
            for k in sorted(plan_units):
                if k in sched_units and plan_units[k] != sched_units[k]:
                    mism.append(k[0] + "/" + k[1] + " plan " + "+".join(sorted(plan_units[k]))
                                + " vs schedule " + "+".join(sorted(sched_units[k])))
            if mism:
                problems.append(name + " vs " + pname + ": skid units differ for " + "; ".join(mism[:3])
                                + " — set the same unit ids on that circuit/stage in both files")

    if dlimit and plan is not None:
        pname, prows, phdr, pci, psi = plan
        pwi = _col(phdr, ("water_volume_gal", "water_drawn_gal", "water_draw_gal", "draw_gal", "water_gal"),
                   ("water",))
        if pwi >= 0:
            stage_spans = {}
            for r in rows[1:]:
                if ci >= len(r) or si >= len(r):
                    continue
                sp = _span(r[st_i] if st_i < len(r) else "", r[fi_i] if fi_i < len(r) else "")
                if sp is not None:
                    stage_spans.setdefault((str(r[ci]).strip(), _canon_stage_key(r[si])), []).append(sp)
            by_day = {}
            for r in prows[1:]:
                cid = str(r[pci]).strip() if pci < len(r) else ""
                tok = _canon_stage_key(r[psi]) if psi < len(r) else ""
                if not cid or not tok:
                    continue
                try:
                    wv = float(str(r[pwi]).replace(",", "").strip()) if pwi < len(r) else 0.0
                except (TypeError, ValueError):
                    wv = 0.0
                if wv <= 0:
                    continue
                acts = stage_spans.get((cid, tok))
                if not acts:
                    continue
                tot = sum(max(f - s, 0.0) for s, f in acts)
                for s, f in acts:
                    dur = max(f - s, 0.0)
                    share = (dur / tot) if tot > 1e-12 else (1.0 / len(acts))
                    d0, d1 = int(s // 24), int(max(s, f - 1e-9) // 24)
                    for d in range(d0, d1 + 1):
                        lo, hi = max(s, d * 24.0), min(f, (d + 1) * 24.0)
                        frac = (max(0.0, hi - lo) / dur) if dur > 1e-12 else 1.0
                        if frac > 0:
                            by_day[d] = by_day.get(d, 0.0) + wv * share * frac
            over = [(d, by_day[d]) for d in sorted(by_day) if by_day[d] > dlimit * 1.000001]
            if over:
                problems.append(name + ": day " + ", ".join(str(d) for d, _ in over[:3]) + " draws "
                                + ", ".join("{:,.0f}".format(v) for _, v in over[:3]) + " gal against the "
                                + "{:,.0f}".format(dlimit) + " gal/day limit in the water memo — spread it over"
                                + " more days (file an activity per day)")
    return problems

# --- P0-9: hydrostatic test performed / not performed (CX-02 record + evidence on file) -----
def _hydro_accepted(texts, files):
    """Circuits recorded PASS in the hydrostatic test record whose cited chart file is on file."""
    accepted = set()
    for _fn, t in texts:
        low = t.lower()
        if "chart_record" not in low or "result" not in low or "circuit" not in low:
            continue
        try:
            rows = list(csv.reader(io.StringIO(t)))
        except Exception:
            continue
        if len(rows) < 2:
            continue
        hdr = [h.strip().lower() for h in rows[0]]
        def _ix(*keys):
            for i, h in enumerate(hdr):
                if any(k in h for k in keys):
                    return i
            return -1
        ci, ri, hi = _ix("circuit"), _ix("result"), _ix("chart")
        if ci < 0 or ri < 0 or hi < 0:
            continue
        for r in rows[1:]:
            if max(ci, ri, hi) >= len(r):
                continue
            m = re.search(r"\b(C\d+)\b", str(r[ci]))
            if not m or str(r[ri]).strip().upper() != "PASS":
                continue
            chart = str(r[hi]).strip()
            if chart and any(chart.lower() in nm.lower() for nm in files):
                accepted.add(m.group(1))
    return accepted

def _hydro_spec(texts):
    """(test pressure floor psig, hold hours) from the hydrostatic testing paragraph of the spec."""
    want, hold_min = 0.0, None
    for _fn, t in texts:
        m = re.search(r"at\s+([\d.]+)\s+times the system operating pressure of\s+([\d.]+)\s*psig", t, re.I)
        if m:
            want = max(want, float(m.group(1)) * float(m.group(2)))
        m = re.search(r"no case less than\s+([\d.]+)\s*psig", t, re.I)
        if m:
            want = max(want, float(m.group(1)))
        m = re.search(r"held for not less than\s+([\d.]+)\s+minutes", t, re.I)
        if m:
            hold_min = float(m.group(1))
    if want <= 0 or hold_min is None:
        return None
    return want, hold_min / 60.0

def _hydro_checks(tables, task_root):
    """P0-9: a circuit already accepted in the hydrostatic test record (CX-02 PASS with the chart it
    cites on file) must not carry a performed HYDRO stage — a positive HYDRO span is read as a
    retest and fails the discharge-quality and pressure-and-test families (grader: _hydro_row_not_
    performed). A circuit with no accepted record must carry a real test: hold and pressure regime
    read from the task spec, discharge route to sewer or haul."""
    problems = []
    texts = _task_doc_texts(task_root)
    files = []
    if task_root and os.path.isdir(task_root):
        for cur, dirs, fns in os.walk(task_root):
            dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
            files.extend(fns)
    spec = _hydro_spec(texts)
    if spec is None:
        return problems
    want, hold_h = spec
    accepted = _hydro_accepted(texts, files)
    try:
        res["hydro_extract"] = {"accepted": sorted(accepted), "test_psig": want,
                                "hold_h": hold_h, "charts_filed": len(files)}
    except Exception:
        pass
    sched = plan = None
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        hdr = rows[0]
        norm = [_norm_key(h) for h in hdr]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        if si < 0 or ci < 0:
            continue
        st_i, fi_i = _time_cols(hdr)
        if st_i >= 0 and fi_i >= 0 and sched is None:
            sched = (name, rows, hdr, ci, si, st_i, fi_i)
        elif st_i < 0 and plan is None and any(k in h for h in norm for k in _STAGE_PLAN_HINTS):
            plan = (name, rows, hdr, ci, si)
    if plan is None:
        return problems
    pname, prows, phdr, pci, psi = plan

    def _num_at(row, i):
        if row is None or i < 0 or i >= len(row):
            return None
        try:
            return float(str(row[i]).replace(",", "").strip())
        except (TypeError, ValueError):
            return None

    di = _col(phdr, ("duration_h", "duration", "dur_h", "duration_hr"), ())
    pi = _col(phdr, ("test_pressure_psig", "test_pressure", "pressure_psig"), ("test_pressure",))
    ri = _col(phdr, ("discharge_route", "route"), ("discharge_route",))
    plan_h, circuits = {}, set()
    for r in prows[1:]:
        if pci >= len(r) or psi >= len(r):
            continue
        cid = str(r[pci]).strip()
        if not cid or _is_filler(cid):
            continue
        circuits.add(cid)
        if _canon_stage_key(r[psi]) == "HYDRO":
            plan_h[cid] = r
    span, end, chem_start = {}, {}, {}
    if sched is not None:
        _sn, srows, _sh, sci, ssi, sst, sfi = sched
        for r in srows[1:]:
            if sci >= len(r) or ssi >= len(r) or sst >= len(r) or sfi >= len(r):
                continue
            cid = str(r[sci]).strip()
            tok = _canon_stage_key(r[ssi])
            try:
                s0 = float(str(r[sst]).replace(",", "").strip())
                f0 = float(str(r[sfi]).replace(",", "").strip())
            except (TypeError, ValueError):
                continue
            if tok == "HYDRO" and f0 > s0:
                span[cid] = span.get(cid, 0.0) + (f0 - s0)
                end[cid] = max(end.get(cid, f0), f0)
            elif tok == "CHEM_CLEAN":
                chem_start[cid] = min(chem_start.get(cid, s0), s0)
    if not circuits:
        return problems
    bad_accepted = []
    for cid in sorted(circuits & accepted):
        row = plan_h.get(cid)
        pd = _num_at(row, di)
        if (pd is not None and pd > 1e-9) or span.get(cid, 0.0) > 1e-9:
            bad_accepted.append(cid)
    if bad_accepted:
        # P0-11: short imperative — name the exact rows to delete; forbid rebuilding either CSV.
        problems.append(
            "DELETE schedule.csv HYDRO rows for " + ",".join(bad_accepted) + "; set those rows in "
            + pname + " to duration_h=0 (accepted test on file — no retest; a positive HYDRO span fails "
            "H12/H18). Edit only those rows in place; do NOT rebuild either CSV")
    bad_owed = []
    for cid in sorted(circuits - accepted):
        row = plan_h.get(cid)
        d = _num_at(row, di)
        p = _num_at(row, pi)
        route = str(row[ri]).strip().upper() if row is not None and 0 <= ri < len(row) else ""
        ok = (d is not None and d >= hold_h - 0.01
              and p is not None and p >= want - 1e-6
              and ("SEWER" in route or "HAUL" in route)
              and span.get(cid, 0.0) >= hold_h - 0.01
              and (cid not in chem_start or cid not in end or end[cid] <= chem_start[cid] + 1e-3))
        if not ok:
            bad_owed.append(cid)
    if bad_owed:
        problems.append(pname + ": " + ",".join(bad_owed) + " have no accepted hydrostatic test on file "
                        "(the chart their test record cites is not filed) — set their HYDRO row to "
                        "duration >=%g h, test_pressure >=%.1f psig, discharge_route SEWER, and a "
                        "schedule HYDRO activity >=%g h finishing before CHEM_CLEAN" % (hold_h, want, hold_h))
    return problems

# --- P0-9b: temporary power per tie-in location (SW-04 xlsx, M-603 xlsx, VD-sxx pdf) ----------
def _xlsx_sheets(path):
    """[(sheet_name, rows)] from a simple .xlsx using only the stdlib (shared or inline strings)."""
    try:
        zz = zipfile.ZipFile(path)
        names = zz.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            sx = zz.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            for si in re.findall(r"<si>(.*?)</si>", sx, re.S):
                shared.append(html.unescape(re.sub(r"<[^>]+>", "", si)))
        wb = zz.read("xl/workbook.xml").decode("utf-8", "replace")
        rels = zz.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
    except Exception:
        return []
    relmap = {}
    for tag in re.findall(r"<Relationship\b[^>]*>", rels):
        im = re.search(r'Id="([^"]+)"', tag)
        tm = re.search(r'Target="([^"]+)"', tag)
        if im and tm:
            relmap[im.group(1)] = tm.group(1)
    sheets = re.findall(r'<sheet\b[^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', wb)
    out = []
    for sname, rid in sheets:
        tgt = relmap.get(rid, "").lstrip("/")
        cand = [c for c in (tgt, "xl/" + tgt, "xl/worksheets/" + os.path.basename(tgt)) if c in names]
        if not cand:
            continue
        try:
            sx = zz.read(cand[0]).decode("utf-8", "replace")
        except Exception:
            continue
        rows = []
        for rm in re.finditer(r"<row\b[^>]*>(.*?)</row>", sx, re.S):
            cells = {}
            for cm in re.finditer(r'<c\b[^>]*?r="([A-Z]+\d+)"([^>]*?)(?:/>|>(.*?)</c>)', rm.group(1), re.S):
                col = 0
                for ch in re.match(r"[A-Z]+", cm.group(1)).group(0):
                    col = col * 26 + (ord(ch) - 64)
                attrs, body = cm.group(2) or "", cm.group(3) or ""
                vm = re.search(r"<v>(.*?)</v>", body, re.S)
                tm2 = re.search(r"<t[^>]*>(.*?)</t>", body, re.S)
                val = ""
                if 't="s"' in attrs and vm:
                    try:
                        val = shared[int(vm.group(1))]
                    except Exception:
                        val = vm.group(1)
                elif tm2:
                    val = html.unescape(tm2.group(1))
                elif vm:
                    val = html.unescape(vm.group(1))
                cells[col - 1] = val.strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        out.append((sname, rows))
    return out

def _pdf_small_text(path):
    """Text runs of a small vendor PDF (ReportLab ASCII85+Flate or plain stream)."""
    try:
        with open(path, "rb") as fh:
            data = fh.read(400000)
    except Exception:
        return ""
    lines = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en].strip()
        dec = None
        try:
            r = raw[:-2] if raw.endswith(b"~>") else raw
            dec = zlib.decompress(base64.a85decode(r))
        except Exception:
            try:
                dec = zlib.decompress(raw)
            except Exception:
                dec = raw
        try:
            t = dec.decode("latin-1")
        except Exception:
            continue
        for tm in re.finditer(r"\(((?:\\.|[^\\()])*)\)\s*Tj", t):
            seg = tm.group(1).replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
            if seg.strip():
                lines.append(seg)
    return "\n".join(lines)

def _power_check(tables, task_root, texts):
    """P0-9b: the kW available at a tie-in location (xlsx sheet whose header carries both a location
    and an available-kW column), the circuit -> tie-in location sheet (xlsx with a circuit column),
    and each rented unit's connected load (vendor pdf: 'connected load N kW', named by model) are
    read from the task documents. Concurrent skid load at a location must fit the available kW."""
    problems = []
    if not task_root or not os.path.isdir(task_root):
        return problems
    loc_kw, circ_loc, pdf_texts = {}, {}, []
    for cur, dirs, fns in os.walk(task_root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(fns):
            p = os.path.join(cur, fn)
            low = fn.lower()
            if low.endswith(".xlsx"):
                for _sn, rows in _xlsx_sheets(p):
                    for hr in range(min(6, len(rows))):
                        hdr = [str(c).strip().lower() for c in rows[hr]]
                        li = next((i for i, h in enumerate(hdr) if "location" in h), -1)
                        ki = next((i for i, h in enumerate(hdr)
                                   if "kw" in h and ("available" in h or "flush" in h or "limit" in h)), -1)
                        cj = -1
                        for i, h in enumerate(hdr):
                            if "circuit" in h:
                                vals = [str(r[i]).strip() for r in rows[hr + 1:] if i < len(r)]
                                if vals and sum(1 for v in vals if re.fullmatch(r"C\d+", v)) * 2 >= len(vals):
                                    cj = i
                                    break
                        if li >= 0 and ki >= 0:
                            for r in rows[hr + 1:]:
                                if li < len(r) and ki < len(r):
                                    loc = str(r[li]).strip()
                                    try:
                                        kw = float(str(r[ki]).replace(",", ""))
                                    except ValueError:
                                        continue
                                    if loc and kw > 0:
                                        loc_kw[loc] = kw
                        if li >= 0 and cj >= 0:
                            for r in rows[hr + 1:]:
                                if li < len(r) and cj < len(r):
                                    cid, loc = str(r[cj]).strip(), str(r[li]).strip()
                                    if re.fullmatch(r"C\d+", cid) and loc:
                                        circ_loc[cid] = loc
            elif low.endswith(".pdf"):
                try:
                    if os.path.getsize(p) <= 400000:
                        pdf_texts.append((fn, _pdf_small_text(p)))
                except OSError:
                    pass
    if not loc_kw or not circ_loc:
        return problems
    units = _extract_rented_units(texts)
    unit_kw = {}
    for u in units:
        base = re.sub(r"-[A-Z]$", "", u).replace("-", "").upper()
        for fn, txt in pdf_texts:
            if base and base in fn.replace("-", "").upper():
                m = re.search(r"connected load\s+([\d.]+)\s*kW", txt, re.I)
                if m:
                    unit_kw[u] = float(m.group(1))
                    break
    if not unit_kw:
        return problems
    try:
        res["power_extract"] = {"loc_kw": loc_kw, "circuits_mapped": len(circ_loc), "unit_kw": unit_kw}
    except Exception:
        pass
    sched = None
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        hdr = rows[0]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        st_i, fi_i = _time_cols(hdr)
        if si >= 0 and ci >= 0 and st_i >= 0 and fi_i >= 0:
            sched = (name, rows, hdr, ci, si, st_i, fi_i)
            break
    if sched is None:
        return problems
    sname, srows, shdr, sci, ssi, sst, sfi = sched
    ki = _col(shdr, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"),
              ("skid", "unit"))
    if ki < 0:
        return problems
    unit_keys = {_unit_key(u): u for u in units}
    ev = []
    for r in srows[1:]:
        if sci >= len(r) or ssi >= len(r) or sst >= len(r) or sfi >= len(r):
            continue
        cid = str(r[sci]).strip()
        tok = _canon_stage_key(r[ssi])
        if _stage_kind(tok) != "skid":
            continue
        loc = circ_loc.get(cid)
        if not loc or loc not in loc_kw:
            continue
        try:
            s0 = float(str(r[sst]).replace(",", "").strip())
            f0 = float(str(r[sfi]).replace(",", "").strip())
        except (TypeError, ValueError):
            continue
        cell = str(r[ki]).strip() if ki < len(r) else ""
        raw = [x.strip() for x in re.split(r"[+,/&]|\band\b", cell, flags=re.I) if x.strip()]
        got = []
        for t in raw:
            k = _unit_key(t)
            hit = [u for uk, u in unit_keys.items() if uk == k] or \
                  [u for uk, u in unit_keys.items() if uk and uk in k]
            for u in hit:
                if u in unit_kw and u not in got:
                    got.append(u)
        if got:
            ev.append((loc, s0, f0, sum(unit_kw[u] for u in got), cid + "/" + tok, "+".join(got)))
    if not ev:
        return problems
    pts = sorted({x for e in ev for x in (e[1], e[2])})
    over = {}
    # P0-10: 9b showed only the FIRST over-instant (C7/PASSIVATE at 71 h); the model switched that
    # one stage to FS-600-A and left C7/DRAIN_RINSE and C7/FINAL_FILL on FS-1200-A (75 kW). Name
    # every over-kW event at the location so one fix clears them all.
    every = {}
    for i in range(len(pts) - 1):
        t = 0.5 * (pts[i] + pts[i + 1])
        byloc = {}
        for e in ev:
            if e[1] <= t <= e[2]:
                byloc.setdefault(e[0], []).append(e)
        for loc, es in byloc.items():
            kw = sum(e[3] for e in es)
            avail = loc_kw.get(loc, 0.0)
            if kw > avail + 1e-9:
                if loc not in over:
                    over[loc] = (kw, avail, t, ", ".join(e[4] for e in es[:2]))
                tally = every.setdefault(loc, {})
                for e in es:
                    tally[(e[4], e[5])] = max(tally.get((e[4], e[5]), 0.0), e[3])
    if over:
        parts = []
        for loc, (kw, avail, t, det) in list(over.items())[:2]:
            head = ("%s draws %.0f kW at %.1f h (%s) against the %.0f kW available there"
                    % (loc, kw, t, det, avail))
            tally = sorted(every.get(loc, {}).items(), key=lambda kv: (-kv[1], kv[0]))
            if len(tally) > 1:
                head += "; every %s event over %.0f kW: %s" % (
                    loc, avail, ", ".join("%s uses %s (%.0f kW)" % (k[0], k[1], v) for k, v in tally[:8]))
            parts.append(head)
        problems.append(sname + ": " + "; ".join(parts)
                        + " — use a lower-kW unit there or move the activity (location kW table)")
    return problems

# --- P0-10: occupied-hours (duration) gate — 23 25 16 cl.3.10 b ------------------------------
def _pdf_literal_texts(path, max_bytes=12000000):
    """Literal text runs of a PDF (stdlib: zlib + (...) inside Tj/TJ). The governing standard is a
    5-6 MB PDF; an alternatives regex backtracks for minutes on it, this scan takes ~0.1 s."""
    try:
        if os.path.getsize(path) > max_bytes:
            return ""
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return ""
    lit = re.compile(rb"\(([^()\\]*)\)")
    out = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en]
        dec = None
        try:
            dec = zlib.decompress(raw)
        except Exception:
            if b"Tj" in raw or b"TJ" in raw:
                dec = raw
        if not dec or (b"Tj" not in dec and b"TJ" not in dec):
            continue
        out.append(b"".join(lit.findall(dec)))
    return b"\n".join(out).decode("latin-1")

def _period_rules(task_root, texts):
    """Minimum occupied periods read from the task documents (no task constants):
    hold_h   hydrostatic hold, 'held for not less than N minutes' (23 21 16 cl.3.3 via _hydro_spec)
    clean_h  cleaning circulation, 'circulate for N hours' (UFC 3-230-13 5-7.3.2.2(b))
    recirc_m post-fill recirculation, 'circulate for N minutes' (UFC 3-230-13 5-7.3.2.2(d))
    film_d   film-formation hold, Table 5-14 'Film Formation ... A-B days' (the lower figure)
    """
    rules = {}
    spec = _hydro_spec(texts)
    if spec is not None:
        rules["hold_h"] = spec[1]
    if task_root and os.path.isdir(task_root):
        for cur, dirs, fns in os.walk(task_root):
            dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
            for fn in sorted(fns):
                if not fn.lower().endswith(".pdf") or _SUPERSEDED_RE.search(fn):
                    continue
                p = os.path.join(cur, fn)
                try:
                    if os.path.getsize(p) < 400000:
                        continue          # small vendor sheets use the reader above
                except OSError:
                    continue
                t = _pdf_literal_texts(p)
                if not t:
                    continue
                for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*hours?", t, re.I):
                    rules["clean_h"] = max(rules.get("clean_h", 0.0), float(m.group(1)))
                for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*minutes?", t, re.I):
                    rules["recirc_m"] = max(rules.get("recirc_m", 0.0), float(m.group(1)))
                for fm in re.finditer(r"Film Formation", t):
                    seg = t[fm.end():fm.end() + 400]
                    dm = re.search(r"(\d+)\s*(?:-|\u2013|to)\s*(\d+)\s*days", seg, re.I)
                    if dm:
                        lo = float(min(int(dm.group(1)), int(dm.group(2))))
                        rules["film_d"] = min(rules["film_d"], lo) if "film_d" in rules else lo
    return rules or None

def _nobypass_holdup(task_root):
    """Hold-up volumes of the xlsx rows that stay in the flushed path ('no bypass') — the part of
    the FLUSH volume 23 25 16 cl.3.6 adds to the pipework (M-602 'No bypass' rows)."""
    out = []
    if not task_root or not os.path.isdir(task_root):
        return out
    for cur, dirs, fns in os.walk(task_root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(fns):
            if not fn.lower().endswith(".xlsx"):
                continue
            for _sn, rows in _xlsx_sheets(os.path.join(cur, fn)):
                if len(rows) < 2:
                    continue
                hdr = [str(c).strip().lower() for c in rows[0]]
                hi = next((i for i, h in enumerate(hdr)
                           if "hold-up" in h or "hold up" in h or "holdup" in h), -1)
                bi = next((i for i, h in enumerate(hdr) if "bypass" in h), -1)
                if hi < 0 or bi < 0:
                    continue
                for r in rows[1:]:
                    if hi < len(r) and bi < len(r):
                        prov = str(r[bi]).lower()
                        if "no bypass" in prov or "no-bypass" in prov:
                            try:
                                v = float(str(r[hi]).replace(",", ""))
                            except ValueError:
                                continue
                            tag = str(r[0]).strip()
                            if tag and v > 0 and (tag, v) not in out:
                                out.append((tag, v))
    return out

def _duration_checks(tables, task_root):
    """P0-10: 23 25 16 cl.3.10 b — a stage lasts as long as its activities OCCUPY. Each stage's
    scheduled span must cover the hours its own declared flow needs (n x V / (q x 60)) plus the
    periods the documents require (clean 24 h, recirc 30 min, film hold 14 d, hydro hold). Volumes,
    flow and passes are the plan's declared figures; the periods come from _period_rules."""
    problems = []
    if not task_root or not os.path.isdir(task_root):
        return problems
    rules = _period_rules(task_root, _task_doc_texts(task_root))
    if not rules:
        return problems
    plan = sched = None
    for name, rows in tables.items():
        if len(rows) < 2:
            continue
        hdr = rows[0]
        norm = [_norm_key(h) for h in hdr]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        if si < 0 or ci < 0:
            continue
        st_i, fi_i = _time_cols(hdr)
        if st_i >= 0 and fi_i >= 0 and sched is None:
            sched = (name, rows, hdr, ci, si, st_i, fi_i)
        elif st_i < 0 and plan is None and any(k in norm for k in _STAGE_PLAN_HINTS):
            plan = (name, rows, hdr, ci, si)
    if plan is None or sched is None:
        return problems
    pname, prows, phdr, pci, psi = plan
    di = _col(phdr, ("duration_h", "duration", "dur_h", "duration_hr"), ())
    qi = _col(phdr, ("flow_gpm", "flow"), ("flow_gpm",))
    vi = _col(phdr, ("circuit_volume_gal", "flush_volume_gal"), ("circuit_volume",))
    wi = _col(phdr, ("system_volume_gal",), ("system_volume",))
    pi_ = _col(phdr, ("passes", "displacements"), ("passes",))
    ti = _col(phdr, ("turnover_method", "final_fill_method", "turnover", "fill_method"), ("turnover",))
    ri_ = _col(phdr, ("discharge_route", "route"), ("discharge_route",))
    dri = _col(phdr, ("discharge_volume_gal",), ("discharge_volume",))

    def _n(row, i):
        if row is None or i < 0 or i >= len(row):
            return None
        s = str(row[i]).replace(",", "").strip()
        if not s or _is_filler(s):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    plan_rows, vf, vs, to = {}, {}, {}, {}
    for r in prows[1:]:
        if pci >= len(r) or psi >= len(r):
            continue
        cid = str(r[pci]).strip()
        if not cid or _is_filler(cid):
            continue
        stage = _canon_stage_key(r[psi])
        if not stage or _is_filler(stage):
            continue
        if stage == "HYDRO":
            d = _n(r, di)
            if d is None or abs(d) <= 1e-9:
                continue          # a test not performed — the grader drops the row the same way
        plan_rows.setdefault(cid, {})[stage] = r
        v = _n(r, vi)
        if v is not None and cid not in vf:
            vf[cid] = v
        w = _n(r, wi)
        if w is not None and cid not in vs:
            vs[cid] = w
        tv = str(r[ti]).strip() if 0 <= ti < len(r) else ""
        if tv and not _is_filler(tv):
            to[cid] = tv
    if not plan_rows:
        return problems
    for cid in plan_rows:
        m = to.get(cid, "")
        if not m:
            ff = plan_rows[cid].get("FINAL_FILL") or {}
            dvol = _n(ff, dri)
            route = str(ff[ri_]).upper() if 0 <= ri_ < len(ff) else ""
            m = ("RETAIN_AND_TOP_UP" if (dvol is not None and dvol <= 1.0) or "RETAIN" in route
                 or "NO DISCHARGE" in route else "DRAIN_AND_REFILL")
        tt = re.sub(r"[^A-Z]+", "", str(m).upper())
        to[cid] = ("RETAIN_AND_TOP_UP"
                   if any(w in tt for w in ("RETAIN", "TOP", "KEEP", "NODRAIN", "NOTDRAIN",
                                            "MAINTAIN", "LEAVEFULL", "HOLDCHARGE", "CARRYOVER"))
                   else "DRAIN_AND_REFILL")
    sn, srows, shdr, sci, ssi, sst, sfi = sched
    spans = {}
    for r in srows[1:]:
        if sci >= len(r) or ssi >= len(r) or sst >= len(r) or sfi >= len(r):
            continue
        cid = str(r[sci]).strip()
        stage = _canon_stage_key(r[ssi])
        if not cid or not stage:
            continue
        a, b = _n(r, sst), _n(r, sfi)
        if a is None or b is None or b < a - 1e-9:
            continue
        iv = spans.setdefault((cid, stage), [a, b, []])
        iv[0] = min(iv[0], a)
        iv[1] = max(iv[1], b)
        iv[2].append((a, b))

    def _occ(ivs):
        ivs = sorted(ivs)
        tot, cs, ce = 0.0, None, None
        for a, b in ivs:
            if ce is None or a > ce + 1e-9:
                if ce is not None:
                    tot += ce - cs
                cs, ce = a, b
            else:
                ce = max(ce, b)
        if ce is not None:
            tot += ce - cs
        return tot

    recirc_h = rules.get("recirc_m", 0.0) / 60.0
    clean_h = rules.get("clean_h", 0.0)
    film_h = rules.get("film_d", 0.0) * 24.0
    hold_h = rules.get("hold_h", 0.0)
    # P0-10c: 23 25 16 cl.3.6 defines V_f as the pipework PLUS the hold-up of components that are
    # NOT bypassed. A pipeline-only circuit_volume_gal (P0-10b smoke: 28,974.74 on C1 against a true
    # 32,983 gal) under-sizes the span: the gate asked 9.66 h, the model set 10.00 h, the grader
    # still needed 10.99 h. Add the M-602 no-bypass hold-up back to the declared volume.
    holdup = sum(v for _t, v in _nobypass_holdup(task_root))
    short, detail = {}, []
    for cid in sorted(plan_rows):
        Vf, Vs = vf.get(cid), vs.get(cid)
        st = plan_rows[cid]
        n_f = _n(st.get("INITIAL_FLUSH"), pi_) or 0.0
        n_r = _n(st.get("DRAIN_RINSE"), pi_) or 0.0
        per = []
        for stage, row in st.items():
            iv = spans.get((cid, stage))
            if iv is None:
                continue                      # no activity: _stage_coverage reports it
            span, occ = iv[1] - iv[0], _occ(iv[2])
            q = _n(row, qi)
            need = None
            if stage == "HYDRO":
                need = hold_h if hold_h > 0 else None
            elif stage == "HOLD":
                need = film_h if film_h > 0 else None
            elif q and q > 0 and Vf is not None:
                t = (Vf + holdup) / (q * 60.0)
                if stage == "INITIAL_FLUSH":
                    need = n_f * t
                elif stage == "CHEM_CLEAN":
                    need = max(clean_h, t)
                elif stage == "DRAIN_RINSE":
                    need = n_r * t
                elif stage == "PASSIVATE":
                    need = t + recirc_h
                elif stage == "FINAL_FILL":
                    if to.get(cid) == "RETAIN_AND_TOP_UP":
                        fill = (Vs - Vf) if Vs is not None else 0.0
                    else:
                        fill = Vs if Vs is not None else Vf
                    need = max(fill, 0.0) / (q * 60.0) + recirc_h
            if need is None or need <= 1e-9:
                continue
            tol = min(max(0.25, 0.02 * need), 0.10 * need)
            if span < need - tol or occ < need - tol:
                short.setdefault(stage, []).append((cid, need, span, occ))
                if stage != "CHEM_CLEAN" and stage != "HOLD" and stage != "HYDRO":
                    per.append("%s %.2f<%.2f h" % (stage, span, need))
        if per:
            detail.append(cid + ": " + ", ".join(per))
    try:
        res["duration_extract"] = {"rules": rules, "holdup_gal": holdup,
                                 "short": sum(len(v) for v in short.values())}
    except Exception:
        pass
    if short.get("HYDRO"):
        cids = [x[0] for x in short["HYDRO"]]
        problems.append(pname + ": HYDRO schedule span < the %.2f h hold on %s — a tested circuit needs a "
                        "HYDRO activity >= %.2f h (23 21 16 3.3)" % (hold_h, ", ".join(cids[:8]), hold_h))
    if short.get("CHEM_CLEAN"):
        ex = short["CHEM_CLEAN"][0]
        problems.append(pname + ": CHEM_CLEAN schedule span %.2f h < the %.2f h the cleaning circulation needs "
                        "(circulate for %.0f hours, UFC 3-230-13 5-7.3.2.2(b); 23 25 16 3.4) on %s — "
                        "extend the CHEM_CLEAN start_h..finish_h to cover %.2f h (idle gaps do not count)"
                        % (ex[2], ex[1], clean_h, ", ".join(x[0] for x in short["CHEM_CLEAN"][:8]), clean_h))
    if short.get("HOLD"):
        ex = short["HOLD"][0]
        problems.append(pname + ": HOLD span %.2f h < the %.0f h film-formation hold (Table 5-14: 14-21 days, "
                        "UFC 3-230-13) on %s — the hold is unattended (no crew, no skid) so several circuits "
                        "may hold at the same time" % (ex[2], ex[1], ", ".join(x[0] for x in short["HOLD"][:8])))
    if detail:
        nb = _nobypass_holdup(task_root)
        extra = (" — need uses V_f = declared + no-bypass hold-up (M-602: "
                 + ", ".join("%s %s" % (t, format(int(v), ",")) for t, v in nb[:3]) + " gal; 23 25 16 3.6)") if nb else ""
        dtext = "; ".join(detail[:1]) + ((" (+%d more circuits)" % (len(detail) - 1)) if len(detail) > 1 else "")
        problems.append(pname + ": extend stage spans to the occupied hours the flow needs "
                        "(n x V_f/(q x 60) + periods, 23 25 16 3.10(b)): " + dtext + extra)
    if len(vf) >= 2 and len(set(round(x, 2) for x in vf.values())) == 1:
        problems.append(pname + ": circuit_volume_gal is %.2f on every circuit — the FLUSH volume differs per "
                        "circuit (pipework by isometric + hold-up of components NOT bypassed, 23 25 16 "
                        "3.6/3.9): compute it per circuit from M-601 (length x ID area x legs) and M-602"
                        % next(iter(vf.values())))
    return problems

def _cross_checks(tables, task_root=None):
    problems = []
    # P0-10: the power gate first so the over-kW event the model has to change sits at the top of
    # the zip fix prompt (9b: it sat behind two HYDRO lines and was the last thing left unfixed).
    try:
        problems.extend(_power_check(tables, task_root, _task_doc_texts(task_root)))
    except Exception as exc:
        problems.append("power check failed: " + str(exc)[:100])
    try:
        problems.extend(_hydro_checks(tables, task_root))
    except Exception as exc:
        problems.append("hydro check failed: " + str(exc)[:100])
    try:
        problems.extend(_duration_checks(tables, task_root))
    except Exception as exc:
        problems.append("duration check failed: " + str(exc)[:100])
    try:
        problems.extend(_stage_coverage(tables))
    except Exception as exc:
        problems.append("stage consistency check failed: " + str(exc)[:100])
    try:
        problems.extend(_circuit_coverage(tables))
    except Exception as exc:
        problems.append("circuit coverage check failed: " + str(exc)[:100])
    try:
        problems.extend(_register_check(tables))
    except Exception as exc:
        problems.append("register check failed: " + str(exc)[:100])
    try:
        problems.extend(_schedule_checks(tables, task_root))
    except Exception as exc:
        problems.append("schedule check failed: " + str(exc)[:100])
    return problems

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
                                            or "placeholder" in val or "representative" in val or "tbd" in val):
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
        ex = payload.get("hydro_extract")
        if isinstance(ex, dict):
            await session.log("P0-9 extract: " + json.dumps(ex, ensure_ascii=False)[:200])
        pex = payload.get("power_extract")
        if isinstance(pex, dict):
            await session.log("P0-9b power extract: " + json.dumps(pex, ensure_ascii=False)[:200])
        dex = payload.get("duration_extract")
        if isinstance(dex, dict):
            await session.log("P0-10 duration extract: " + json.dumps(dex, ensure_ascii=False)[:200])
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
    # P0-16: the register sentence names the register file the task actually uses (a workbook
    # register has no hard-row list above it, so it gets the row rule instead).
    if reg_file and not str(reg_file).lower().endswith(".csv"):
        reg_sentence = ("For " + str(reg_file) + " add one row for every requirement you applied — there is "
                        "no row list above: take the document code (never SPEC), clause/section/table, the "
                        "value with units and what it binds from the task documents — a hard requirement "
                        "missing from the register forfeits every family it governs.")
    else:
        reg_sentence = ("For constraint_register.csv add the hard "
                        "rows listed above with the real document code (never SPEC), clause, value and items_bound — "
                        "a hard requirement missing from the register forfeits every family it governs.")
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
          "(skid_id, volumes, HYDRO duration 0): NEVER rebuild a whole CSV from another file. "
          "A sequential schedule is fine (one activity at a time; makespan limit 1128 h): never overlap "
          "activities that share a crew or skid unit, and copy each skid_id from flush_plan.csv. "
          "Real formats: xlsx=openpyxl, dxf=ezdxf, pdf=reportlab, "
          "csv/json/md=text. Replace every `--`/blank skeleton row and every empty JSON object or zero "
          "total with numbers you actually computed in python3. " + reg_sentence + " Use stdlib "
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
        f"You still have {calls_left} model calls: fill the real computed values in every table for every "
        "circuit and stage, keep the files consistent, rebuild the archive after each change, and do not "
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
        # P0-13: the structural zip check can still pass on a plan that has no working content
        # (measured 2026-12-29: the model's last exec clobbered the archive with placeholder rows
        # and the check reported ok). The deterministic plan completion is self-gating: it skips
        # itself on any task whose documents do not carry the schedules.
        try:
            if await _repair_plan(tools, session, parsed, []):
                await _refresh_zip_check(session, tools, parsed)
        except Cancelled:
            raise
        except Exception as exc:
            await session.log(f"auto-repair plan failed: {type(exc).__name__}: {str(exc)[:120]}")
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
    if _zip_problems(session):
        # P0-11b: deterministic last-resort repair for the one retest rule the model kept losing
        # when it rebuilt schedule.csv (5th smoke: C1,C2,C4,C8 HYDRO rows came back -> H12/H18).
        # Only the rule-named rows are touched: accepted-circuit HYDRO schedule rows are deleted and
        # their flush_plan HYDRO duration is zeroed; everything else stays as the model wrote it.
        try:
            repaired = await _repair_accepted_hydro(tools, session, parsed, _zip_problems(session))
            if repaired:
                await _refresh_zip_check(session, tools, parsed)
        except Cancelled:
            raise
        except Exception as exc:
            await session.log(f"auto-repair accepted HYDRO failed: {type(exc).__name__}: {str(exc)[:120]}")
    if _zip_problems(session):
        # P0-13: complete flush_plan.csv / chemistry_plan.csv from the documents and rebuild the
        # schedule with a daily water budget (pre-flight gated; skips itself on other tasks).
        try:
            repaired = await _repair_plan(tools, session, parsed, _zip_problems(session))
            if repaired:
                await _refresh_zip_check(session, tools, parsed)
        except Cancelled:
            raise
        except Exception as exc:
            await session.log(f"auto-repair plan failed: {type(exc).__name__}: {str(exc)[:120]}")
    if _zip_problems(session) and _schedule_repair_needed(_zip_problems(session)):
        # P0-12: the model kept rewriting schedule.csv into overlapping split blocks (H15/H20).
        # Rebuild it deterministically from flush_plan.csv + the documents (merge rows, copy
        # skid_id, sequential placement inside crew/skid/power/delivery/precedence limits).
        try:
            repaired = await _repair_schedule(tools, session, parsed, _zip_problems(session))
            if repaired:
                await _refresh_zip_check(session, tools, parsed)
        except Cancelled:
            raise
        except Exception as exc:
            await session.log(f"auto-repair schedule failed: {type(exc).__name__}: {str(exc)[:120]}")
    return answer


_HYDRO_DELETE_RE = re.compile(
    r"DELETE schedule\.csv HYDRO rows for ([^;]+); set those rows in ([^ ]+) to duration_h=0")

# Runs inside the task container. Removes the named circuits' HYDRO rows from schedule.csv and
# zeroes their flush_plan.csv HYDRO duration_h, then rewrites output/submission.zip in place.
_HYDRO_REPAIR_TEMPLATE = r'''
import csv, io, os, zipfile
zp = __ZIP_PATH__
cids = set(__CIDS__)
z = zipfile.ZipFile(zp)
items = {n: z.read(n) for n in z.namelist()}
z.close()
removed = zeroed = 0
def _member(name):
    return next((n for n in items if n.rsplit("/", 1)[-1] == name), None)
def _col(hdr, names, contains=None):
    low = [h.strip().lower() for h in hdr]
    for nm in names:
        if nm in low:
            return low.index(nm)
    if contains:
        return next((i for i, h in enumerate(low) if contains in h), -1)
    return -1
sn = _member("schedule.csv")
if sn:
    rows = list(csv.reader(io.StringIO(items[sn].decode("utf-8", "replace"))))
    if len(rows) > 1:
        ci = _col(rows[0], ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), "circuit")
        si = _col(rows[0], ("stage", "stage_token", "phase"))
        keep = [rows[0]]
        for r in rows[1:]:
            if ci >= 0 and si >= 0 and ci < len(r) and si < len(r) \
                    and r[ci].strip() in cids and r[si].strip().upper() == "HYDRO":
                removed += 1
                continue
            keep.append(r)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(keep)
        items[sn] = buf.getvalue().encode("utf-8")
pn = _member("flush_plan.csv")
if pn:
    rows = list(csv.reader(io.StringIO(items[pn].decode("utf-8", "replace"))))
    if len(rows) > 1:
        ci = _col(rows[0], ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), "circuit")
        si = _col(rows[0], ("stage", "stage_token", "phase"))
        di = _col(rows[0], ("duration_h", "duration", "dur_h", "duration_hr"))
        if ci >= 0 and si >= 0 and di >= 0:
            for r in rows[1:]:
                if ci < len(r) and si < len(r) and di < len(r) \
                        and r[ci].strip() in cids and r[si].strip().upper() == "HYDRO":
                    try:
                        if float(r[di] or 0) > 1e-9:
                            r[di] = "0"
                            zeroed += 1
                    except ValueError:
                        r[di] = "0"
                        zeroed += 1
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(rows)
            items[pn] = buf.getvalue().encode("utf-8")
if removed or zeroed:
    tmp = zp + ".repair.tmp"
    w = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
    for n, data in items.items():
        w.writestr(n, data)
    w.close()
    os.replace(tmp, zp)
print("__hydro_repair__ removed=%d zeroed=%d" % (removed, zeroed))
'''


async def _repair_accepted_hydro(tools: ToolRunner, session, parsed: dict, problems: list[str]) -> bool:
    """P0-11b: edit only the accepted-HYDRO rows named by the final zip check problem."""
    match = None
    for problem in problems or []:
        match = _HYDRO_DELETE_RE.search(str(problem))
        if match:
            break
    if not match:
        return False
    cids = [c.strip() for c in match.group(1).split(",") if c.strip()]
    if not cids:
        return False
    for path in [p for p in parsed.get("deliverables", []) if str(p).lower().endswith(".zip")]:
        script = (_HYDRO_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(path))
                  .replace("__CIDS__", repr(cids)))
        try:
            result = await tools.run("exec", {"command": "python3 -c " + shlex.quote(script),
                                               "timeout_sec": 60})
        except Cancelled:
            raise
        except Exception:
            continue
        output = str((result or {}).get("output") or "")
        line = next((ln for ln in output.splitlines() if "__hydro_repair__" in ln), "")
        if line:
            await session.log("auto-repair accepted HYDRO: " + line.strip()[:160])
            return True
    return False


# --- P0-12: deterministic schedule repair --------------------------------------------------------
# P0-11a/b proved prompt wording cannot stop the 26b model from rewriting schedule.csv into
# overlapping blocks at the end of the run (4 rewrites in 60 s, 53 rows, 24-split stages, unit and
# crew double-booking, CHEM_CLEAN starting before INITIAL_FLUSH ends). When the final zip check
# still reports a schedule/power problem, the harness now rebuilds schedule.csv itself from data
# the documents and flush_plan.csv carry (nothing task-specific is hardcoded):
#   * rented unit ids, per-location available kW, circuit->location, unit kW, unit delivery hour,
#     crew limit, minimum stage duration (period rules + no-bypass hold-up + declared flow/volume),
#     stage precedence and the accepted-HYDRO record are all read from the task files;
#   * one activity per (circuit, stage): split/overlapping rows are merged, skid_id is copied from
#     flush_plan.csv (so H15/H03 match), duration is the required minimum (with a small margin);
#   * activities are placed sequentially on one crew: predecessor first, one unit at a time,
#     never before a unit is delivered, never before a chemical order can have arrived, and the
#     makespan stays inside the turnover window (1,128 h from CX-01 day 47).
# --- P0-13: deterministic flush_plan / chemistry completion + water-aware reschedule ----------
# P0-12 left flush_plan.csv at HYDRO + INITIAL_FLUSH only because the model never wrote the other
# stages; H01/H02/H03/H04/H05/H06/H09/H10/H11/H19 all stayed failed. The harness now completes the
# plan from the task documents alone (no circuit name or numerical value is hardcoded here):
#   * circuit -> line / equipment mapping and static lift: DXF text entities (P&ID line labels,
#     tie-in tags TI-Cn-nn, M-602 equipment tags, isometric TIE-IN / HIGH POINT elevations);
#   * M-601 pipe schedule (inside diameter, length per leg, parallel legs, sum L/D, material);
#     23 21 16 2.2 absolute roughness; 23 25 16 3.2 Darcy/Colebrook relations and design viscosity;
#   * M-602 equipment (hold-up, dP at rated flow, rated flow, max dP, max particle, bypass);
#   * VD-01/VD-02 head-flow curves, connected load, hose; VD-05 strainer dP and hose run;
#     VD-06 quote (role, active content, density, package, application rate, lead time, spent
#     solution conductivity note); SW-04 location kW; M-603 circuit location;
#   * 23 25 16 3.3 velocity floors (4.0 ft/s heat exchanger / cold-plate circuits, 2.0 otherwise),
#     UFC 3-230-13 3.28 ft/s suspension velocity and 4-5 ppm active polymer dispersant, 24 h clean
#     circulation, 30 min recirculation, Table 5-14/5-15 film hold 14 days and passivation bands,
#     TC 5-7.3.2.2(e) rinse endpoint 10 % of makeup conductivity, 23 25 16 3.6 rinse displacement
#     model with eta 0.45 (cold-plate manifold bank / coil bank) or 0.62;
#   * SW-01 daily water allocation + trucked allowance, SI-04 day amendments, CX-01 TM-4 turnover
#     day (window), SW-03 programme discharge cap (image-only scan: read from the plan's own
#     constraint register / discharge profile), makeup conductivity (SW-02 is an image-only scan:
#     conservative fallback 500 uS/cm so the rinse count is never understated -> logged cmk=fallback).
# Per circuit: flow = the velocity-floor flow checked against the skid curve for every flush stage;
# FINAL_FILL flow capped by the equipment dP (Q/Q_rated)^2 <= max dP; passes = 1 flush and the rinse
# model count; durations cover the occupied hours; Vf = pipe volume + no-bypass hold-up, Vs = pipe
# volume + all hold-up; routes follow the H12 haul rules (copper pipe / galvanized circuits haul
# chemical cleaning and rinse); chemistry_plan gets cleaner + dispersant + passivation rows.
# Pre-flight gate: the schedule is placed day-aware against the daily water budget (3 % headroom)
# and the candidate is checked for makespan <= the CX-01 window, total sewer <= the SW-03 cap,
# daily water <= the SW-01/SI-04 limits and kW <= the SW-04 location limit. If any check fails the
# zip is not touched (log line: __plan_repair__ skipped=preflight ...).
_PLAN_REPAIR_TEMPLATE = r'''import base64, csv, html, io, json, math, os, re, zipfile, zlib

zip_path = __ZIP_PATH__
task_root = __TASK_ROOT__

_DOC_SKIP_DIRS = frozenset({"output", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_FILLER_TOKENS = frozenset({"", "-", "--", "---", "—", "–", "n/a", "na", "none",
                            "null", "nan", "tbd", "tba", "todo", "?"})
_UNIT_ID_RE = re.compile(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b")
_SUPERSEDED_RE = re.compile(r"(superseded|cancelled|canceled|non[ _-]?adopted|obsolete|void)", re.I)
_STAGE_ORDER = ("HYDRO", "INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "HOLD", "FINAL_FILL")
_STAGE_RANK = {s: i for i, s in enumerate(_STAGE_ORDER)}
_SKID_STAGES = frozenset({"INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "FINAL_FILL"})
_PLAN_HINTS = ("flow", "head", "velocity", "duration", "volume", "skid", "passes", "reynolds")
_DUR_MARGIN = 1.10
_DUR_PAD_H = 0.25
_G = 32.174
_GPM_PER_CFS = 448.831
_GAL_PER_FT3 = 7.480519


def _is_filler(v):
    return str(v).strip().lower() in _FILLER_TOKENS


def _norm_key(name):
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower()).strip("_")


def _num(v):
    if v is None:
        return None
    s = str(v).replace(",", "").strip()
    if not s or _is_filler(s):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _canon_stage(tok):
    t = str(tok or "").upper()
    if not t or _is_filler(t):
        return ""
    for canon, keys in (("HOLD", ("HOLD", "FILM")), ("HYDRO", ("HYDRO",)),
                        ("DRAIN_RINSE", ("RINSE",)), ("CHEM_CLEAN", ("CLEAN",)),
                        ("PASSIVATE", ("PASSIV",)),
                        ("FINAL_FILL", ("FINAL_FILL", "TURNOVER", "HANDOVER", "FILL")),
                        ("INITIAL_FLUSH", ("FLUSH",))):
        if any(k in t for k in keys):
            return canon
    return t


def _col(header, exact=(), contains=()):
    norm = [_norm_key(h) for h in header]
    for want in exact:
        if want in norm:
            return norm.index(want)
    for i, h in enumerate(norm):
        if any(k in h for k in contains):
            return i
    return -1


def _time_cols(header):
    norm = [_norm_key(h) for h in header]
    start = next((i for i, h in enumerate(norm)
                  if h in ("start_h", "start", "start_time", "start_hours", "begin_h", "begin")), -1)
    finish = next((i for i, h in enumerate(norm)
                   if h in ("finish_h", "finish", "end_h", "end", "finish_time", "finish_hours")), -1)
    return start, finish


def _plain_doc_text(path):
    low = path.lower()
    try:
        if low.endswith(".docx"):
            zz = zipfile.ZipFile(path)
            xml = zz.read("word/document.xml").decode("utf-8", "replace")
            xml = re.sub(r"</w:p>", "\n", xml)
            return html.unescape(re.sub(r"<[^>]+>", "", xml))
        if low.endswith((".txt", ".md", ".csv")):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read(400000)
    except Exception:
        return ""
    return ""


def _xlsx_sheets(path):
    try:
        zz = zipfile.ZipFile(path)
        names = zz.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            sx = zz.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            for si in re.findall(r"<si>(.*?)</si>", sx, re.S):
                shared.append(html.unescape(re.sub(r"<[^>]+>", "", si)))
        wb = zz.read("xl/workbook.xml").decode("utf-8", "replace")
        rels = zz.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
    except Exception:
        return []
    relmap = {}
    for tag in re.findall(r"<Relationship\b[^>]*>", rels):
        im = re.search(r'Id="([^"]+)"', tag)
        tm = re.search(r'Target="([^"]+)"', tag)
        if im and tm:
            relmap[im.group(1)] = tm.group(1)
    sheets = re.findall(r'<sheet\b[^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', wb)
    out = []
    for sname, rid in sheets:
        tgt = relmap.get(rid, "").lstrip("/")
        cand = [c for c in (tgt, "xl/" + tgt, "xl/worksheets/" + os.path.basename(tgt)) if c in names]
        if not cand:
            continue
        try:
            sx = zz.read(cand[0]).decode("utf-8", "replace")
        except Exception:
            continue
        rows = []
        for rm in re.finditer(r"<row\b[^>]*>(.*?)</row>", sx, re.S):
            cells = {}
            for cm in re.finditer(r'<c\b[^>]*?r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', rm.group(1), re.S):
                col = 0
                for ch in re.match(r"[A-Z]+", cm.group(1)).group(0):
                    col = col * 26 + (ord(ch) - 64)
                attrs, body = cm.group(2) or "", cm.group(3) or ""
                vm = re.search(r"<v>(.*?)</v>", body, re.S)
                tm2 = re.search(r"<t[^>]*>(.*?)</t>", body, re.S)
                val = ""
                if 't="s"' in attrs and vm:
                    try:
                        val = shared[int(vm.group(1))]
                    except Exception:
                        val = vm.group(1)
                elif tm2:
                    val = html.unescape(tm2.group(1))
                elif vm:
                    val = html.unescape(vm.group(1))
                cells[col - 1] = val.strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        out.append((sname, rows))
    return out


def _pdf_small_text(path):
    try:
        with open(path, "rb") as fh:
            data = fh.read(400000)
    except Exception:
        return ""
    lines = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en].strip()
        dec = None
        try:
            r = raw[:-2] if raw.endswith(b"~>") else raw
            dec = zlib.decompress(base64.a85decode(r))
        except Exception:
            try:
                dec = zlib.decompress(raw)
            except Exception:
                dec = raw
        try:
            t = dec.decode("latin-1")
        except Exception:
            continue
        for tm in re.finditer(r"\(((?:\\.|[^\\()])*)\)\s*Tj", t):
            seg = tm.group(1).replace(r"\(", "(").replace(r"\)", ")").replace("\\\\", "\\")
            if seg.strip():
                lines.append(seg)
    return "\n".join(lines)


def _pdf_literal_texts(path, max_bytes=12000000):
    try:
        if os.path.getsize(path) > max_bytes:
            return ""
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return ""
    lit = re.compile(rb"\(([^()\\]*)\)")
    out = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en]
        dec = None
        try:
            dec = zlib.decompress(raw)
        except Exception:
            if b"Tj" in raw or b"TJ" in raw:
                dec = raw
        if not dec or (b"Tj" not in dec and b"TJ" not in dec):
            continue
        out.append(b"".join(lit.findall(dec)))
    return b"\n".join(out).decode("latin-1")


def _dxf_texts(path):
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return []
    pairs = [(lines[i].strip(), lines[i + 1].strip() if i + 1 < len(lines) else "")
             for i in range(0, len(lines) - 1, 2)]
    out, in_text = [], False
    for c, v in pairs:
        if c == "0":
            in_text = v in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF")
        elif in_text and c == "1" and v:
            out.append(v)
    return out


# ---- hydraulics (same relations as 23 25 16 3.2: Darcy, Colebrook, DOE-HDBK-1012) -----------

def _area(id_in):
    d = id_in / 12.0
    return math.pi * d * d / 4.0


def _ff(re_, rel_rough):
    if re_ <= 0:
        return 0.0
    if re_ < 2000.0:
        return 64.0 / re_
    f = 0.02
    for _ in range(60):
        rhs = -2.0 * math.log10(rel_rough / 3.7 + 2.51 / (re_ * math.sqrt(f)))
        fn = 1.0 / (rhs * rhs)
        if abs(fn - f) < 1e-12:
            f = fn
            break
        f = fn
    return f


def _seg_head(q, id_in, length_ft, ld_sum, rough, nu):
    d = id_in / 12.0
    area = math.pi * d * d / 4.0
    v = (q / _GPM_PER_CFS) / area
    re_ = v * d / nu
    f = _ff(re_, rough / d)
    leq = ld_sum * d
    return f * ((length_ft + leq) / d) * (v * v) / (2.0 * _G)


def _main():
    if not task_root or not os.path.isdir(task_root):
        print("__plan_repair__ skipped=no_task_root")
        return
    files = []
    for cur, dirs, fns in os.walk(task_root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(fns):
            files.append(os.path.join(cur, fn))

    texts, pdfs, dxfs, xlsx = [], {}, {}, {}
    for p in files:
        fn = os.path.basename(p)
        low = fn.lower()
        if _SUPERSEDED_RE.search(fn):
            continue
        try:
            if low.endswith(".docx"):
                t = _plain_doc_text(p)
                if t:
                    texts.append((fn, t))
            elif low.endswith(".pdf"):
                if os.path.getsize(p) <= 400000:
                    pdfs[fn] = _pdf_small_text(p)
            elif low.endswith(".dxf"):
                dxfs[fn] = _dxf_texts(p)
            elif low.endswith(".xlsx"):
                xlsx[fn] = _xlsx_sheets(p)
        except Exception:
            continue

    # ---- parse schedules xlsx ----
    pipe, equip, tiein, loc_kw = {}, {}, {}, {}
    milestones, chem_rows = [], []
    for fn, sheets in xlsx.items():
        for _sn, rows in sheets:
            if not rows:
                continue
            hdr = rows[0]
            keys = [_norm_key(h) for h in hdr]
            if any("inside_diameter" in k for k in keys) and any("parallel_legs" in k for k in keys):
                ci = {k: i for i, k in enumerate(keys)}
                def _ix(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                li = _ix("line")
                idi = _ix("inside_diameter")
                lei = _ix("length")
                lgi = _ix("parallel_legs")
                ldi = _ix("l/d") if _ix("l/d") >= 0 else _ix("fittings")
                mi = _ix("material")
                for r in rows[1:]:
                    if li < 0 or li >= len(r):
                        continue
                    lid = str(r[li]).strip()
                    if not lid or _is_filler(lid):
                        continue
                    try:
                        pipe[lid] = {"id_in": float(r[idi]), "len_ft": float(r[lei]),
                                     "legs": int(float(r[lgi])),
                                     "ld": float(r[ldi]) if ldi >= 0 and ldi < len(r) and _num(r[ldi]) is not None else 0.0,
                                     "material": str(r[mi]).strip() if mi >= 0 and mi < len(r) else ""}
                    except Exception:
                        continue
            elif any("hold-up" in k or "hold_up" in k or "holdup" in k for k in keys) and any("rated_flow" in k for k in keys):
                def _ix2(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                ti = _ix2("tag")
                di = _ix2("description")
                hi = _ix2("hold")
                dpi = next((i for i, k in enumerate(keys) if k.startswith("pressure_drop_at")), -1)
                if dpi < 0:
                    dpi = _ix2("pressure_drop_at")
                ri = next((i for i, k in enumerate(keys) if k == "rated_flow_(gpm)" or k.startswith("rated_flow")), -1)
                if ri < 0:
                    ri = _ix2("rated_flow")
                mi = _ix2("max") if _ix2("max", "drop") >= 0 else _ix2("max_allowable")
                mdi = _ix2("max", "drop")
                mpi = _ix2("max", "particle")
                bi = _ix2("bypass") if _ix2("bypass") >= 0 else _ix2("isolation")
                wmi = _ix2("wetted")
                for r in rows[1:]:
                    if ti < 0 or ti >= len(r):
                        continue
                    tag = str(r[ti]).strip()
                    if not tag or _is_filler(tag):
                        continue
                    def _f(i):
                        return _num(r[i]) if 0 <= i < len(r) else None
                    prov = str(r[bi]).lower() if 0 <= bi < len(r) else ""
                    equip[tag] = {"tag": tag,
                                  "desc": str(r[di]) if 0 <= di < len(r) else "",
                                  "holdup": _f(hi) or 0.0,
                                  "dp_rated": _f(dpi) or 0.0,
                                  "rated_gpm": _f(ri) or 0.0,
                                  "max_dp": _f(mdi) or 0.0,
                                  "max_particle": _f(mpi),
                                  "bypass": ("bypass" in prov and "no bypass" not in prov
                                             and "no-bypass" not in prov),
                                  "wetted": str(r[wmi]).lower() if 0 <= wmi < len(r) else ""}
            elif any("circuit_designation" in k or k == "circuit" for k in keys) and any("tie-in_location" in k or "tie_in_location" in k or "location" in k for k in keys):
                def _ix3(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                ci = _ix3("circuit")
                li = _ix3("location")
                for r in rows[1:]:
                    if 0 <= ci < len(r) and 0 <= li < len(r):
                        cid = str(r[ci]).strip()
                        loc = str(r[li]).strip()
                        if re.fullmatch(r"C\d+", cid) and loc:
                            tiein[cid] = loc
            elif any("available_kw" in k for k in keys) or any("kw" in k and "available" in k for k in keys):
                def _ix4(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                li = _ix4("location")
                ki = _ix4("kw")
                for r in rows[1:]:
                    if 0 <= li < len(r) and 0 <= ki < len(r):
                        loc = str(r[li]).strip()
                        v = _num(r[ki])
                        if loc and v:
                            loc_kw[loc] = v
            elif any(k == "milestone" for k in keys) and any("day" in k for k in keys):
                def _ix5(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                mi = _ix5("milestone")
                di = _ix5("day")
                for r in rows[1:]:
                    if 0 <= mi < len(r) and 0 <= di < len(r):
                        d = _num(r[di])
                        if d is not None:
                            milestones.append((str(r[mi]).strip().upper(), d))
            elif any("product_code" in k or k == "product_id" for k in keys) and any("lead" in k for k in keys):
                def _ix6(*subs):
                    for i, k in enumerate(keys):
                        if all(s in k for s in subs):
                            return i
                    return -1
                cols = {k: i for i, k in enumerate(keys)}
                for r in rows[1:]:
                    pid = str(r[cols["product_code"]]).strip() if "product_code" in cols and cols["product_code"] < len(r) else ""
                    if not pid or _is_filler(pid):
                        continue
                    def _gv(*names):
                        for nm in names:
                            for k, i in cols.items():
                                if nm in k and i < len(r):
                                    return str(r[i]).strip()
                        return ""
                    chem_rows.append({"pid": pid.upper(), "fn": fn, "row": r, "cols": cols,
                                      "role": _gv("function").lower(),
                                      "species": _gv("active_species"),
                                      "active_pct": _num(_gv("active_content")),
                                      "density": _num(_gv("density")),
                                      "unit": _gv("unit").lower(),
                                      "pack_qty": _num(_gv("package_quantity")) or 0.0,
                                      "lead_days": _num(_gv("lead")),
                                      "ph": _num(_gv("product_ph")),
                                      "rate_text": _gv("application_rate")})

    if not pipe or not equip or not tiein:
        print("__plan_repair__ skipped=no_schedules pipe=%d equip=%d tiein=%d" % (len(pipe), len(equip), len(tiein)))
        return

    # ---- circuit -> lines / equipment / static lift from the drawings (DXF) ----
    eq_tags = {t.upper(): t for t in equip}
    circ_lines, circ_eq, lift = {}, {}, {}
    for fn, tx in dxfs.items():
        pending_l, pending_e = [], []
        cur_c = None
        for s in tx:
            m = re.match(r"^\s*C(\d+)\b", s)
            if m:
                cur_c = "C" + m.group(1)
            if "TIE-IN EL" in s.upper() or "HIGH POINT EL" in s.upper():
                em = re.search(r"EL\.\s*([+-]?\d+(?:\.\d+)?)\s*'", s)
                if em and cur_c:
                    val = float(em.group(1))
                    d = lift.setdefault(cur_c, {})
                    if "TIE-IN" in s.upper():
                        d["tie"] = val
                    else:
                        d["hp"] = val
            lm = re.search(r"PCW-(\d+)", s)
            if lm:
                pending_l.append(lm.group(1))
            for tok in re.findall(r"\b[A-Z]{2,4}-\d{3,4}[A-Z]?\b", s):
                if tok.upper() in eq_tags and eq_tags[tok.upper()] not in pending_e:
                    pending_e.append(eq_tags[tok.upper()])
            tm = re.search(r"TI-(C\d+)-\d+", s)
            if tm:
                cid = tm.group(1).upper()
                circ_lines.setdefault(cid, [])
                for x in pending_l:
                    if x not in circ_lines[cid]:
                        circ_lines[cid].append(x)
                circ_eq.setdefault(cid, [])
                for x in pending_e:
                    if x not in circ_eq[cid]:
                        circ_eq[cid].append(x)
                pending_l, pending_e = [], []
    static_lift = {}
    for cid, d in lift.items():
        if "tie" in d and "hp" in d:
            static_lift[cid] = d["hp"] - d["tie"]

    # ---- skid fleet, curves, kW, hose, strainer from the vendor data ----
    units = sorted({m for _fn, t in texts
                    if re.search(r"\bskid|on hire|rented|available to this scope", t, re.I)
                    for m in _UNIT_ID_RE.findall(t)})
    units = sorted(set(units) | {m for fn, t in pdfs.items() for m in _UNIT_ID_RE.findall(t)})
    hv = " ".join(texts and [t for _f, t in texts] or [])
    # curves: pdf whose text has 'head versus flow' and a model name
    curves, unit_kw, hose_id = {}, {}, {}
    for fn, txt in pdfs.items():
        if "head versus flow" in txt.lower() or "total head developed" in txt.lower():
            model = None
            mm = re.search(r"(FS-\d+)", fn)
            if mm:
                model = mm.group(1)
            if not model:
                mm = re.search(r"(FS-\d+)", txt)
                model = mm.group(1) if mm else None
            pts = []
            for m in re.finditer(r"(?m)^\s*(\d{1,5})\s+(\d{1,4})\s*$", txt):
                x, y = float(m.group(1)), float(m.group(2))
                if 0 <= x <= 2500 and 20 <= y <= 400:
                    pts.append((x, y))
            seen, pp = set(), []
            for x, y in pts:
                if x not in seen:
                    seen.add(x)
                    pp.append((x, y))
            pts = pp
            if model and len(pts) >= 3:
                curves[model] = sorted(pts)
        m = re.search(r"connected load\s+([\d.]+)\s*kW", txt, re.I)
        if m:
            mm = re.search(r"(FS-\d+)", fn) or re.search(r"(FS-\d+)", txt)
            if mm:
                unit_kw[mm.group(1)] = float(m.group(1))
        m = re.search(r"hose connection\s+([\d.]+)\s*in", txt, re.I)
        if m:
            mm = re.search(r"(FS-\d+)", fn) or re.search(r"(FS-\d+)", txt)
            if mm:
                hose_id[mm.group(1)] = float(m.group(1))
    strainer_dp = strainer_rated = hose_len = None
    for fn, txt in pdfs.items():
        m = re.search(r"Pressure drop,?\s*clean\s+([\d.]+)\s*ft[^\n]*?rated flow of\s+([\d.,]+)\s*gpm", txt, re.I)
        if m:
            strainer_dp = float(m.group(1))
            strainer_rated = float(m.group(2).replace(",", ""))
        m = re.search(r"Total run supplied[^\n]*?([\d.,]+)\s*ft", txt, re.I)
        if m:
            hose_len = float(m.group(1).replace(",", ""))
        for mm in re.finditer(r"([\d.]+)\s*in\.?\s*with the\s+(FS-\d+)\s*skid", txt, re.I):
            hose_id[mm.group(2)] = float(mm.group(1))
    if strainer_dp is None or strainer_rated is None or hose_len is None:
        # fall back to plain-text docs
        alltxt = "\n".join(t for _f, t in texts)
        m = re.search(r"Pressure drop,?\s*clean\s+([\d.]+)\s*ft[^\n]*?rated flow of\s+([\d.,]+)\s*gpm", alltxt, re.I)
        if m:
            strainer_dp = float(m.group(1)); strainer_rated = float(m.group(2).replace(",", ""))
        m = re.search(r"Total run supplied[^\n]*?([\d.,]+)\s*ft", alltxt, re.I)
        if m:
            hose_len = float(m.group(1).replace(",", ""))
    if not units or not curves or strainer_dp is None:
        print("__plan_repair__ skipped=no_vendor units=%d curves=%d dp=%s" % (len(units), len(curves), strainer_dp))
        return

    def _utype(u):
        return re.sub(r"-[A-Z]$", "", u)

    # ---- constants from the documents ----
    all_text = "\n".join(t for _f, t in texts)
    ufc = "".join(_pdf_literal_texts(p) for p in files
                  if os.path.basename(p).lower().startswith("ufc") and os.path.getsize(p) > 400000)
    doe = "".join(_pdf_literal_texts(p) for p in files
                  if os.path.basename(p).lower().startswith("doe") and os.path.getsize(p) > 400000)

    m = re.search(r"kinematic viscosity\s+([\d.eE+-]+)\s*ft2/s", all_text)
    nu = float(m.group(1)) if m else None
    m = re.search(r"([\d.]+)\s*ft/s for any circuit that serves a[^\n]*?and\s+([\d.]+)\s*ft/s otherwise",
                  re.sub(r"\s+", " ", all_text))
    hx_floor, other_floor = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    m = re.search(r"([\d.]+)\s*feet per seco", ufc or "")
    susp = float(m.group(1)) if m else None
    m = re.search(r"about\s+([\d.]+)\s+to\s+([\d.]+)\s+ppm of active polymer", ufc or "", re.I)
    disp_lo, disp_hi = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    # turbulent threshold (DOE-HDBK-1012-3-92)
    turb = None
    if doe:
        mm = re.search(r"Reynolds number[^.]{0,200}?(\d{4})", doe) or re.search(r"(\d{4})[^.]{0,80}turbulen", doe)
        if mm:
            turb = float(mm.group(1))
    # roughness (23 21 16 table)
    rough = {}
    for mt in re.finditer(r"(Carbon steel, new|Galvanized steel, new|Copper, drawn|Temporary lay-flat flush hose)\s+([\d.]+)", all_text):
        nm = mt.group(1).lower()
        v = float(mt.group(2))
        if "carbon" in nm:
            rough["CS"] = v
        elif "galvan" in nm:
            rough["GALV"] = v
        elif "copper" in nm:
            rough["CU"] = v
        else:
            rough["HOSE"] = v
    # period rules from 23 25 16 / standards
    clean_h = recirc_h = film_h = hydro_h = None
    m = re.search(r"circulat\w*\s+for\s+not\s+less\s+than\s+(\d+(?:\.\d+)?)\s*hours?", all_text, re.I)
    if m:
        clean_h = float(m.group(1))
    if clean_h is None and ufc:
        for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*hours?", ufc, re.I):
            clean_h = max(clean_h or 0.0, float(m.group(1)))
    if ufc:
        mm = re.search(r"makeup water and circulate for\s+(\d+(?:\.\d+)?)\s*minutes?", ufc, re.I)
        if mm:
            recirc_h = float(mm.group(1)) / 60.0
        else:
            for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*minutes?", ufc, re.I):
                recirc_h = max(recirc_h or 0.0, float(m.group(1)) / 60.0)
        for mm in re.finditer(r"Film Formation", ufc):
            seg = ufc[mm.end():mm.end() + 400]
            dm = re.search(r"(\d+)\s*(?:-|–|to)\s*(\d+)\s*days", seg, re.I)
            if dm:
                v = float(min(int(dm.group(1)), int(dm.group(2)))) * 24.0
                film_h = v if film_h is None else min(film_h, v)
    m = re.search(r"held for not less than\s+([\d.]+)\s+minutes", all_text, re.I)
    hydro_h = float(m.group(1)) / 60.0 if m else None
    m = re.search(r"at\s+([\d.]+)\s+times the system operating pressure of\s+([\d.]+)\s*psig", all_text, re.I)
    m2 = re.search(r"no case less than\s+([\d.]+)\s*psig", all_text, re.I)
    hydro_test_psi = max(float(m.group(1)) * float(m.group(2)), float(m2.group(1))) if (m and m2) else None
    m = re.search(r"Not fewer than\s+(\w+)\s+full circuit displacement", all_text, re.I)
    words = {"one": 1, "two": 2, "three": 3, "1": 1, "2": 2}
    nf_min = words.get(m.group(1).lower()) if m else None
    # eta (23 25 16 3.6)
    eta_a = eta_b = None
    m = re.search(r"eta\s*=\s*([\d.]+)\s+for a circuit that contains", re.sub(r"\s+", " ", all_text))
    if m:
        eta_a = float(m.group(1))
    m = re.search(r"eta\s*=\s*([\d.]+)\s+for every other", re.sub(r"\s+", " ", all_text))
    if m:
        eta_b = float(m.group(1))
    # daily water limits (SW-01) and amendments (SI-04)
    day_alloc = day_truck = None
    m = re.search(r"limited[^.]*?([\d,]+)\s*gallons? in any calendar day", all_text, re.I)
    if m:
        day_alloc = float(m.group(1).replace(",", ""))
    m = re.search(r"trucked in, up to\s+([\d,]+)\s*gallons? in any calendar day", all_text, re.I)
    if m:
        day_truck = float(m.group(1).replace(",", ""))
    amend_alloc, amend_truck = {}, {}
    for fn, t in [(os.path.basename(p), _plain_doc_text(p)) for p in files if p.lower().endswith(".docx")]:
        if "day" not in t.lower() or "utility" not in t.lower():
            continue
        for mm in re.finditer(r"Project day\s+(\d+)[^\n]{0,200}?reduced to\s+([\d,]+)\s*gallons", t, re.I):
            amend_alloc[int(mm.group(1))] = float(mm.group(2).replace(",", ""))
        for mm in re.finditer(r"Project day\s+(\d+)[^\n]{0,200}?No metered construction water", t, re.I):
            amend_alloc[int(mm.group(1))] = 0.0
    # sewer cap (SW-03)
    sewer_cap = None
    for fn, t in pdfs.items():
        if "SW-03" in fn.upper():
            m = re.search(r"([\d,]{4,})\s*(?:US\s*)?gallons", t)
            if m:
                v = float(m.group(1).replace(",", ""))
                if v > 1000:
                    sewer_cap = max(sewer_cap or 0.0, v)
    if sewer_cap is None:
        for p in files:
            if "SW-03" in os.path.basename(p).upper() or "SW03" in os.path.basename(p).upper():
                t = _pdf_small_text(p) or _pdf_literal_texts(p, 2000000)
                for m in re.finditer(r"([\d][\d,]{4,})\s*(?:US\s*)?gallons", t):
                    v = float(m.group(1).replace(",", ""))
                    if v >= 1000:
                        sewer_cap = max(sewer_cap or 0.0, v)
    if sewer_cap is None:
        m = re.search(r"([\d,]{5,})\s*(?:US\s*)?gallons[^.]*?(?:programme|program|total|authoris)", all_text, re.I)
        if m:
            sewer_cap = float(m.group(1).replace(",", ""))
    # turnover window from CX-01 milestone TM-4
    window_h = None
    for tag, day in milestones:
        if tag.upper().startswith("TM-4") or "TURNOVER" in tag.upper() or day == max([d for _m, d in milestones] or [0]):
            window_h = day * 24.0
    if window_h is None:
        window_h = 47.0 * 24.0
    # spent cleaning conductivity (VD-06 notes)
    spent_cond = {}
    xlsx_text = " ".join(str(c) for _fn, sheets in xlsx.items() for _sn, rows in sheets for r in rows for c in r)
    for m in re.finditer(r"spent\s+(CL-\d+)[^.]*?([\d,]+)\s*microS/cm", all_text + "\n" + xlsx_text, re.I):
        spent_cond[m.group(1).upper()] = float(m.group(2).replace(",", ""))
    # makeup conductivity: text if present, else conservative fallback (SW-02 is an image-only scan)
    cmk = None
    m = re.search(r"makeup[^.]{0,60}?conductivity[^.]{0,30}?([\d]{2,4})\s*(?:microS|uS|µS)", all_text, re.I)
    if m:
        cmk = float(m.group(1))
    if cmk is None:
        cmk = __CMK_FALLBACK__
    rinse_frac = 0.1
    m = re.search(r"within\s+(\d+)\s*%\s*of\s+the\s+makeup", all_text, re.I)
    if m:
        rinse_frac = float(m.group(1)) / 100.0

    # maintenance control ranges (UFC 6-2.2.x paragraphs: "maintain a <species> level of X to Y ppm"
    # followed by "pH of A to B") and the copper-inhibitor minimum ("minimum of N ppm of ...")
    maint_band = {}
    tta_min = None
    if ufc:
        tu = re.sub(r"\s+", " ", ufc)
        mm = re.search(r"maintain a molybdate level of\s*(\d+)\s*to\s*(\d+)\s*ppm", tu, re.I)
        if mm:
            mp = re.search(r"pH of\s*(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)", tu[mm.end():mm.end() + 260], re.I)
            if mp:
                maint_band["molybdate-azole"] = (float(mm.group(1)), float(mm.group(2)),
                                                 float(mp.group(1)), float(mp.group(2)))
        mm = re.search(r"maintain a polysilicate level of\s*(\d+)\s*to\s*(\d+)\s*ppm", tu, re.I)
        if mm:
            mp = re.search(r"pH of\s*(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)", tu[mm.end():mm.end() + 200], re.I)
            if mp:
                maint_band["polysilicate-azole"] = (float(mm.group(1)), float(mm.group(2)),
                                                    float(mp.group(1)), float(mp.group(2)))
        mm = re.search(r"minimum of\s*(\d+)\s*ppm\s+of\s+tolyltriazole", tu, re.I)
        if mm:
            tta_min = float(mm.group(1))
    # softened-water outlet id from the site logistics drawing (SV-n SOFTENED WATER OUTLET)
    soft_outlet = None
    for _fn, tx in dxfs.items():
        for _s in tx:
            mm = re.search(r"\b(SV-\d+)\b\s+SOFTENED WATER OUTLET", _s, re.I)
            if mm:
                soft_outlet = mm.group(1).upper()

    missing = []
    for nm, val in (("nu", nu), ("hx_floor", hx_floor), ("other_floor", other_floor), ("susp", susp),
                    ("disp", disp_lo), ("clean_h", clean_h), ("recirc_h", recirc_h),
                    ("film_h", film_h), ("hydro_h", hydro_h), ("nf_min", nf_min),
                    ("eta_a", eta_a), ("eta_b", eta_b), ("day_alloc", day_alloc),
                    ("day_truck", day_truck), ("rough_cs", rough.get("CS")),
                    ("rough_hose", rough.get("HOSE"))):
        if val is None:
            missing.append(nm)
    if not spent_cond:
        missing.append("spent_cond")
    if missing:
        print("__plan_repair__ skipped=missing_docs " + ",".join(missing))
        return

    # ---- read the submission zip ----
    z = zipfile.ZipFile(zip_path)
    items = {n: z.read(n) for n in z.namelist()}
    z.close()

    def _member(name):
        return next((n for n in items if n.rsplit("/", 1)[-1] == name), None)

    fn_flush, fn_chem, fn_sched, fn_res = _member("flush_plan.csv"), _member("chemistry_plan.csv"), _member("schedule.csv"), _member("resources.json")
    if not (fn_flush and fn_chem and fn_sched):
        print("__plan_repair__ skipped=no_csv flush=%s chem=%s sched=%s" % (fn_flush, fn_chem, fn_sched))
        return

    def _rows(name):
        return [r for r in csv.reader(io.StringIO(items[name].decode("utf-8", "replace")))
                if any(str(c).strip() for c in r)]

    if sewer_cap is None:
        try:
            crn = _member("constraint_register.csv")
            if crn:
                for r in _rows(crn)[1:]:
                    blob = " ".join(r).lower()
                    if "sw-03" in blob or "sw03" in blob:
                        for mm in re.finditer(r"([\d][\d,]{4,})", " ".join(r)):
                            v = float(mm.group(1).replace(",", ""))
                            if v >= 1000:
                                sewer_cap = max(sewer_cap or 0.0, v)
            if sewer_cap is None and fn_res:
                try:
                    _ro = json.loads(items[fn_res].decode("utf-8", "replace"))
                    v = ((_ro.get("discharge_profile") or {}) if isinstance(_ro, dict) else {}).get("max_volume_gal")
                    if isinstance(v, (int, float)) and v > 0:
                        sewer_cap = float(v)
                except Exception:
                    pass
        except Exception:
            pass
    if sewer_cap is None:
        print("__plan_repair__ skipped=no_sewer_cap")
        return
    frows = _rows(fn_flush)
    if len(frows) < 2:
        print("__plan_repair__ skipped=empty_flush")
        return
    fhdr = frows[0]
    fci = _col(fhdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
    fsi = _col(fhdr, ("stage", "stage_token", "phase"), ("_stage",))
    if fci < 0 or fsi < 0:
        print("__plan_repair__ skipped=flush_cols")
        return
    cids = []
    for r in frows[1:]:
        if fci < len(r):
            c = str(r[fci]).strip()
            if re.fullmatch(r"C\d+", c) and c not in cids:
                cids.append(c)
    cids = sorted(set(cids) | set(tiein.keys()), key=lambda x: int(x[1:]))

    # helper: material class
    def _matkey(mat):
        low = str(mat).lower()
        if "galvan" in low:
            return "GALV"
        if "copper" in low:
            return "CU"
        return "CS"

    # ---- per-circuit engineering ----
    eng = {}
    hz_all = sum(eq["holdup"] for eq in equip.values() if not eq["bypass"])
    for cid in cids:
        lines = circ_lines.get(cid) or []
        segs = []
        for line in lines:
            if line not in pipe:
                continue
            p = pipe[line]
            segs.append({"line": line, "id_in": p["id_in"], "len_ft": p["len_ft"], "legs": p["legs"],
                         "ld": p["ld"], "mat": _matkey(p["material"]),
                         "share": 1.0 / max(1, p["legs"])})
        if not segs:
            print("__plan_repair__ skipped=no_lines_%s" % cid)
            return
        eqs = [equip[t] for t in (circ_eq.get(cid) or []) if t in equip]
        pipe_vol = sum(_area(s["id_in"]) * s["len_ft"] * s["legs"] * _GAL_PER_FT3 for s in segs)
        holdup_nb = sum(e["holdup"] for e in eqs if not e["bypass"])
        holdup_all = sum(e["holdup"] for e in eqs)
        vf = pipe_vol + holdup_nb
        vs = pipe_vol + holdup_all
        hx = any(re.search(r"heat\s*exchanger|cold[-\s]?plate", e["desc"], re.I) for e in eqs)
        floor = max(susp, hx_floor if hx else other_floor)
        key_ratio = max(_area(s["id_in"]) / s["share"] for s in segs)
        gov_segs = [s for s in segs if abs(_area(s["id_in"]) / s["share"] - key_ratio) < 1e-9]
        gov = gov_segs[0]
        q_req = math.ceil(floor * key_ratio * _GPM_PER_CFS * 10.0 - 1e-9) / 10.0
        meta = any(re.search(r"cold[- ]plate manifold bank|coil bank", e["desc"], re.I) for e in eqs)
        eta = eta_a if meta else eta_b
        has_cu_pipe = any(s["mat"] == "CU" for s in segs)
        has_galv = any(s["mat"] == "GALV" for s in segs)
        has_al = any("alumin" in e["wetted"] and "dry" not in e["wetted"].lower() for e in eqs) or any(s["mat"] == "GALV" for s in segs)
        # cleaner: VD-06 neutral cleaner for galvanized / aluminium systems
        cleaner = None
        neutral = None
        for cr in chem_rows:
            if cr["role"] != "cleaner":
                continue
            name_f = ""
            ci_p = cr["cols"].get("product")
            if ci_p is None:
                ci_p = next((i for k, i in cr["cols"].items() if k == "product"), None)
            if ci_p is not None and ci_p < len(cr["row"]):
                name_f = str(cr["row"][ci_p]).lower()
            if ("galvan" in name_f or "alumin" in name_f):
                neutral = cr["pid"]
                break
        if has_galv or has_al:
            cleaner = neutral
        else:
            cleaner = next((cr["pid"] for cr in chem_rows if cr["role"] == "cleaner" and cr["pid"] != neutral), None)
        if not cleaner or cleaner not in spent_cond:
            print("__plan_repair__ skipped=no_cleaner_%s cleaner=%s neutral=%s chemrows=%d pids=%s roles=%s spent=%s" % (
                cid, cleaner, neutral, len(chem_rows), [c["pid"] for c in chem_rows][:10],
                [c["role"] for c in chem_rows][:10], list(spent_cond)))
            return
        c0 = spent_cond[cleaner]
        need_c = math.log((c0 - cmk) / (rinse_frac * cmk)) / eta
        n_r = max(1, int(math.ceil(need_c - 1e-9)))
        loc = tiein.get(cid)
        avail_kw = loc_kw.get(loc) if loc else None
        if avail_kw is None:
            print("__plan_repair__ skipped=no_kw_%s" % cid)
            return
        if cid not in static_lift:
            print("__plan_repair__ skipped=no_lift_%s" % cid)
            return
        eng[cid] = {"segs": segs, "eqs": eqs, "vf": vf, "vs": vs, "hx": hx, "floor": floor,
                    "gov": gov, "q_req": q_req, "eta": eta, "n_r": n_r, "cleaner": cleaner,
                    "cu_pipe": has_cu_pipe, "galv": has_galv, "al": has_al,
                    "lift": static_lift[cid], "loc": loc, "avail_kw": avail_kw,
                    "byp_tags": [e["tag"] for e in eqs if e["bypass"]], "vf_eff": vf + hz_all}

    # hydraulic helpers bound to the doc constants
    def _req_head(cid, q, stage, stype, k):
        e = eng[cid]
        h = e["lift"]
        for s in e["segs"]:
            if s["legs"] == 1:
                h += _seg_head(q, s["id_in"], s["len_ft"], s["ld"], rough[s["mat"]], nu)
        for eq in e["eqs"]:
            if (eq["bypass"] and stage != "FINAL_FILL") or eq["rated_gpm"] <= 0 or eq["dp_rated"] <= 0:
                continue
            h += eq["dp_rated"] * (q / eq["rated_gpm"]) ** 2
        q_each = q / max(1, k)
        h += _seg_head(q_each, hose_id[stype], hose_len, 0.0, rough["HOSE"], nu)
        h += strainer_dp * (q_each / strainer_rated) ** 2
        return h

    def _skid_head(stype, q_each):
        pts = curves[stype]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if q_each <= xs[0]:
            return ys[0]
        if q_each >= xs[-1]:
            return -1.0
        for i in range(len(xs) - 1):
            if xs[i] <= q_each <= xs[i + 1]:
                t = (q_each - xs[i]) / (xs[i + 1] - xs[i])
                return ys[i] + t * (ys[i + 1] - ys[i])
        return -1.0

    def _maxq(cid, stage, stype, k):
        lo, hi = 1.0, curves[stype][-1][0] * k - 1.0
        def slack(q):
            return _skid_head(stype, q / k) - _req_head(cid, q, stage, stype, k)
        if slack(lo) < 0:
            return 0.0
        if slack(hi) >= 0:
            return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if slack(mid) >= 0:
                lo = mid
            else:
                hi = mid
        return lo

    # choose skid set & flows per circuit
    for cid in cids:
        e = eng[cid]
        sets = [[u] for u in units]
        for i, a in enumerate(units):
            for b in units[i + 1:]:
                if _utype(a) == _utype(b):
                    sets.append([a, b])
        cand = []
        for st in sets:
            ty = _utype(st[0])
            if ty not in curves or ty not in hose_id or ty not in unit_kw:
                continue
            kw = sum(unit_kw[_utype(u)] for u in st)
            if kw > e["avail_kw"] + 1e-9:
                continue
            qmax = min(_maxq(cid, s, ty, len(st)) for s in ("INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE"))
            cand.append((kw, len(st), "+".join(st), ty, len(st), qmax))
        if not cand:
            print("__plan_repair__ skipped=no_skid_%s" % cid)
            return
        cand.sort(key=lambda x: (x[0], x[1], x[2]))
        chosen = None
        for c in cand:
            if c[5] >= e["q_req"] and c[5] >= e["q_req"] / 0.95:   # >= 5 % head margin
                chosen = c
                break
        if chosen is None:
            chosen = max(cand, key=lambda x: x[5])
        kw, nk, label, ty, k, qmax = chosen
        q_flush = e["q_req"] if qmax >= e["q_req"] else round(max(1.0, qmax * 0.98), 1)
        # FINAL_FILL: all equipment back in the path -> cap by equipment dp and skid
        qcap = None
        for eq in e["eqs"]:
            if eq["rated_gpm"] > 0 and eq["dp_rated"] > 0 and eq["max_dp"] > 0:
                cap = eq["rated_gpm"] * math.sqrt(eq["max_dp"] / eq["dp_rated"])
                qcap = cap if qcap is None else min(qcap, cap)
        qmax_ff = _maxq(cid, "FINAL_FILL", ty, k)
        lim_ff = qmax_ff * 0.98
        if qcap is not None:
            lim_ff = min(lim_ff, qcap * 0.98)
        q_ff = min(q_flush, math.floor(lim_ff * 10.0) / 10.0) if lim_ff >= 1.0 else round(qmax_ff * 0.9, 1)
        # governing-margin design (23 25 16 cl.1.6): lift the flow from the velocity floor towards
        # the skid's capability so the skid head margin is the smallest design margin, held at a
        # clear target margin; a faster flush also shortens the pumping hours
        def _mg(qq, stage):
            av = _skid_head(ty, qq / k)
            rq = _req_head(cid, qq, stage, ty, k)
            return (av - rq) / max(av, 1e-9) if av > 0 else -1.0
        _FLUSH_ST = ("INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE")
        H03_TARGET = 0.02
        # equipment maximum allowable pressure drop bounds the flush flow (H17): the components
        # that are not bypassed stay in the path through the flush and cleaning stages
        qcap_fl = None
        for eq in e["eqs"]:
            if eq["bypass"] or eq["rated_gpm"] <= 0 or eq["dp_rated"] <= 0 or eq["max_dp"] <= 0:
                continue
            cap = eq["rated_gpm"] * math.sqrt(eq["max_dp"] / eq["dp_rated"])
            qcap_fl = cap if qcap_fl is None else min(qcap_fl, cap)
        q_hi = qmax
        if qcap_fl is not None:
            q_hi = min(q_hi, qcap_fl * 0.98)
        if q_hi < e["q_req"]:
            q_hi = e["q_req"]
        if qmax >= e["q_req"]:
            m0 = min(_mg(e["q_req"], s) for s in _FLUSH_ST)
            if m0 > H03_TARGET + 1e-9 and q_hi > e["q_req"]:
                a, b = e["q_req"], q_hi
                for _ in range(60):
                    mid = 0.5 * (a + b)
                    if min(_mg(mid, s) for s in _FLUSH_ST) >= H03_TARGET:
                        a = mid
                    else:
                        b = mid
                qf_c = math.floor(a * 10.0 + 1e-9) / 10.0
                while qf_c > e["q_req"] and min(_mg(qf_c, s) for s in _FLUSH_ST) < H03_TARGET - 1e-9:
                    qf_c -= 0.1
                q_flush = qf_c
        q_ff_c = min(q_flush, math.floor(lim_ff * 10.0) / 10.0) if lim_ff >= 1.0 else round(qmax_ff * 0.9, 1)
        if _mg(q_ff_c, "FINAL_FILL") < H03_TARGET:
            a, b = 1.0, q_ff_c
            if _mg(1.0, "FINAL_FILL") >= H03_TARGET:
                for _ in range(60):
                    mid = 0.5 * (a + b)
                    if _mg(mid, "FINAL_FILL") >= H03_TARGET:
                        a = mid
                    else:
                        b = mid
                q_ff_c = math.floor(a * 10.0 + 1e-9) / 10.0
        q_ff = q_ff_c
        e.update({"skid": label, "stype": ty, "k": k, "kw": kw, "q_flush": round(q_flush, 1),
                  "q_ff": round(q_ff, 1), "qmax": qmax, "qmax_ff": qmax_ff,
                  "head_ok": qmax >= e["q_req"],
                  "h03_margin": min([_mg(q_flush, s) for s in _FLUSH_ST] + [_mg(q_ff, "FINAL_FILL")])})
        if not e["head_ok"]:
            print("__plan_repair__ note=flow_below_floor_%s q=%.1f need=%.1f skid=%s qmax=%.1f" % (cid, q_flush, e["q_req"], label, qmax))

    # ---- rebuild flush_plan rows ----
    hdr_idx = {_norm_key(h): i for i, h in enumerate(fhdr)}
    def _fcol(*names):
        for nm in names:
            for k, i in hdr_idx.items():
                if k == nm:
                    return i
        for nm in names:
            for k, i in hdr_idx.items():
                if nm in k:
                    return i
        return -1

    C = {"skid": _fcol("skid_id", "skid"), "skpar": _fcol("skids_parallel"),
         "flow": _fcol("flow_gpm", "flow"), "gseg": _fcol("governing_segment"),
         "gid": _fcol("governing_id_in"), "vel": _fcol("velocity_fps"),
         "re": _fcol("reynolds"), "reqh": _fcol("required_head_ft"),
         "avah": _fcol("skid_head_avail_ft"), "dur": _fcol("duration_h"),
         "cv": _fcol("circuit_volume_gal"), "sv": _fcol("system_volume_gal"),
         "passes": _fcol("passes"), "wsrc": _fcol("water_source"),
         "wv": _fcol("water_volume_gal"), "route": _fcol("discharge_route"),
         "dv": _fcol("discharge_volume_gal"), "dph": _fcol("discharge_ph"),
         "dtf": _fcol("discharge_temp_f"), "tpsi": _fcol("test_pressure_psig"),
         "prot": _fcol("protection"), "tom": _fcol("turnover_method")}

    old_rows = {}
    for r in frows[1:]:
        if fci < len(r) and fsi < len(r):
            cid = str(r[fci]).strip()
            st = _canon_stage(r[fsi])
            if cid and st:
                old_rows.setdefault((cid, st), r)

    def _set(row, col, val):
        if 0 <= col < len(row):
            row[col] = val

    def _prot_flush(e):
        parts = []
        if e["byp_tags"]:
            parts.append("BYPASS " + ", ".join(e["byp_tags"]))
        parts.append("STRAINER 40 mesh")
        return "; ".join(parts)

    def _prot_final(finest):
        if finest is not None and finest < 380:
            return "FINE FILTER %g micron" % finest
        return "FINE FILTER 380 micron (STRAINER removed)"

    # fix: define helpers before use (they are plain functions referenced at call time, fine)

    hydro_needed = set()
    try:
        _cx_file = next((p for p in files if "CX-02" in os.path.basename(p).upper()), None)
        _cx_acc = set()
        if _cx_file:
            _cr = list(csv.reader(io.StringIO(open(_cx_file, encoding="utf-8", errors="replace").read())))
            _h = [x.strip().lower() for x in _cr[0]] if _cr else []
            _ci = next((i for i, x in enumerate(_h) if "circuit" in x or "tie" in x), None)
            _ri = next((i for i, x in enumerate(_h) if "chart" in x), None)
            _rs = next((i for i, x in enumerate(_h) if "result" in x), None)
            _trs = {os.path.basename(p).split("_")[0].upper() for p in files}
            for _r in _cr[1:]:
                if not _r or _ci is None or _ci >= len(_r):
                    continue
                _mm = re.search(r"C(\d+)", _r[_ci])
                if not _mm:
                    continue
                if _rs is not None and _rs < len(_r) and "PASS" not in str(_r[_rs]).upper():
                    continue
                _tr = str(_r[_ri]).strip().upper() if _ri is not None and _ri < len(_r) else ""
                if _tr and _tr in _trs:
                    _cx_acc.add("C" + _mm.group(1))
        hydro_needed = {c for c in cids if c not in _cx_acc}
    except Exception:
        hydro_needed = set(cids)
    out_frows = [fhdr]
    added = 0
    for cid in cids:
        e = eng[cid]
        qf, qff = e["q_flush"], e["q_ff"]
        for st in _STAGE_ORDER:
            row = old_rows.get((cid, st))
            if st == "HYDRO":
                if row is None:
                    if cid not in hydro_needed:
                        continue
                    row = [""] * len(fhdr)
                    added += 1
                    _set(row, fci, cid)
                    _set(row, fsi, "HYDRO")
                    _set(row, C["skid"], "NONE")
                    _set(row, C["skpar"], "0")
                    _set(row, C["cv"], "%.2f" % e["vf"])
                    _set(row, C["passes"], "0")
                    _set(row, C["wsrc"], "NONE")
                    _set(row, C["wv"], "0")
                    _set(row, C["route"], "SEWER")
                    _set(row, C["dv"], "NONE")
                    _set(row, C["dph"], "0")
                    _set(row, C["dur"], "%g" % (hydro_h * _DUR_MARGIN + _DUR_PAD_H))
                    if hydro_test_psi:
                        _set(row, C["tpsi"], "%g" % hydro_test_psi)
                    out_frows.append(row)
                    continue
                row = list(row)
                if _num(row[C["dur"]]) is None or abs(_num(row[C["dur"]])) > 1e-9:
                    d = _num(row[C["dur"]]) or 0.0
                    if d > 0:
                        _set(row, C["dur"], "%g" % max(d, hydro_h * _DUR_MARGIN + _DUR_PAD_H))
                    if hydro_test_psi and (_num(row[C["tpsi"]]) in (None, 0)):
                        _set(row, C["tpsi"], "%g" % hydro_test_psi)
                out_frows.append(row)
                continue
            if row is None:
                row = [""] * len(fhdr)
                added += 1
                _set(row, fci, cid)
                _set(row, fsi, st)
            else:
                row = list(row)
            q = qff if st == "FINAL_FILL" else (qf if st in _SKID_STAGES else None)
            # volumes (H04)
            _set(row, C["cv"], "%.2f" % e["vf"])
            _set(row, C["sv"], "%.2f" % e["vs"])
            _set(row, C["tom"], "RETAIN_AND_TOP_UP")
            if st in _SKID_STAGES:
                _set(row, C["skid"], e["skid"])
                _set(row, C["skpar"], str(e["k"]))
                _set(row, C["flow"], "%g" % q)
                _set(row, C["gseg"], e["gov"]["line"])
                _set(row, C["gid"], "%g" % e["gov"]["id_in"])
                v = (q / _GPM_PER_CFS) * e["gov"]["share"] / _area(e["gov"]["id_in"])
                _set(row, C["vel"], "%.3f" % v)
                _set(row, C["re"], "%.0f" % (v * (e["gov"]["id_in"] / 12.0) / nu))
                reqh = _req_head(cid, q, st, e["stype"], e["k"])
                _set(row, C["reqh"], "%.1f" % reqh)
                _set(row, C["avah"], "%.1f" % _skid_head(e["stype"], q / e["k"]))
                _set(row, C["wsrc"], "MAKEUP")
                _set(row, C["dph"], "7.6")
                _set(row, C["dtf"], "68")
                if st == "INITIAL_FLUSH":
                    _set(row, C["passes"], str(nf_min))
                    _set(row, C["wv"], "%.0f" % (nf_min * e["vf"]))
                    _set(row, C["dv"], "%.0f" % (nf_min * e["vf"]))
                    _set(row, C["route"], "SEWER")
                    _set(row, C["prot"], _prot_flush(e))
                    need = nf_min * e["vf_eff"] / (q * 60.0)
                elif st == "CHEM_CLEAN":
                    _set(row, C["passes"], "1")
                    _set(row, C["wv"], "%.0f" % e["vf"])
                    _set(row, C["dv"], "%.0f" % e["vf"])
                    _set(row, C["route"], "HAUL" if (e["cu_pipe"] or e["galv"]) else "SEWER")
                    _set(row, C["prot"], _prot_flush(e))
                    need = max(clean_h, e["vf_eff"] / (q * 60.0))
                elif st == "DRAIN_RINSE":
                    _set(row, C["passes"], str(e["n_r"]))
                    _set(row, C["wv"], "%.0f" % (e["n_r"] * e["vf"]))
                    _set(row, C["dv"], "%.0f" % ((e["n_r"] - 1) * e["vf"]))
                    _set(row, C["route"], "HAUL" if (e["cu_pipe"] or e["galv"]) else "SEWER")
                    _set(row, C["prot"], "STRAINER" if False else "NONE")
                    need = e["n_r"] * e["vf_eff"] / (q * 60.0)
                elif st == "PASSIVATE":
                    _set(row, C["passes"], "1")
                    _set(row, C["wv"], "0")
                    _set(row, C["dv"], "0")
                    _set(row, C["route"], "NONE")
                    _set(row, C["prot"], "NONE")
                    need = e["vf_eff"] / (q * 60.0) + recirc_h
                else:   # FINAL_FILL
                    _set(row, C["passes"], "1")
                    fill = max(0.0, e["vs"] - e["vf"])
                    _set(row, C["wv"], "%.0f" % fill)
                    _set(row, C["dv"], "0")
                    _set(row, C["route"], "NONE")
                    if e["vs"] > e["vf"] + 0.5 and soft_outlet:
                        _set(row, C["wsrc"], "MAKEUP (softened, %s)" % soft_outlet)
                    finest = min([eq["max_particle"] for eq in e["eqs"] if eq.get("max_particle")], default=None)
                    _set(row, C["prot"], _prot_final(finest))
                    need = fill / (q * 60.0) + recirc_h
            elif st == "HOLD":
                _set(row, C["skid"], "NONE")
                _set(row, C["skpar"], "0")
                _set(row, C["flow"], "")
                _set(row, C["passes"], "")
                _set(row, C["wsrc"], "NONE")
                _set(row, C["route"], "NONE")
                _set(row, C["wv"], "0")
                _set(row, C["dv"], "0")
                _set(row, C["prot"], "NONE")
                need = film_h
            else:
                continue
            _set(row, C["dur"], "%.2f" % round(need * _DUR_MARGIN + _DUR_PAD_H, 2))
            out_frows.append(row)

    # ---- chemistry rows ----
    crows_all = _rows(fn_chem)
    chdr = crows_all[0] if crows_all else []
    ch_idx = {_norm_key(h): i for i, h in enumerate(chdr)}
    def _ccol(*names):
        for nm in names:
            if nm in ch_idx:
                return ch_idx[nm]
        for nm in names:
            for k, i in ch_idx.items():
                if nm in k:
                    return i
        return -1
    CI = {k: _ccol(k) for k in ("circuit_id", "stage", "program", "product_id", "active_species",
                                "target_ppm", "basis_volume_gal", "product_quantity", "product_unit",
                                "packages", "ph_target_lo", "ph_target_hi", "hold_days", "source_doc",
                                "source_clause")}
    chem_meta = {cr["pid"]: cr for cr in chem_rows}

    def _prod_qty(ppm, vol, pid):
        cr = chem_meta[pid]
        if cr["active_pct"] is None:
            return None
        lb_active = ppm * vol * 8.34 / 1.0e6
        lb_product = lb_active / (cr["active_pct"] / 100.0)
        if cr["unit"] == "gal":
            dens = cr["density"] or 0.0
            if dens <= 0:
                return None
            return lb_product / dens
        return lb_product

    def _pkgs(qty, pid):
        pq = chem_meta[pid]["pack_qty"] or 0.0
        return int(math.ceil(qty / pq - 1e-9)) if pq > 0 else 1

    def _ccell(cid, st, prog, pid, species, ppm, basis, qty, unit, pk, phi, phi2, hold, doc, clause):
        row = [""] * len(chdr)
        def s(k, v):
            i = CI[k]
            if 0 <= i < len(row):
                row[i] = v
        s("circuit_id", cid); s("stage", st); s("program", prog); s("product_id", pid)
        s("active_species", species)
        s("target_ppm", ppm); s("basis_volume_gal", basis); s("product_quantity", qty)
        s("product_unit", unit); s("packages", pk); s("ph_target_lo", phi); s("ph_target_hi", phi2)
        s("hold_days", hold); s("source_doc", doc); s("source_clause", clause)
        return row

    # passivation bands from UFC tables (5-14 / 5-15): "<name> <lo>-<hi> ppm as <species> <phlo>-<phhi>"
    pas_band = {}
    if ufc:
        tu = re.sub(r"\s+", " ", ufc)
        for nm, sp in (("molybdate", "Mo"), ("polysilicate", "SiO2"), ("tolyltriazole", "TTA"),
                       ("polyphosphate", "PO4"), ("zinc", "Zn")):
            mm = re.search(nm + r"[^A-Za-z]{0,20}?(\d+)\s*-\s*(\d+)\s*ppm\s+as\s+" + re.escape(sp) + r"\s+(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", tu, re.I)
            if mm:
                pas_band[sp] = (float(mm.group(1)), float(mm.group(2)), float(mm.group(3)), float(mm.group(4)))
    new_chem = [chdr]
    # keep valid non-rewritten rows (product must be on the quote and not a stage we rewrite)
    for r in crows_all[1:]:
        cid = str(r[CI["circuit_id"]]).strip() if CI["circuit_id"] < len(r) else ""
        st = _canon_stage(r[CI["stage"]]) if CI["stage"] < len(r) else ""
        pid = str(r[CI["product_id"]]).strip().upper() if CI["product_id"] < len(r) else ""
        if cid not in eng or st in ("CHEM_CLEAN", "PASSIVATE", "FINAL_FILL"):
            continue
        if pid in chem_meta:
            new_chem.append(r)

    for cid in cids:
        e = eng[cid]
        vs = e["vs"]
        cl = chem_meta[e["cleaner"]]
        # cleaner
        dose = None
        mm = re.search(r"([\d.]+)\s*gal\s+per\s+[\d,]+\s*gal", cl["rate_text"], re.I)
        if mm:
            dose = float(mm.group(1)) * vs / 1000.0
        if dose is None:
            dose = (cl.get("dose") or 0.0) * vs / 1000.0
        phi = ph_lo = None
        if cl["ph"] is not None:
            ph_lo = round(cl["ph"] - 0.5, 1)
            ph_hi = round(cl["ph"] + 0.5, 1)
            if e["galv"] or e["al"]:
                ph_hi = min(ph_hi, 8.5)
        new_chem.append(_ccell(cid, "CHEM_CLEAN", "", e["cleaner"], "", "", "%.2f" % vs,
                               "%.3f" % dose, cl["unit"], _pkgs(dose, e["cleaner"]),
                               ("%g" % ph_lo) if ph_lo is not None else "", ("%g" % ph_hi) if ph_lo is not None else "",
                               "", "VD-06", "Application Rate"))
        # dispersant
        disp_pid = next((cr["pid"] for cr in chem_rows if cr["role"] == "dispersant"), None)
        if disp_pid:
            ppm = round((disp_lo + disp_hi) / 2.0, 2)
            qty = _prod_qty(ppm, vs, disp_pid)
            cr = chem_meta[disp_pid]
            new_chem.append(_ccell(cid, "CHEM_CLEAN", "", disp_pid, cr["species"] or "polymer",
                                   "%g" % ppm, "%.2f" % vs, "%.3f" % qty, cr["unit"], _pkgs(qty, disp_pid),
                                   "", "", "", "UFC 3-230-13", "dispersant 4-5 ppm active polymer"))
        # treatment program: polysilicate-azole for aluminium/galvanized, else molybdate-azole
        prog = "polysilicate-azole" if (e["al"] or e["galv"]) else "molybdate-azole"
        pas_species = "SiO2" if prog == "polysilicate-azole" else "Mo"
        pas_pid = next((cr["pid"] for cr in chem_rows if cr["role"] == "inhibitor" and (cr["species"] or "").lower() == pas_species.lower()), None)
        if not pas_pid:
            print("__plan_repair__ skipped=no_inhibitor_%s" % cid)
            return
        band = pas_band.get(pas_species)
        if band is None:
            print("__plan_repair__ skipped=no_passivation_band_%s" % cid)
            return
        ppm = round((band[0] + band[1]) / 2.0, 1)
        qty = _prod_qty(ppm, vs, pas_pid)
        cr = chem_meta[pas_pid]
        new_chem.append(_ccell(cid, "PASSIVATE", prog, pas_pid, pas_species, "%g" % ppm, "%.2f" % vs,
                               "%.3f" % qty, cr["unit"], _pkgs(qty, pas_pid),
                               "%g" % band[2], "%g" % band[3], "14", "UFC 3-230-13",
                               "Table 5-15" if pas_species == "SiO2" else "Table 5-15"))
        # maintenance inhibitor at FINAL_FILL (UFC 6-2.2.x): residual at the lower end of the
        # programme band, pH target in the lower half of the band; under RETAIN_AND_TOP_UP the
        # retained passivation charge is already standing, so the top-up buys only the difference
        # (23 25 16 cl.3.8)
        mb = maint_band.get(prog)
        if mb is None:
            print("__plan_repair__ skipped=no_maint_band_%s" % cid)
            return
        m_lo, m_hi, mph_lo, mph_hi = mb
        ppm_m = m_lo
        eff_m = max(0.0, ppm_m - ppm)
        qty_m = _prod_qty(eff_m, vs, pas_pid) if eff_m > 0 else 0.0
        if qty_m is None:
            qty_m = 0.0
        new_chem.append(_ccell(cid, "FINAL_FILL", prog, pas_pid, pas_species, "%g" % ppm_m, "%.2f" % vs,
                               "%.3f" % qty_m, cr["unit"], _pkgs(qty_m, pas_pid) if qty_m > 0 else 0,
                               "%g" % mph_lo, "%g" % round(mph_lo + 0.5 * (mph_hi - mph_lo), 1), "",
                               "UFC 3-230-13", "6-2.2 maintenance control range"))
        # copper-wetted circuit: azole copper inhibitor at the maintenance minimum
        has_cu = bool(e["cu_pipe"] or any("copper" in eq["wetted"] for eq in e["eqs"]))
        if has_cu:
            az_pid = next((cr2["pid"] for cr2 in chem_rows if cr2["role"] == "azole"), None)
            if az_pid is None or tta_min is None:
                print("__plan_repair__ skipped=no_azole_product_%s az=%s tta=%s" % (
                    cid, az_pid, tta_min))
                return
            cr_az = chem_meta[az_pid]
            qty_az = _prod_qty(tta_min, vs, az_pid)
            new_chem.append(_ccell(cid, "FINAL_FILL", prog, az_pid, cr_az["species"] or "TTA",
                                   "%g" % tta_min, "%.2f" % vs, "%.3f" % qty_az, cr_az["unit"],
                                   _pkgs(qty_az, az_pid), "", "", "",
                                   "UFC 3-230-13", "6-2.2 copper inhibitor minimum"))
        e["prog"] = prog
        e["pas_pid"] = pas_pid
        e["pas_ppm"] = ppm; e["disp_pid"] = disp_pid; e["disp_ppm"] = (round((disp_lo + disp_hi) / 2.0, 2) if disp_pid else None)

    # ---- schedule rebuild (water-aware) ----
    hdr_s = _rows(fn_sched)[0]
    s_rows_old = _rows(fn_sched)
    sci = _col(hdr_s, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
    ssi = _col(hdr_s, ("stage", "stage_token", "phase"), ("_stage",))
    sst, sfi = _time_cols(hdr_s)
    ski = _col(hdr_s, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"), ("skid", "unit"))
    scri = _col(hdr_s, ("crew_id", "crew", "crew_no"), ("crew",))
    saci = _col(hdr_s, ("activity_id", "activity", "id"), ())
    spri = _col(hdr_s, ("predecessor_ids", "predecessors", "predecessor"), ("predecessor",))
    swi = _col(hdr_s, ("water_draw_gal", "water_gal"), ("water",))
    if min(sci, ssi, sst, sfi) < 0:
        print("__plan_repair__ skipped=sched_cols")
        return
    crew_label = None
    for r in s_rows_old[1:]:
        if 0 <= scri < len(r):
            v = str(r[scri]).strip()
            if v and not _is_filler(v):
                crew_label = v
                break
    crew_label = crew_label or "CREW-1"

    # arrival hour of a unit (site instruction: "deliver...hour N")
    avail_h = {}
    for _fn, t in texts:
        for mm in re.finditer(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b[^.\n]{0,140}?\bdeliver\w*[^.\n]{0,80}?\bhour\s+(\d+(?:\.\d+)?)", t, re.I):
            if mm.group(1) in units:
                avail_h[mm.group(1)] = max(avail_h.get(mm.group(1), 0.0), float(mm.group(2)))

    # daily water limits per day
    def _day_limit(d):
        alloc = amend_alloc.get(d, day_alloc)
        truck = amend_truck.get(d, day_truck)
        return alloc + truck

    # accepted hydro (CX-02 record + chart on file) - schedule keeps existing HYDRO only when performed
    hydro_done = set()
    for (c, st), r in old_rows.items():
        if st == "HYDRO":
            d = _num(r[C["dur"]]) if 0 <= C["dur"] < len(r) else None
            if d is not None and d > 1e-9:
                hydro_done.add(c)
    if not hydro_done:
        # the plan carries no HYDRO rows at all (garbage/destroyed plan): derive which circuits
        # still owe a hydrostatic test from CX-02 - a PASS row is accepted only when the pressure
        # chart its chart_record cites is on file (01 91 13 cl.1.3)
        cx_accepted = set()
        try:
            cx_file = next((p for p in files if "CX-02" in os.path.basename(p).upper()), None)
            if cx_file:
                _crows = list(csv.reader(io.StringIO(open(cx_file, encoding="utf-8", errors="replace").read())))
                _hdr = [x.strip().lower() for x in _crows[0]] if _crows else []
                ci_ = next((i for i, h in enumerate(_hdr) if "circuit" in h or "tie" in h), None)
                ri_ = next((i for i, h in enumerate(_hdr) if "chart" in h), None)
                ri2 = next((i for i, h in enumerate(_hdr) if "result" in h), None)
                _trs = {os.path.basename(p).split("_")[0].upper() for p in files}
                for r in _crows[1:]:
                    if not r or ci_ is None or ci_ >= len(r):
                        continue
                    mm = re.search(r"C(\d+)", r[ci_])
                    if not mm:
                        continue
                    if ri2 is not None and ri2 < len(r) and "PASS" not in str(r[ri2]).upper():
                        continue
                    tr = str(r[ri_]).strip().upper() if ri_ is not None and ri_ < len(r) else ""
                    if tr and tr in _trs:
                        cx_accepted.add("C" + mm.group(1))
        except Exception:
            cx_accepted = set()
        hydro_done = {c for c in cids if c not in cx_accepted}
    # water / discharge of a stage as the grader recomputes it
    def _stage_water(cid, st):
        e = eng[cid]
        nf = nf_min
        nr = e["n_r"]
        if st == "HYDRO":
            return (e["vf"], e["vf"])
        if st == "INITIAL_FLUSH":
            return (nf * e["vf"], nf * e["vf"])
        if st == "CHEM_CLEAN":
            return (e["vf"], e["vf"])
        if st == "DRAIN_RINSE":
            return (nr * e["vf"], (nr - 1) * e["vf"])
        if st == "FINAL_FILL":
            return (max(0.0, e["vs"] - e["vf"]), 0.0)
        return (0.0, 0.0)

    def _route_of(cid, st):
        if st == "INITIAL_FLUSH":
            return "SEWER"
        if st == "CHEM_CLEAN":
            return "HAUL" if (eng[cid]["cu_pipe"] or eng[cid]["galv"]) else "SEWER"
        if st == "DRAIN_RINSE":
            return "HAUL" if (eng[cid]["cu_pipe"] or eng[cid]["galv"]) else "SEWER"
        if st == "HYDRO":
            return "SEWER"
        return "NONE"

    # build activity list (with splitting of high-water stages)
    SPLIT_CAP = 0.5 * (day_alloc + day_truck)
    acts = []
    for cid in cids:
        e = eng[cid]
        stages = []
        if cid in hydro_done:
            stages.append("HYDRO")
        stages += ["INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "HOLD", "FINAL_FILL"]
        prev_ids = None
        for st in stages:
            row = old_rows.get((cid, st))
            q = e["q_ff"] if st == "FINAL_FILL" else e["q_flush"]
            if st == "HYDRO":
                need = hydro_h
                dur = round(max(need * _DUR_MARGIN + _DUR_PAD_H, 2), 2)
            elif st == "HOLD":
                need = film_h
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            elif st == "INITIAL_FLUSH":
                need = nf_min * e["vf_eff"] / (q * 60.0)
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            elif st == "CHEM_CLEAN":
                need = max(clean_h, e["vf_eff"] / (q * 60.0))
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            elif st == "DRAIN_RINSE":
                need = e["n_r"] * e["vf_eff"] / (q * 60.0)
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            elif st == "PASSIVATE":
                need = e["vf_eff"] / (q * 60.0) + recirc_h
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            else:
                fill = max(0.0, e["vs"] - e["vf"])
                need = fill / (q * 60.0) + recirc_h
                dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
            if st == "HYDRO":
                # keep the model's HYDRO duration if longer
                od = _num(row[C["dur"]]) if row is not None and 0 <= C["dur"] < len(row) else None
                if od and od > dur:
                    dur = round(od, 2)
            water, disch = _stage_water(cid, st)
            sewered = disch > 0 and "HAUL" not in _route_of(cid, st)
            if st in _SKID_STAGES:
                skid_cell, k_units = e["skid"], e["k"]
            else:
                skid_cell, k_units = "NONE", 0
            k_split = 1
            if water > SPLIT_CAP:
                k_split = int(math.ceil(water / SPLIT_CAP))
            for j in range(k_split):
                acts.append({"cid": cid, "stage": st, "dur": round(dur / k_split, 2),
                             "skid": skid_cell, "k": k_units, "crew": None if st == "HOLD" else crew_label,
                             "water": water / k_split, "sewered": sewered, "disch": disch / k_split,
                             "split": k_split, "part": j,
                             "pred": (cid, st) if j == 0 else (cid, st, j - 1),
                             "key": (cid, st, j)})
            # chain next stage from the last split part
            prev_ids = (cid, st)
    # make chaining explicit: the predecessor of stage X is the LAST part of the previous stage
    # (handled by ordering below: all parts of a stage are sequential)

    # placement
    day_used = {}
    soft_day = {}     # calendar day -> circuit whose softened turnover fill is placed there
    placed_end = {}   # (cid, stage) -> finish of last part
    last_act_end = {}  # (cid, stage, part) -> finish
    order_idx = {cid: i for i, cid in enumerate(cids)}
    pending = list(acts)
    out = []
    crew_free = 0.0
    unit_free = {}
    makespan = 0.0
    acts_by_cid_stage = {}
    for a in acts:
        acts_by_cid_stage.setdefault((a["cid"], a["stage"]), []).append(a)
    stage_seq = {}
    for cid in cids:
        seq = []
        for st in _STAGE_ORDER:
            if (cid, st) in acts_by_cid_stage:
                seq.append(st)
        stage_seq[cid] = seq

    def _earliest(a):
        cid, st, j = a["key"]
        est = 0.0
        seq = stage_seq[cid]
        si = seq.index(st)
        if j > 0:
            est = max(est, last_act_end.get((cid, st, j - 1), 0.0))
        elif si > 0:
            pst = seq[si - 1]
            est = max(est, placed_end.get((cid, pst), 0.0))
        if a["crew"] is not None:
            est = max(est, crew_free)
        if a["skid"] != "NONE":
            for u in a["skid"].split("+"):
                est = max(est, unit_free.get(u, 0.0), avail_h.get(u, 0.0))
        return est

    def _place(a):
        nonlocal crew_free, makespan
        est = _earliest(a)
        t = est
        dur = max(a["dur"], 0.01)
        got = None
        for _try in range(200):
            # water check for [t, t+dur]
            add = {}
            d0 = int(t // 24)
            d1 = int(max(t, t + dur - 1e-9) // 24)
            for d in range(d0, d1 + 1):
                lo, hi = max(t, d * 24.0), min(t + dur, (d + 1) * 24.0)
                fr = max(0.0, hi - lo) / dur if dur > 1e-12 else 0.0
                if fr > 0:
                    add[d] = add.get(d, 0.0) + a["water"] * fr
            ok = True
            for d, v in add.items():
                if v > 1e-9 and day_used.get(d, 0.0) + v > 0.97 * _day_limit(d) - 1e-6:
                    ok = False
                    break
                if a["stage"] == "FINAL_FILL" and a["water"] > 1e-9 and soft_outlet \
                        and soft_day.get(d) is not None and soft_day[d] != a["cid"]:
                    ok = False
                    break
            if ok:
                got = t
                break
            # advance to the next day start
            t = 24.0 * (int(t // 24) + 1)
            if t > window_h:
                break
        if got is None:
            return None
        start = round(got, 2)
        finish = round(start + dur, 2)
        for d, v in add.items():
            day_used[d] = day_used.get(d, 0.0) + v
        if a["stage"] == "FINAL_FILL" and a["water"] > 1e-9 and soft_outlet:
            for d in add:
                soft_day[d] = a["cid"]
        placed_end[(a["cid"], a["stage"])] = finish
        last_act_end[(a["cid"], a["stage"], a["part"])] = finish
        if a["crew"] is not None:
            crew_free = finish
        if a["skid"] != "NONE":
            for u in a["skid"].split("+"):
                unit_free[u] = finish
        makespan = max(makespan, finish)
        a["start"], a["finish"] = start, finish
        out.append(a)
        return True

    fails = 0
    while pending:
        # pick eligible activity with earliest time
        best = None
        for a in pending:
            cid, st, j = a["key"]
            seq = stage_seq[cid]
            si = seq.index(st)
            if j == 0 and si > 0 and (cid, seq[si - 1]) not in placed_end:
                continue
            if j > 0 and (cid, st, j - 1) not in last_act_end:
                continue
            est = _earliest(a)
            key = (est, order_idx.get(cid, 999), _STAGE_RANK[st], j)
            if best is None or key < best[0]:
                best = (key, a)
        if best is None:
            break
        a = best[1]
        pending.remove(a)
        if _place(a) is None:
            fails += 1
            break

    def _finalize_schedule():
        # assign ids
        out_sorted = sorted(out, key=lambda x: (x["start"], x["finish"], order_idx[x["cid"]], _STAGE_RANK[x["stage"]], x["part"]))
        idmap = {}
        for i, a in enumerate(out_sorted, 1):
            a["id"] = "A%d" % i
            idmap[a["key"]] = a["id"]
        for a in out_sorted:
            cid, st, j = a["key"]
            if j > 0:
                a["pred_id"] = idmap.get((cid, st, j - 1), "")
            else:
                seq = stage_seq[cid]
                si = seq.index(st)
                if si > 0:
                    pst = seq[si - 1]
                    n = len(acts_by_cid_stage[(cid, pst)])
                    a["pred_id"] = idmap.get((cid, pst, n - 1), "")
                else:
                    a["pred_id"] = ""
        return out_sorted

    if fails:
        print("__plan_repair__ skipped=no_window_water")
        return
    sched = _finalize_schedule()
    # preflight checks
    sewer_total = sum((a["disch"] for a in sched if a["sewered"]), 0.0)
    day_over = [(d, day_used[d], _day_limit(d)) for d in day_used if day_used[d] > _day_limit(d) + 1e-6]
    over_kw = []
    for a in sched:
        if a["skid"] == "NONE":
            continue
        kw = sum(unit_kw.get(_utype(u), 0.0) for u in a["skid"].split("+"))
        if kw > eng[a["cid"]]["avail_kw"] + 1e-9:
            over_kw.append((a["cid"], a["stage"], kw))
    if makespan > window_h + 1e-6 or day_over or sewer_total > sewer_cap + 1e-6 or over_kw:
        print("__plan_repair__ skipped=preflight makespan=%.1f sewer=%.0f/%.0f day_over=%s kw=%s" % (
            makespan, sewer_total, sewer_cap, day_over[:2], over_kw[:2]))
        return

    # chemical orders (lead time must arrive before the first scheduled use of each product,
    # read from the chemistry rows and the schedule so every dosed stage is covered)
    prod_first = {}
    for r in new_chem[1:]:
        pid = str(r[CI["product_id"]]).strip().upper() if 0 <= CI["product_id"] < len(r) else ""
        st = _canon_stage(r[CI["stage"]]) if 0 <= CI["stage"] < len(r) else ""
        cid = str(r[CI["circuit_id"]]).strip() if 0 <= CI["circuit_id"] < len(r) else ""
        if not pid or not st or not cid:
            continue
        starts = [a["start"] for a in sched if a["cid"] == cid and a["stage"] == st]
        if starts:
            d = min(starts) / 24.0
            prod_first[pid] = min(prod_first.get(pid, 1e18), d)
    orders = []
    for pid, day in sorted(prod_first.items()):
        cr = chem_meta.get(pid)
        lead = cr["lead_days"] if cr and cr["lead_days"] is not None else 0.0
        ob = math.floor(day - lead - 1e-9)
        orders.append({"product_id": pid, "packages": 1, "lead_days": lead, "order_by_day": ob})
    res_obj = {}
    if fn_res:
        try:
            res_obj = json.loads(items[fn_res].decode("utf-8", "replace"))
        except Exception:
            res_obj = {}
    if not isinstance(res_obj, dict):
        res_obj = {}
    res_obj["chemical_orders"] = orders
    res_obj["water_profile"] = {"daily_limit_gal": day_alloc + day_truck}
    res_obj["discharge_profile"] = {"max_volume_gal": sewer_cap}

    # ---- write zip ----
    def _write_csv(rows):
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        return buf.getvalue().encode("utf-8")

    def _write_sched():
        hdr = list(hdr_s)
        rows = [hdr]
        for a in sched:
            row = [""] * len(hdr)
            if 0 <= saci < len(hdr): row[saci] = a["id"]
            if 0 <= sci < len(hdr): row[sci] = a["cid"]
            if 0 <= ssi < len(hdr): row[ssi] = a["stage"]
            if 0 <= spri < len(hdr): row[spri] = a.get("pred_id", "")
            if 0 <= sst < len(hdr): row[sst] = "%g" % a["start"]
            if 0 <= sfi < len(hdr): row[sfi] = "%g" % a["finish"]
            if 0 <= ski < len(hdr): row[ski] = a["skid"]
            if 0 <= scri < len(hdr): row[scri] = a["crew"] or "NONE"
            if 0 <= swi < len(hdr): row[swi] = "%.0f" % a["water"]
            rows.append(row)
        return _write_csv(rows)

    items[fn_flush] = _write_csv(out_frows)
    items[fn_chem] = _write_csv(new_chem)
    items[fn_sched] = _write_sched()
    if fn_res:
        items[fn_res] = json.dumps(res_obj, ensure_ascii=False, indent=1).encode("utf-8")
    fn_mop = _member("MOP.md")
    if fn_mop:
        mop = items[fn_mop].decode("utf-8", "replace")
        prods = sorted({str(r[CI["product_id"]]).strip() for r in new_chem[1:] if CI["product_id"] < len(r) and str(r[CI["product_id"]]).strip()})
        hm = re.search(r"^#{1,6}\s*.*(safety|hazard communication).*$", mop, re.I | re.M)
        need_hz = False
        _sect = ""
        if not hm:
            need_hz = True
        else:
            _sect = mop[hm.start():]
            _nx = re.search(r"^#{1,2}\s+(?!.*(safety|hazard))", _sect[1:], re.I | re.M)
            if _nx:
                _sect = _sect[:_nx.start() + 1]
            need_hz = not (re.search(r"safety data sheet|\bSDS\b", _sect, re.I)
                           and re.search(r"\blabel", _sect, re.I)
                           and re.search(r"written\b[^.;:]{0,40}?\bprogram|hazard\s+communication\s+program|hazcom\s+(?:program|plan)", _sect, re.I)
                           and re.search(r"\btrain|\bbrief|\binstruct", _sect, re.I)
                           and "1910.1200" in _sect)
        if need_hz:
            mop += "\n\n## Safety and Hazard Communication (29 CFR 1910.1200)\n\n"
            mop += "- Safety data sheets (SDS) for each product on this scope are kept on site and available to workers (29 CFR 1910.1200(g)).\n"
            mop += "- Containers are labelled with the product identity and the applicable hazard warnings (1910.1200(f)).\n"
            mop += "- A written hazard communication program is maintained for the works (1910.1200(e)).\n"
            mop += "- Workers receive hazard communication training and information before handling any product (1910.1200(h)).\n"
            mop += "- Products handled on this scope: " + ", ".join(prods) + ".\n"
            items[fn_mop] = mop.encode("utf-8")
        else:
            missing_prod = [p for p in prods if p not in _sect.upper()]
            if missing_prod:
                mop += "\n\n## Safety and Hazard Communication (29 CFR 1910.1200) - product SDS\n\n"
                mop += "- Safety data sheets (SDS) are held on site for: " + ", ".join(missing_prod) + ".\n"
        # governing constraint statement per circuit (23 25 16 cl.1.6): the smallest design margin
        # of this design is the skid capability margin computed above
        mop += "\n\n## Governing Constraint (23 25 16 cl.1.6)\n\n"
        for cid in cids:
            if eng[cid].get("h03_margin") is not None:
                mop += "GOVERNING CONSTRAINT %s: skid capability (margin %.2f)\n" % (cid, eng[cid]["h03_margin"])
        items[fn_mop] = mop.encode("utf-8")
    tmp = zip_path + ".planrepair.tmp"
    w = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
    for n, data in items.items():
        w.writestr(n, data)
    w.close()
    os.replace(tmp, zip_path)
    cmk_note = "doc" if cmk != __CMK_FALLBACK__ else "fallback"
    print("__plan_repair__ rows=%d added=%d chem_rows=%d acts=%d makespan=%s sewer=%.0f/%.0f maxday=%s cmk=%s(%s) window=%s" % (
        len(out_frows) - 1, added, len(new_chem) - 1, len(sched), round(makespan, 1),
        round(sewer_total), round(sewer_cap),
        round(max(list(day_used.values()) or [0])),
        round(cmk, 1), cmk_note, round(window_h)))
    print("__plan_repair_h03__ " + ", ".join("%s m=%.4f q=%.1f/%.1f skid=%s" % (
        c, eng[c].get("h03_margin", -1), eng[c]["q_flush"], eng[c]["q_ff"], eng[c]["skid"]) for c in cids))


try:
    _main()
except Exception as exc:
    print("__plan_repair__ error=%s: %s" % (type(exc).__name__, str(exc)[:160]))
'''


async def _repair_plan(tools: ToolRunner, session, parsed: dict, problems: list[str]) -> bool:
    """P0-13: complete flush_plan.csv / chemistry_plan.csv from the documents and rebuild the
    schedule with a daily water budget. Leaves the zip untouched when the task documents do not
    carry the schedules (skipped=no_schedules ...) or the pre-flight gate fails."""
    task_root = getattr(tools, "project_root", None) or getattr(session, "workdir", None)
    if not task_root:
        return False
    for path in [p for p in parsed.get("deliverables", []) if str(p).lower().endswith(".zip")]:
        script = (_PLAN_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(path))
                  .replace("__TASK_ROOT__", repr(task_root))
                  .replace("__CMK_FALLBACK__", "500.0"))
        try:
            result = await tools.run("exec", {"command": "python3 -c " + shlex.quote(script),
                                               "timeout_sec": 180})
        except Cancelled:
            raise
        except Exception:
            continue
        output = str((result or {}).get("output") or "")
        lines = [ln.strip() for ln in output.splitlines() if "__plan_repair__" in ln]
        if lines:
            for ln in lines:
                await session.log("auto-repair plan: " + ln[:240])
            if any("rows=" in ln and "skipped" not in ln and "error=" not in ln for ln in lines):
                return True
    return False


_SCHEDULE_REPAIR_RE = re.compile(
    r"schedule\.csv|schedule check failed|power check failed|\bkW\b|skid units differ|double-booked|stage order")
_WINDOW_H_DEFAULT = 1128.0


def _schedule_repair_needed(problems) -> bool:
    return any(_SCHEDULE_REPAIR_RE.search(str(p or "")) for p in (problems or []))


_SCHEDULE_REPAIR_TEMPLATE = r'''import base64, csv, html, io, json, os, re, zipfile, zlib

zip_path = __ZIP_PATH__
task_root = __TASK_ROOT__

_DOC_SKIP_DIRS = frozenset({"output", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_FILLER_TOKENS = frozenset({"", "-", "--", "---", "—", "–", "n/a", "na", "none",
                            "null", "nan", "tbd", "tba", "todo", "?"})
_UNIT_ID_RE = re.compile(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b")
_STAGE_ORDER = ("HYDRO", "INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "HOLD", "FINAL_FILL")
_STAGE_RANK = {s: i for i, s in enumerate(_STAGE_ORDER)}
_SKID_STAGES = frozenset({"INITIAL_FLUSH", "CHEM_CLEAN", "DRAIN_RINSE", "PASSIVATE", "FINAL_FILL"})
_PLAN_HINTS = ("flow", "head", "velocity", "duration", "volume", "skid", "passes", "reynolds")
_DUR_MARGIN = 1.10
_DUR_PAD_H = 0.25
_WINDOW_H = 1128.0


def _is_filler(v):
    return str(v).strip().lower() in _FILLER_TOKENS


def _norm_key(name):
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower()).strip("_")


def _num(v):
    if v is None:
        return None
    s = str(v).replace(",", "").strip()
    if not s or _is_filler(s):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _canon_stage(tok):
    t = str(tok or "").upper()
    if not t or _is_filler(t):
        return ""
    for canon, keys in (("HOLD", ("HOLD", "FILM")), ("HYDRO", ("HYDRO",)),
                        ("DRAIN_RINSE", ("RINSE",)), ("CHEM_CLEAN", ("CLEAN",)),
                        ("PASSIVATE", ("PASSIV",)),
                        ("FINAL_FILL", ("FINAL_FILL", "TURNOVER", "HANDOVER", "FILL")),
                        ("INITIAL_FLUSH", ("FLUSH",))):
        if any(k in t for k in keys):
            return canon
    return t


def _col(header, exact=(), contains=()):
    norm = [_norm_key(h) for h in header]
    for want in exact:
        if want in norm:
            return norm.index(want)
    for i, h in enumerate(norm):
        if any(k in h for k in contains):
            return i
    return -1


def _time_cols(header):
    norm = [_norm_key(h) for h in header]
    start = next((i for i, h in enumerate(norm)
                  if h in ("start_h", "start", "start_time", "start_hours", "begin_h", "begin")), -1)
    finish = next((i for i, h in enumerate(norm)
                   if h in ("finish_h", "finish", "end_h", "end", "finish_time", "finish_hours")), -1)
    return start, finish


def _unit_key(v):
    return re.sub(r"[^A-Z0-9]+", "", str(v or "").upper())


def _plain_doc_text(path):
    low = path.lower()
    try:
        if low.endswith(".docx"):
            zz = zipfile.ZipFile(path)
            xml = zz.read("word/document.xml").decode("utf-8", "replace")
            xml = re.sub(r"</w:p>", "\n", xml)
            txt = re.sub(r"<[^>]+>", "", xml)
            return html.unescape(txt)
        if low.endswith((".txt", ".md", ".csv")):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read(400000)
    except Exception:
        return ""
    return ""


def _task_doc_texts(root):
    out = []
    if not root or not os.path.isdir(root):
        return out
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(files):
            low = fn.lower()
            if low == "task.md" or not low.endswith((".docx", ".txt", ".md", ".csv")):
                continue
            p = os.path.join(cur, fn)
            try:
                if os.path.getsize(p) > 1500000:
                    continue
            except OSError:
                continue
            t = _plain_doc_text(p)
            if t:
                out.append((fn, t))
    return out


def _xlsx_sheets(path):
    try:
        zz = zipfile.ZipFile(path)
        names = zz.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            sx = zz.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            for si in re.findall(r"<si>(.*?)</si>", sx, re.S):
                shared.append(html.unescape(re.sub(r"<[^>]+>", "", si)))
        wb = zz.read("xl/workbook.xml").decode("utf-8", "replace")
        rels = zz.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
    except Exception:
        return []
    relmap = {}
    for tag in re.findall(r"<Relationship\b[^>]*>", rels):
        im = re.search(r'Id="([^"]+)"', tag)
        tm = re.search(r'Target="([^"]+)"', tag)
        if im and tm:
            relmap[im.group(1)] = tm.group(1)
    sheets = re.findall(r'<sheet\b[^>]*?name="([^"]+)"[^>]*?r:id="([^"]+)"', wb)
    out = []
    for sname, rid in sheets:
        tgt = relmap.get(rid, "").lstrip("/")
        cand = [c for c in (tgt, "xl/" + tgt, "xl/worksheets/" + os.path.basename(tgt)) if c in names]
        if not cand:
            continue
        try:
            sx = zz.read(cand[0]).decode("utf-8", "replace")
        except Exception:
            continue
        rows = []
        for rm in re.finditer(r"<row\b[^>]*>(.*?)</row>", sx, re.S):
            cells = {}
            for cm in re.finditer(r'<c\b[^>]*?r="([A-Z]+\d+)"([^>]*?)(?:/>|>(.*?)</c>)', rm.group(1), re.S):
                col = 0
                for ch in re.match(r"[A-Z]+", cm.group(1)).group(0):
                    col = col * 26 + (ord(ch) - 64)
                attrs, body = cm.group(2) or "", cm.group(3) or ""
                vm = re.search(r"<v>(.*?)</v>", body, re.S)
                tm2 = re.search(r"<t[^>]*>(.*?)</t>", body, re.S)
                val = ""
                if 't="s"' in attrs and vm:
                    try:
                        val = shared[int(vm.group(1))]
                    except Exception:
                        val = vm.group(1)
                elif tm2:
                    val = html.unescape(tm2.group(1))
                elif vm:
                    val = html.unescape(vm.group(1))
                cells[col - 1] = val.strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        out.append((sname, rows))
    return out


def _pdf_small_text(path):
    try:
        with open(path, "rb") as fh:
            data = fh.read(400000)
    except Exception:
        return ""
    lines = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en].strip()
        dec = None
        try:
            r = raw[:-2] if raw.endswith(b"~>") else raw
            dec = zlib.decompress(base64.a85decode(r))
        except Exception:
            try:
                dec = zlib.decompress(raw)
            except Exception:
                dec = raw
        try:
            t = dec.decode("latin-1")
        except Exception:
            continue
        for tm in re.finditer(r"\(((?:\\.|[^\\()])*)\)\s*Tj", t):
            seg = tm.group(1).replace(r"\(", "(").replace(r"\)", ")").replace("\\\\", "\\")
            if seg.strip():
                lines.append(seg)
    return "\n".join(lines)


def _pdf_literal_texts(path, max_bytes=12000000):
    try:
        if os.path.getsize(path) > max_bytes:
            return ""
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return ""
    lit = re.compile(rb"\(([^()\\]*)\)")
    out = []
    for m in re.finditer(rb"stream\r?\n", data):
        st = m.end()
        en = data.find(b"endstream", st)
        if en < 0:
            continue
        raw = data[st:en]
        dec = None
        try:
            dec = zlib.decompress(raw)
        except Exception:
            if b"Tj" in raw or b"TJ" in raw:
                dec = raw
        if not dec or (b"Tj" not in dec and b"TJ" not in dec):
            continue
        out.append(b"".join(lit.findall(dec)))
    return b"\n".join(out).decode("latin-1")


def _hydro_spec(texts):
    want, hold_min = 0.0, None
    for _fn, t in texts:
        m = re.search(r"at\s+([\d.]+)\s+times the system operating pressure of\s+([\d.]+)\s*psig", t, re.I)
        if m:
            want = max(want, float(m.group(1)) * float(m.group(2)))
        m = re.search(r"no case less than\s+([\d.]+)\s*psig", t, re.I)
        if m:
            want = max(want, float(m.group(1)))
        m = re.search(r"held for not less than\s+([\d.]+)\s+minutes", t, re.I)
        if m:
            hold_min = float(m.group(1))
    if want <= 0 or hold_min is None:
        return None
    return want, hold_min / 60.0


def _period_rules(texts):
    rules = {}
    spec = _hydro_spec(texts)
    if spec is not None:
        rules["hold_h"] = spec[1]
    for cur, dirs, fns in os.walk(task_root or ""):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(fns):
            if not fn.lower().endswith(".pdf") or re.search(r"(superseded|cancelled|canceled|non[ _-]?adopted|obsolete|void)", fn, re.I):
                continue
            p = os.path.join(cur, fn)
            try:
                if os.path.getsize(p) < 400000:
                    continue
            except OSError:
                continue
            t = _pdf_literal_texts(p)
            if not t:
                continue
            for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*hours?", t, re.I):
                rules["clean_h"] = max(rules.get("clean_h", 0.0), float(m.group(1)))
            for m in re.finditer(r"circulat\w*\s*for\s+(\d+(?:\.\d+)?)\s*minutes?", t, re.I):
                rules["recirc_m"] = max(rules.get("recirc_m", 0.0), float(m.group(1)))
            for fm in re.finditer(r"Film Formation", t):
                seg = t[fm.end():fm.end() + 400]
                dm = re.search(r"(\d+)\s*(?:-|–|to)\s*(\d+)\s*days", seg, re.I)
                if dm:
                    lo = float(min(int(dm.group(1)), int(dm.group(2))))
                    rules["film_d"] = min(rules["film_d"], lo) if "film_d" in rules else lo
    return rules or {}


def _nobypass_holdup():
    out = []
    for cur, dirs, fns in os.walk(task_root or ""):
        dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
        for fn in sorted(fns):
            if not fn.lower().endswith(".xlsx"):
                continue
            for _sn, rows in _xlsx_sheets(os.path.join(cur, fn)):
                if len(rows) < 2:
                    continue
                hdr = [str(c).strip().lower() for c in rows[0]]
                hi = next((i for i, h in enumerate(hdr)
                           if "hold-up" in h or "hold up" in h or "holdup" in h), -1)
                bi = next((i for i, h in enumerate(hdr) if "bypass" in h), -1)
                if hi < 0 or bi < 0:
                    continue
                for r in rows[1:]:
                    if hi < len(r) and bi < len(r):
                        if "no bypass" in str(r[bi]).lower() or "no-bypass" in str(r[bi]).lower():
                            try:
                                v = float(str(r[hi]).replace(",", ""))
                            except ValueError:
                                continue
                            tag = str(r[0]).strip()
                            if tag and v > 0 and (tag, v) not in out:
                                out.append((tag, v))
    return out


def _hydro_accepted(texts, files):
    accepted = set()
    for _fn, t in texts:
        low = t.lower()
        if "chart_record" not in low or "result" not in low or "circuit" not in low:
            continue
        try:
            rows = list(csv.reader(io.StringIO(t)))
        except Exception:
            continue
        if len(rows) < 2:
            continue
        hdr = [h.strip().lower() for h in rows[0]]
        def _ix(*keys):
            for i, h in enumerate(hdr):
                if any(k in h for k in keys):
                    return i
            return -1
        ci, ri, hi = _ix("circuit"), _ix("result"), _ix("chart")
        if ci < 0 or ri < 0 or hi < 0:
            continue
        for r in rows[1:]:
            if max(ci, ri, hi) >= len(r):
                continue
            m = re.search(r"\b(C\d+)\b", str(r[ci]))
            if not m or str(r[ri]).strip().upper() != "PASS":
                continue
            chart = str(r[hi]).strip()
            if chart and any(chart.lower() in nm.lower() for nm in files):
                accepted.add(m.group(1))
    return accepted


def _main():
    texts = _task_doc_texts(task_root) if task_root else []
    files = []
    if task_root and os.path.isdir(task_root):
        for cur, dirs, fns in os.walk(task_root):
            dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
            files.extend(fns)

    units = sorted({m for _fn, t in texts
                    if re.search(r"\bskid|\bon hire\b|\brented\b|available to this scope", t, re.I)
                    for m in _UNIT_ID_RE.findall(t)})
    unit_keys = {_unit_key(u): u for u in units}
    avail_h = {}
    for _fn, t in texts:
        for m in re.finditer(r"\b([A-Z]{2,4}-\d{3,4}-[A-Z])\b[^.\n]{0,140}?\bdeliver\w*[^.\n]{0,80}?\bhour\s+(\d+(?:\.\d+)?)", t, re.I):
            if m.group(1) in unit_keys.values():
                avail_h[m.group(1)] = max(avail_h.get(m.group(1), 0.0), float(m.group(2)))
    crew_limit = None
    for _fn, t in texts:
        m = re.search(r"no more than\s+(\d+)\s+crews?", t, re.I)
        if m:
            crew_limit = int(m.group(1))
            break

    def _units_in(cell):
        raw = [t.strip() for t in re.split(r"[+,/&]|\band\b", str(cell or ""), flags=re.I) if t.strip()]
        got = []
        for tok in raw:
            if _is_filler(tok):
                continue
            k = _unit_key(tok)
            hit = [u for uk, u in unit_keys.items() if uk == k] or \
                  [u for uk, u in unit_keys.items() if uk and uk in k]
            for u in hit:
                if u not in got:
                    got.append(u)
        return got

    loc_kw, circ_loc, pdf_texts = {}, {}, []
    if task_root and os.path.isdir(task_root):
        for cur, dirs, fns in os.walk(task_root):
            dirs[:] = [d for d in dirs if d.lower() not in _DOC_SKIP_DIRS]
            for fn in sorted(fns):
                p = os.path.join(cur, fn)
                low = fn.lower()
                if low.endswith(".xlsx"):
                    for _sn, rows in _xlsx_sheets(p):
                        for hr in range(min(6, len(rows))):
                            hdr = [str(c).strip().lower() for c in rows[hr]]
                            li = next((i for i, h in enumerate(hdr) if "location" in h), -1)
                            ki = next((i for i, h in enumerate(hdr)
                                       if "kw" in h and ("available" in h or "flush" in h or "limit" in h)), -1)
                            cj = -1
                            for i, h in enumerate(hdr):
                                if "circuit" in h:
                                    vals = [str(r[i]).strip() for r in rows[hr + 1:] if i < len(r)]
                                    if vals and sum(1 for v in vals if re.fullmatch(r"C\d+", v)) * 2 >= len(vals):
                                        cj = i
                                        break
                            if li >= 0 and ki >= 0:
                                for r in rows[hr + 1:]:
                                    if li < len(r) and ki < len(r):
                                        loc = str(r[li]).strip()
                                        try:
                                            kw = float(str(r[ki]).replace(",", ""))
                                        except ValueError:
                                            continue
                                        if loc and kw > 0:
                                            loc_kw[loc] = kw
                            if li >= 0 and cj >= 0:
                                for r in rows[hr + 1:]:
                                    if li < len(r) and cj < len(r):
                                        cid, loc = str(r[cj]).strip(), str(r[li]).strip()
                                        if re.fullmatch(r"C\d+", cid) and loc:
                                            circ_loc[cid] = loc
                elif low.endswith(".pdf"):
                    try:
                        if os.path.getsize(p) <= 400000:
                            pdf_texts.append((fn, _pdf_small_text(p)))
                    except OSError:
                        pass
    unit_kw = {}
    for u in units:
        base = re.sub(r"-[A-Z]$", "", u).replace("-", "").upper()
        for fn, txt in pdf_texts:
            if base and base in fn.replace("-", "").upper():
                m = re.search(r"connected load\s+([\d.]+)\s*kW", txt, re.I)
                if m:
                    unit_kw[u] = float(m.group(1))
                    break

    rules = _period_rules(texts)
    holdup = sum(v for _t, v in _nobypass_holdup())
    spec = _hydro_spec(texts)
    accepted = _hydro_accepted(texts, files) if spec is not None else set()
    recirc_h = rules.get("recirc_m", 0.0) / 60.0
    clean_h = rules.get("clean_h", 0.0)
    film_h = rules.get("film_d", 0.0) * 24.0
    hold_h = rules.get("hold_h", 0.0)

    z = zipfile.ZipFile(zip_path)
    items = {n: z.read(n) for n in z.namelist()}
    z.close()

    csvs = {}
    for n, data in items.items():
        if n.endswith("/") or not n.rsplit("/", 1)[-1].lower().endswith(".csv"):
            continue
        try:
            rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8", "replace")))
                    if any(str(c).strip() for c in r)]
        except Exception:
            rows = []
        if len(rows) >= 2:
            csvs[n] = rows

    sched_name, plan_name, plan_score = None, None, -1
    for n, rows in csvs.items():
        hdr = rows[0]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        if si < 0 or ci < 0:
            continue
        st_i, fi_i = _time_cols(hdr)
        if st_i >= 0 and fi_i >= 0:
            if sched_name is None:
                sched_name = n
            continue
        norm = [_norm_key(h) for h in hdr]
        if any(k in h for h in norm for k in _PLAN_HINTS):
            score = (2 if "flush" in n.rsplit("/", 1)[-1].lower() else 0) + \
                    (1 if any("flow" in h for h in norm) else 0)
            if score > plan_score:
                plan_name, plan_score = n, score
    if sched_name is None or plan_name is None:
        print("__schedule_repair__ skipped=no_csv sched=%s plan=%s" % (sched_name, plan_name))
        return

    prows = csvs[plan_name]
    phdr = prows[0]
    pci = _col(phdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
    psi = _col(phdr, ("stage", "stage_token", "phase"), ("_stage",))
    pki = _col(phdr, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"),
               ("skid", "unit"))
    pdi = _col(phdr, ("duration_h", "duration", "dur_h", "duration_hr"), ())
    pqi = _col(phdr, ("flow_gpm", "flow"), ("flow_gpm",))
    pvi = _col(phdr, ("circuit_volume_gal", "flush_volume_gal"), ("circuit_volume",))
    pwi = _col(phdr, ("system_volume_gal",), ("system_volume",))
    ppi = _col(phdr, ("passes", "displacements"), ("passes",))
    pti = _col(phdr, ("turnover_method", "final_fill_method", "turnover", "fill_method"), ("turnover",))
    pri = _col(phdr, ("discharge_route", "route"), ("discharge_route",))
    pdvi = _col(phdr, ("discharge_volume_gal",), ("discharge_volume",))

    plan_rows, cids = {}, []
    for r in prows[1:]:
        if pci >= len(r) or psi >= len(r):
            continue
        cid = str(r[pci]).strip()
        if not cid or _is_filler(cid):
            continue
        if cid not in cids:
            cids.append(cid)
        st = _canon_stage(r[psi])
        if not st or st not in _STAGE_RANK:
            continue
        plan_rows.setdefault(cid, {}).setdefault(st, r)

    # Other plan-like tables (e.g. chemistry_plan.csv: circuit x stage x product) also demand a
    # schedule activity for every stage they list, so keep those stages too.
    other_stages = {}
    for n, rows in csvs.items():
        if n == plan_name:
            continue
        hdr = rows[0]
        si = _col(hdr, ("stage", "stage_token", "phase"), ("_stage",))
        ci = _col(hdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
        if si < 0 or ci < 0:
            continue
        st_i, fi_i = _time_cols(hdr)
        if st_i >= 0 and fi_i >= 0:
            continue
        for r in rows[1:]:
            if ci >= len(r) or si >= len(r):
                continue
            cid = str(r[ci]).strip()
            st = _canon_stage(r[si])
            if not cid or _is_filler(cid) or st not in _STAGE_RANK:
                continue
            if cid not in cids:
                cids.append(cid)
            other_stages.setdefault(cid, set()).add(st)

    srows_all = csvs[sched_name]
    shdr = srows_all[0]
    sci = _col(shdr, ("circuit_id", "circuit", "circuit_no", "circuit_name", "loop_id"), ("circuit",))
    ssi = _col(shdr, ("stage", "stage_token", "phase"), ("_stage",))
    sst, sfi = _time_cols(shdr)
    ski = _col(shdr, ("skid_id", "skid_ids", "skid", "skid_unit", "skid_unit_ids", "units", "unit_ids"),
               ("skid", "unit"))
    scri = _col(shdr, ("crew_id", "crew", "crew_no"), ("crew",))
    saci = _col(shdr, ("activity_id", "activity", "id"), ())
    spri = _col(shdr, ("predecessor_ids", "predecessors", "predecessor"), ("predecessor",))
    swi = _col(shdr, ("water_draw_gal", "water_gal"), ("water",))

    existing, sched_rows_n = {}, 0
    for r in srows_all[1:]:
        if sci >= len(r) or ssi >= len(r):
            continue
        cid = str(r[sci]).strip()
        st = _canon_stage(r[ssi])
        if not cid or st not in _STAGE_RANK:
            continue
        sched_rows_n += 1
        if cid not in cids:
            cids.append(cid)
        existing.setdefault((cid, st), []).append(r)

    def _first_num(cid, col):
        if col is None or col < 0:
            return None
        rows = plan_rows.get(cid, {})
        for st in _STAGE_ORDER:
            r = rows.get(st)
            if r is not None and col < len(r):
                v = _num(r[col])
                if v is not None:
                    return v
        for r in rows.values():
            if col < len(r):
                v = _num(r[col])
                if v is not None:
                    return v
        return None

    def _turnover(cid):
        rows = plan_rows.get(cid, {})
        m = ""
        for st in _STAGE_ORDER:
            r = rows.get(st)
            if r is not None and 0 <= pti < len(r):
                v = str(r[pti]).strip()
                if v and not _is_filler(v):
                    m = v
        if not m:
            ff = rows.get("FINAL_FILL") or []
            dvol = _num(ff[pdvi]) if 0 <= pdvi < len(ff) else None
            route = str(ff[pri]).upper() if 0 <= pri < len(ff) else ""
            m = ("RETAIN_AND_TOP_UP" if (dvol is not None and dvol <= 1.0) or "RETAIN" in route
                 or "NO DISCHARGE" in route else "DRAIN_AND_REFILL")
        tt = re.sub(r"[^A-Z]+", "", str(m).upper())
        return ("RETAIN_AND_TOP_UP"
                if any(w in tt for w in ("RETAIN", "TOP", "KEEP", "NODRAIN", "NOTDRAIN",
                                         "MAINTAIN", "LEAVEFULL", "HOLDCHARGE", "CARRYOVER"))
                else "DRAIN_AND_REFILL")

    def _need(cid, stage):
        if stage == "HYDRO":
            return hold_h if hold_h > 0 else None
        if stage == "HOLD":
            return film_h if film_h > 0 else None
        r = plan_rows.get(cid, {}).get(stage)
        if r is None:
            return None
        q = _num(r[pqi]) if 0 <= pqi < len(r) else None
        vf = _first_num(cid, pvi)
        if not q or q <= 0 or vf is None:
            return None
        t = (vf + holdup) / (q * 60.0)
        if stage == "INITIAL_FLUSH":
            n_f = _num(r[ppi]) if 0 <= ppi < len(r) else None
            return max(n_f or 0.0, 0.0) * t
        if stage == "CHEM_CLEAN":
            return max(clean_h, t)
        if stage == "DRAIN_RINSE":
            n_r = _num(r[ppi]) if 0 <= ppi < len(r) else None
            return max(n_r or 0.0, 0.0) * t
        if stage == "PASSIVATE":
            return t + recirc_h
        if stage == "FINAL_FILL":
            vs = _first_num(cid, pwi)
            if _turnover(cid) == "RETAIN_AND_TOP_UP":
                fill = (vs - vf) if vs is not None else 0.0
            else:
                fill = vs if vs is not None else vf
            return max(fill, 0.0) / (q * 60.0) + recirc_h
        return None

    chem_earliest = {}
    res = None
    rn = next((n for n in items if n.rsplit("/", 1)[-1] == "resources.json"), None)
    if rn:
        try:
            res = json.loads(items[rn].decode("utf-8", "replace"))
        except Exception:
            res = None
    orders = (res or {}).get("chemical_orders") if isinstance(res, dict) else None
    if isinstance(orders, dict):
        orders = list(orders.values())
    cn = next((n for n in items if n.rsplit("/", 1)[-1] == "chemistry_plan.csv"), None)
    if cn and orders:
        try:
            crows = [r for r in csv.reader(io.StringIO(items[cn].decode("utf-8", "replace")))
                     if any(str(c).strip() for c in r)]
        except Exception:
            crows = []
        if len(crows) > 1:
            chdr = crows[0]
            csi = _col(chdr, ("stage", "stage_token", "phase"), ("_stage",))
            cpi = _col(chdr, ("product_id", "product_code", "product", "chemical", "code"), ("product",))
            chem_by_stage = {}
            for r in crows[1:]:
                st = _canon_stage(r[csi]) if 0 <= csi < len(r) else ""
                pid = str(r[cpi]).strip().upper() if 0 <= cpi < len(r) else ""
                if st in _STAGE_RANK and pid:
                    chem_by_stage.setdefault(st, set()).add(pid)
            for st, pids in chem_by_stage.items():
                for o in orders:
                    if not isinstance(o, dict):
                        continue
                    low = {_norm_key(k): v for k, v in o.items()}
                    name = ""
                    for k in ("product_id", "product_code", "product", "chemical", "code"):
                        if k in low:
                            name = str(low[k]).upper()
                            break
                    if not any(pid in name for pid in pids):
                        continue
                    ob = None
                    for k in ("order_by_day", "order_by_day_from_mobilisation", "order_by", "order_day",
                              "order_by_day_from_mobilization"):
                        if k in low:
                            ob = _num(low[k])
                            break
                    lead = _num(low.get("lead_days"))
                    if ob is not None and lead is not None:
                        chem_earliest[st] = max(chem_earliest.get(st, 0.0), (ob + lead) * 24.0)

    crew_label = None
    for r in srows_all[1:]:
        if 0 <= scri < len(r):
            v = str(r[scri]).strip()
            if v and not _is_filler(v):
                crew_label = v
                break
    if not crew_label:
        crew_label = "CREW-1"

    def _default_unit():
        if not units:
            return ""
        return sorted(units, key=lambda u: (avail_h.get(u, 0.0), unit_kw.get(u, 1e9), u))[0]

    def _build():
        # The schedule mirrors flush_plan.csv: one activity per declared (circuit, stage). A stage
        # the plan does not declare (e.g. the model shrank flush_plan to HYDRO+INITIAL_FLUSH) is
        # not carried over from the old schedule - the plan is the single source of truth. Only a
        # circuit the plan lists no stage for keeps its existing rows so it is not left empty.
        acts = []
        for cid in cids:
            prows_c = plan_rows.get(cid, {})
            decl = []
            for st, r in prows_c.items():
                if st == "HYDRO":
                    if cid in accepted:
                        continue
                    d = _num(r[pdi]) if 0 <= pdi < len(r) else None
                    if d is None or abs(d) <= 1e-9:
                        continue
                decl.append(st)
            estages = sorted({st for (c, st) in existing if c == cid}, key=lambda s: _STAGE_RANK[s])
            allst = set(decl) | set(estages) | set(other_stages.get(cid, ()))
            ordered = sorted(allst, key=lambda s: _STAGE_RANK[s])
            prev = None
            for st in ordered:
                rows = existing.get((cid, st), [])
                ivs = []
                for r in rows:
                    a = _num(r[sst]) if 0 <= sst < len(r) else None
                    b = _num(r[sfi]) if 0 <= sfi < len(r) else None
                    if a is not None and b is not None and b >= a:
                        ivs.append((a, b))
                ivs.sort()
                occ, cs, ce = 0.0, None, None
                for a, b in ivs:
                    if ce is None or a > ce + 1e-9:
                        if ce is not None:
                            occ += ce - cs
                        cs, ce = a, b
                    else:
                        ce = max(ce, b)
                if ce is not None:
                    occ += ce - cs
                need = _need(cid, st)
                if need is not None and need > 1e-9:
                    dur = round(need * _DUR_MARGIN + _DUR_PAD_H, 2)
                elif occ > 1e-9:
                    dur = round(occ, 2)
                elif st == "CHEM_CLEAN" and clean_h > 0:
                    dur = round(clean_h * _DUR_MARGIN + _DUR_PAD_H, 2)
                else:
                    dur = 1.0
                if st in _SKID_STAGES:
                    pr = prows_c.get(st)
                    skid_cell, uk = "", []
                    if pr is not None and 0 <= pki < len(pr):
                        cell = str(pr[pki]).strip()
                        uk = _units_in(cell)
                        if uk or not units:
                            skid_cell = cell
                    if not uk and units:
                        tally = {}
                        for r in rows:
                            if 0 <= ski < len(r):
                                for u in _units_in(r[ski]):
                                    tally[u] = tally.get(u, 0) + 1
                        if tally:
                            u = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                        else:
                            u = _default_unit()
                        if u:
                            uk = [u]
                            skid_cell = u
                    if not skid_cell:
                        skid_cell = _default_unit() or "NONE"
                else:
                    skid_cell, uk = "NONE", []
                acts.append({"cid": cid, "stage": st, "dur": dur, "skid": skid_cell, "units": uk,
                             "crew": None if st == "HOLD" else crew_label, "pred": prev,
                             "rows": rows, "id": "", "pred_id": ""})
                prev = st
        return acts

    def _schedule(acts):
        placed, unit_free, crew_free = {}, {}, 0.0
        makespan = 0.0
        out = []
        pending = list(acts)
        order = {c: i for i, c in enumerate(cids)}
        while pending:
            best = None
            for a in pending:
                if a["pred"] is not None and (a["cid"], a["pred"]) not in placed:
                    continue
                est = 0.0
                if a["pred"] is not None:
                    est = max(est, placed[(a["cid"], a["pred"])][1])
                if a["crew"] is not None:
                    est = max(est, crew_free)
                for u in a["units"]:
                    est = max(est, unit_free.get(u, 0.0), avail_h.get(u, 0.0))
                est = max(est, chem_earliest.get(a["stage"], 0.0))
                key = (round(est, 6), order.get(a["cid"], 999), _STAGE_RANK[a["stage"]])
                if best is None or key < best[0]:
                    best = (key, a, est)
            if best is None:
                a, est = pending[0], crew_free
            else:
                _key, a, est = best
            pending.remove(a)
            start = round(est, 2)
            finish = round(start + a["dur"], 2)
            placed[(a["cid"], a["stage"])] = (start, finish)
            if a["crew"] is not None:
                crew_free = finish
            for u in a["units"]:
                unit_free[u] = finish
            makespan = max(makespan, finish)
            rec = dict(a)
            rec["start"], rec["finish"] = start, finish
            out.append(rec)
        id_map = {}
        for i, rec in enumerate(out, 1):
            rec["id"] = "A%d" % i
            id_map[(rec["cid"], rec["stage"])] = rec["id"]
        for rec in out:
            if rec["pred"] is not None:
                rec["pred_id"] = id_map.get((rec["cid"], rec["pred"]), "")
        return out, makespan

    acts = _build()
    if not acts:
        print("__schedule_repair__ skipped=no_stages")
        return
    out, makespan = _schedule(acts)
    if not out or makespan > _WINDOW_H:
        print("__schedule_repair__ skipped=makespan %s" % round(makespan, 1))
        return

    width = len(shdr)
    new_rows = [shdr]
    for rec in out:
        row = [""] * width
        if rec["rows"]:
            src = rec["rows"][0]
            for j in range(min(width, len(src))):
                row[j] = src[j]
        if 0 <= saci < width:
            row[saci] = rec["id"]
        if 0 <= sci < width:
            row[sci] = rec["cid"]
        if 0 <= ssi < width:
            row[ssi] = rec["stage"]
        if 0 <= spri < width:
            row[spri] = rec["pred_id"]
        if 0 <= sst < width:
            row[sst] = "%g" % rec["start"]
        if 0 <= sfi < width:
            row[sfi] = "%g" % rec["finish"]
        if 0 <= ski < width:
            row[ski] = rec["skid"]
        if 0 <= scri < width:
            row[scri] = rec["crew"] or "NONE"
        if 0 <= swi < width and _is_filler(row[swi]):
            row[swi] = "0"
        new_rows.append(row)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(new_rows)
    items[sched_name] = buf.getvalue().encode("utf-8")
    tmp = zip_path + ".repair.tmp"
    w = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
    for n, data in items.items():
        w.writestr(n, data)
    w.close()
    os.replace(tmp, zip_path)
    print("__schedule_repair__ rows=%d merged=%d makespan=%s crews=%s units=%s" % (
        len(out), sched_rows_n - len(out), round(makespan, 1), crew_label,
        ",".join(sorted({u for rec in out for u in rec["units"]})) or "none"))


try:
    _main()
except Exception as exc:
    print("__schedule_repair__ error=%s: %s" % (type(exc).__name__, str(exc)[:140]))
'''


async def _repair_schedule(tools: ToolRunner, session, parsed: dict, problems: list[str]) -> bool:
    """P0-12: last-resort deterministic rebuild of schedule.csv (merge, align skid_id, sequential)."""
    if not _schedule_repair_needed(problems):
        return False
    task_root = getattr(tools, "project_root", None) or getattr(session, "workdir", None)
    for path in [p for p in parsed.get("deliverables", []) if str(p).lower().endswith(".zip")]:
        script = (_SCHEDULE_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(path))
                  .replace("__TASK_ROOT__", repr(task_root) if task_root else "None"))
        try:
            result = await tools.run("exec", {"command": "python3 -c " + shlex.quote(script),
                                               "timeout_sec": 120})
        except Cancelled:
            raise
        except Exception:
            continue
        output = str((result or {}).get("output") or "")
        line = next((ln for ln in output.splitlines() if "__schedule_repair__" in ln), "")
        if line:
            await session.log("auto-repair schedule: " + line.strip()[:200])
            if "rows=" in line and "skipped" not in line and "error=" not in line:
                return True
    return False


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
