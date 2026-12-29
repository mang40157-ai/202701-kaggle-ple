"""Loop tests with a scripted model and an in-memory session.

These run without Docker, without a network and without a paid model, and cover
the two behaviours Stage 1 depends on: the reflection loop stops at two rounds,
and a named deliverable is actually written before `done`.
"""

import json
import unittest

from harness import solve
from ple_agent.model import ModelError, Reply, ToolCall
from ple_agent.tools import MAX_TOOL_RESULT_CHARS


class FakeSession:
    def __init__(self, instruction, workdir="/app"):
        self.session_id = "test"
        self.instruction = instruction
        self.workdir = workdir
        self.limits = {"agent_timeout_sec": 3600, "exec_timeout_sec": 600, "max_output_bytes": 100000}
        self.mcp_servers = []
        self.written = []
        self.files = {}
        self.logs = []
        self.usage = []
        self.executed = 0
        self.read_paths = []
        self.model_calls = 0

    async def log(self, text):
        self.logs.append(text)

    async def usage(self, model, input_tokens, output_tokens, cache_read_tokens=0):
        self.model_calls += 1
        self.usage.append((model, input_tokens, output_tokens))

    async def exec(self, command, timeout_sec=120):
        self.executed += 1
        output = f"{self.workdir}\n---\n12\t./design.md\n---\n210\t./design.md\n"
        return {"exit_code": 0, "output": output, "truncated": False, "timed_out": False}

    async def read_text(self, path, max_bytes=2_000_000):
        if path not in self.files:
            raise RuntimeError(f"no such file: {path}")
        self.read_paths.append(path)
        return self.files[path]

    async def read_bytes(self, path):
        text = await self.read_text(path)
        return {"data": text.encode(), "size": len(text), "truncated": False}

    async def write_text(self, path, text, append=False):
        self.files[path] = self.files.get(path, "") + text if append else text
        if path not in self.written:
            self.written.append(path)
        return len(text.encode())

    def time_left(self):
        return 3600.0

    def partial_final_message(self):
        return "cancelled"


class ScriptedModel:
    def __init__(self, script):
        self.model = "test-model"
        self.script = list(script)
        self.calls = []
        self.tool_lists = []

    async def chat(self, messages, tools=None, **kwargs):
        self.calls.append([dict(message) for message in messages])
        self.tool_lists.append([(t.get("function") or {}).get("name") for t in (tools or [])])
        if not self.script:
            raise AssertionError("the harness called the model more often than the script allows")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def write_call(path, content):
    return ToolCall(
        id="call_1",
        name="write_file",
        arguments=json.dumps({"path": path, "content": content}),
    )


class LoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_tool_call_then_verified_answer(self):
        session = FakeSession("Compute the load and write it to /app/out.txt.")
        model = ScriptedModel([
            Reply(tool_calls=[write_call("/app/out.txt", "222.4 N")], finish_reason="tool_calls"),
            Reply(content="Wrote /app/out.txt. The 50 lbf load is 50 lbf = 222.4 N."),
        ])
        final = await solve(session, model)
        self.assertIn("Files written: /app/out.txt", final)
        self.assertIn("reflection rounds: 0", final)
        self.assertEqual(session.files["/app/out.txt"], "222.4 N")

    async def test_wrong_equality_triggers_one_reflection(self):
        session = FakeSession("Report the load.")
        model = ScriptedModel([
            Reply(content="The load is 50 lbf = 250 N."),
            Reply(content="Corrected: 50 lbf = 222.4 N."),
        ])
        final = await solve(session, model)
        self.assertIn("reflection rounds: 1", final)
        self.assertIn("Verification: verified", final)
        # the violation was fed back to the model
        self.assertTrue(any("unit_conversion" in str(message.get("content", "")) for message in model.calls[-1]))

    async def test_same_violation_stops_after_one_round(self):
        session = FakeSession("Report the load.")
        model = ScriptedModel([
            Reply(content="The load is 50 lbf = 250 N."),
            Reply(content="The load is 50 lbf = 250 N."),
        ])
        final = await solve(session, model)
        self.assertIn("reflection rounds: 1", final)
        self.assertIn("unresolved_violations", final)

    async def test_reflection_is_capped_at_two(self):
        session = FakeSession("Report the load.")
        model = ScriptedModel([
            Reply(content="50 lbf = 250 N;\n12 in = 1 m."),
            Reply(content="The load is 50 lbf = 250 N."),
            Reply(content="The load is 50 lbf = 260 N."),
        ])
        final = await solve(session, model)
        self.assertIn("reflection rounds: 2", final)
        self.assertIn("unresolved_violations", final)
        self.assertEqual(len(model.calls), 3)

    async def test_reflection_stops_when_the_draft_gets_worse(self):
        session = FakeSession("Report the load.")
        model = ScriptedModel([
            Reply(content="The load is 50 lbf = 250 N."),
            Reply(content="50 lbf = 250 N;\n12 in = 1 m."),
        ])
        final = await solve(session, model)
        self.assertIn("reflection rounds: 1", final)
        self.assertIn("reflection_no_progress", final)

    async def test_named_deliverable_is_written_before_finishing(self):
        session = FakeSession("Write the report to /app/report.md.")
        model = ScriptedModel([
            Reply(content="The analysis is complete."),
            Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
            Reply(content="Wrote /app/report.md."),
        ])
        final = await solve(session, model)
        self.assertIn("/app/report.md", session.written)
        self.assertIn("Files written: /app/report.md", final)
        # the prose answer without the deliverable was refused, not accepted as the final answer
        refused = " ".join(str(m.get("content", "")) for m in model.calls[1])
        self.assertIn("cannot be your final answer", refused)
        self.assertIn("Verification: verified", final)

    async def test_relative_deliverable_counts_as_written(self):
        session = FakeSession(
            "Create a file named `hello.txt` in the current working directory (`/app`) whose entire "
            "content is the single line:\n\nHELLO\n\nWhen the file exists, reply with the word done and stop."
        )
        model = ScriptedModel([
            Reply(tool_calls=[write_call("/app/hello.txt", "HELLO\n")], finish_reason="tool_calls"),
            Reply(content="done"),
        ])
        final = await solve(session, model)
        self.assertEqual(session.files["/app/hello.txt"], "HELLO\n")
        self.assertEqual(len(model.calls), 2, "no extra round: the deliverable already exists")
        self.assertIn("Files written: /app/hello.txt", final)

    async def test_model_error_ends_with_a_final_message(self):
        session = FakeSession("Report the load.")
        model = ScriptedModel([ModelError("model rate limited (429)")])
        final = await solve(session, model)
        self.assertIn("Model issue", final)
        self.assertIn("Verification: model_error", final)

    async def test_long_tool_output_is_marked_as_truncated(self):
        session = FakeSession("Inspect the logs.")
        long_output = "x" * (MAX_TOOL_RESULT_CHARS + 500)

        async def noisy_exec(command, timeout_sec=120):
            return {"exit_code": 0, "output": long_output, "truncated": False, "timed_out": False}

        session.exec = noisy_exec
        model = ScriptedModel([
            Reply(tool_calls=[ToolCall(id="call_1", name="exec", arguments=json.dumps({"command": "cat big.log"}))]),
            Reply(content="Done."),
        ])
        await solve(session, model)
        tool_message = [m for m in model.calls[-1] if m.get("role") == "tool"][0]
        self.assertIn("output_truncated", tool_message["content"])

    async def test_unknown_tool_is_reported_back_not_fatal(self):
        session = FakeSession("Do the task.")
        model = ScriptedModel([
            Reply(tool_calls=[ToolCall(id="call_9", name="send_email", arguments="{}")]),
            Reply(content="Done."),
        ])
        final = await solve(session, model)
        tool_message = [m for m in model.calls[-1] if m.get("role") == "tool"][0]
        self.assertIn("unknown_tool", tool_message["content"])
        self.assertIn("Verification: verified", final)

    async def test_cut_off_reply_continues_instead_of_finishing(self):
        """A reply stopped by the output cap is not the answer: the loop asks for tools."""
        session = FakeSession("Write the memo to /app/memo.md.")
        model = ScriptedModel([
            Reply(content="# Memo\nThe cooling plant is sized", finish_reason="length"),
            Reply(tool_calls=[write_call("/app/memo.md", "# Memo\n")], finish_reason="tool_calls"),
            Reply(content="Wrote /app/memo.md."),
        ])
        final = await solve(session, model)
        self.assertIn("/app/memo.md", session.written)
        nudge = [m for m in model.calls[1] if m.get("role") == "user"][-1]["content"]
        self.assertIn("output limit", nudge)
        self.assertIn("Verification: verified", final)

    async def test_two_capped_replies_demand_a_tool_call(self):
        """18 capped replies with no tool call happened once (pilot, gemma4:26b)."""
        session = FakeSession("Compute the shear and write /app/shear.json.")
        model = ScriptedModel([
            Reply(content="Let me work through the loads", finish_reason="length"),
            Reply(content="The diaphragm shear follows from", finish_reason="length"),
            Reply(tool_calls=[write_call("/app/shear.json", "{\"total_shear_kip\": 28.8}")],
                  finish_reason="tool_calls"),
            Reply(content="Wrote /app/shear.json with the 28.8 kip total."),
        ])
        await solve(session, model)
        second_nudge = [m for m in model.calls[2] if m.get("role") == "user"][-1]["content"]
        self.assertIn("must be one tool call", second_nudge)

    async def test_truncated_tool_call_is_blocked_and_asks_to_split(self):
        """P0-2: smoke call 6 was an exec heredoc cut at the 1,600-token cap. A length reply
        that carries a partial tool call must not run and must not become a tool exchange."""
        session = FakeSession("Write the report to /app/out.txt.")
        cut = ToolCall(id="cut1", name="write_file",
                       arguments=json.dumps({"path": "/app/out.txt", "content": "# Report\n" + "x" * 50}))
        model = ScriptedModel([
            Reply(tool_calls=[cut], finish_reason="length", output_tokens=1600),
            Reply(tool_calls=[write_call("/app/out.txt", "real content\n")], finish_reason="tool_calls"),
            Reply(content="Wrote /app/out.txt."),
        ])
        final = await solve(session, model)
        second_call = model.calls[1]
        self.assertFalse(any(m.get("role") == "tool" and m.get("tool_call_id") == "cut1"
                             for m in second_call))
        nudge = [m for m in second_call if m.get("role") == "user"][-1]["content"]
        self.assertIn("hit the output limit", nudge)
        self.assertIn("NOT executed", nudge)
        self.assertIn("write_file", nudge)
        self.assertIn("append=true", nudge)
        self.assertTrue(any("truncated tool call blocked at call 1" in entry for entry in session.logs))
        self.assertEqual(session.files["/app/out.txt"], "real content\n")
        self.assertIn("Verification: verified", final)

    async def test_ensure_blocks_a_truncated_tool_call(self):
        import harness as harness_module
        old_calls, old_ensure = harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS
        harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = 1, 2
        try:
            session = FakeSession("Write the report to /app/report.md.")
            cut = ToolCall(id="cut9", name="write_file",
                           arguments=json.dumps({"path": "/app/report.md", "content": "CUT"}))
            model = ScriptedModel([
                Reply(content="Explored only."),
                Reply(tool_calls=[cut], finish_reason="length", output_tokens=1600),
                Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
                Reply(content="Wrote /app/report.md."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = old_calls, old_ensure
        self.assertEqual(session.files.get("/app/report.md"), "# Report\n")
        self.assertIn("truncated tool call blocked at ensure 1", " ".join(session.logs))
        self.assertIn("Files written: /app/report.md", final)

    async def test_deliverable_is_forced_after_the_call_budget_is_spent(self):
        """2026-12-21: 30 calls of exploration hit MAX_MODEL_CALLS and the old guard skipped the
        forced write round, so both measured dev tasks ended with no file (ERR_NO_SUBMISSION)."""
        import harness as harness_module
        old_calls, old_ensure = harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS
        harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = 2, 3
        try:
            session = FakeSession("Write the report to /app/report.md.")
            model = ScriptedModel([
                Reply(tool_calls=[ToolCall(id="c1", name="send_email", arguments="{}")], finish_reason="tool_calls"),
                Reply(tool_calls=[ToolCall(id="c2", name="send_email", arguments="{}")], finish_reason="tool_calls"),
                Reply(content="Still exploring, no file yet."),
                Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
            ])
            final = await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = old_calls, old_ensure
        self.assertIn("/app/report.md", session.written)
        self.assertIn("Files written: /app/report.md", final)
        self.assertIn("Verification: budget", final)

    async def test_write_nudge_appears_when_calls_run_low(self):
        import harness as harness_module
        old_calls, old_left = harness_module.MAX_MODEL_CALLS, harness_module.FORCE_WRITE_CALLS_LEFT
        harness_module.MAX_MODEL_CALLS, harness_module.FORCE_WRITE_CALLS_LEFT = 8, 6
        try:
            session = FakeSession("Write the report to /app/report.md.")
            model = ScriptedModel([
                Reply(tool_calls=[ToolCall(id="c1", name="send_email", arguments="{}")], finish_reason="tool_calls"),
                Reply(tool_calls=[ToolCall(id="c2", name="send_email", arguments="{}")], finish_reason="tool_calls"),
                Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
                Reply(content="Wrote /app/report.md."),
            ])
            await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS, harness_module.FORCE_WRITE_CALLS_LEFT = old_calls, old_left
        third_call_messages = " ".join(str(m.get("content", "")) for m in model.calls[2])
        self.assertIn("Create them NOW", third_call_messages)
        self.assertIn("write_file", third_call_messages)
        self.assertIn("/app/report.md", third_call_messages)

    async def test_write_gate_limits_tools_after_gate_call(self):
        """2026-12-22: 40 calls with 19 tool calls and no write_file — after the gate call only
        write-capable tools are offered while the named deliverable is missing."""
        import harness as harness_module
        old_gate = harness_module.WRITE_GATE_CALL
        harness_module.WRITE_GATE_CALL = 1
        try:
            session = FakeSession("Write the report to /app/report.md.")
            model = ScriptedModel([
                Reply(tool_calls=[ToolCall(id="c1", name="exec", arguments=json.dumps({"command": "ls"}))],
                      finish_reason="tool_calls"),
                Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
                Reply(content="Wrote /app/report.md."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.WRITE_GATE_CALL = old_gate
        self.assertIn("read_file", model.tool_lists[0])
        self.assertNotIn("read_file", model.tool_lists[1])
        self.assertNotIn("list_files", model.tool_lists[1])
        self.assertIn("write_file", model.tool_lists[1])
        self.assertIn("exec", model.tool_lists[1])
        second_call_messages = " ".join(str(m.get("content", "")) for m in model.calls[1])
        self.assertIn("STOP EXPLORING", second_call_messages)
        self.assertIn("Files written: /app/report.md", final)

    async def test_ensure_runs_exec_build_calls(self):
        """The forced round used to execute write_file only and silently dropped the exec + python3
        zipfile call the harness itself tells the model to make."""
        import harness as harness_module
        old_calls, old_ensure = harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS
        harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = 1, 2
        try:
            session = FakeSession("Write the report to /app/report.md.")
            model = ScriptedModel([
                Reply(tool_calls=[ToolCall(id="c1", name="exec", arguments=json.dumps({"command": "ls"}))],
                      finish_reason="tool_calls"),
                Reply(content="Explored only."),
                Reply(tool_calls=[ToolCall(id="build1", name="exec",
                                           arguments=json.dumps({"command": "python3 make_zip.py"}))],
                      finish_reason="tool_calls"),
                Reply(content="Built the zip."),
            ])
            await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = old_calls, old_ensure
        fourth_call = model.calls[3]
        self.assertTrue(any(m.get("tool_call_id") == "build1" for m in fourth_call if m.get("role") == "tool"))
        self.assertGreaterEqual(session.executed, 2)
        self.assertNotIn("read_file", model.tool_lists[2])
        self.assertIn("write_file", model.tool_lists[2])

    async def test_project_root_resolves_relative_deliverable_path(self):
        """session workdir /app but the task says "You are working in /app/proj" and names
        output/submission.zip relative to it: a relative write must land under the project root."""
        session = FakeSession(
            "You are working in `/app/proj`. Read the documents there first. "
            "Write the final deliverable to `output/submission.zip`.",
            workdir="/app",
        )
        model = ScriptedModel([
            Reply(tool_calls=[write_call("output/submission.zip", "PK")], finish_reason="tool_calls"),
            Reply(content="Wrote output/submission.zip."),
        ])
        final = await solve(session, model)
        self.assertIn("/app/proj/output/submission.zip", session.files)
        self.assertIn("Files written: /app/proj/output/submission.zip", final)
        self.assertNotIn("Deliverables not written", final)


class ZipFakeSession(FakeSession):
    """FakeSession whose exec answers the harness's own submission zip check."""

    def __init__(self, instruction, workdir="/app"):
        super().__init__(instruction, workdir)
        self.zip_checks = []
        self.zip_check_count = 0

    async def exec(self, command, timeout_sec=120):
        if "PLE_ZIP_CHECK" in command:
            self.executed += 1
            self.zip_check_count += 1
            payload = self.zip_checks.pop(0) if self.zip_checks else {"zip": "", "missing": [], "invalid": [], "members": {}}
            return {"exit_code": 0, "output": "PLE_ZIP_CHECK=" + json.dumps(payload),
                    "truncated": False, "timed_out": False}
        return await super().exec(command, timeout_sec=timeout_sec)


class ZipSubmissionTest(unittest.IsolatedAsyncioTestCase):
    INSTRUCTION = (
        "You are working in `/app/proj`. Read `task.md` first.\n"
        "Write the final deliverable to `/app/proj/output/submission.zip`.\n"
        "The archive must contain `report.md` and `table.csv`."
    )

    def test_required_zip_members_come_from_bare_backticked_names(self):
        import harness as harness_module
        self.assertEqual(
            harness_module._required_zip_members(self.INSTRUCTION, ["/app/proj/output/submission.zip"]),
            {"/app/proj/output/submission.zip": ["report.md", "table.csv"]},
        )

    async def test_incomplete_archive_is_refused_and_checked_again(self):
        """2026-12-22 밤샘 3차: the probe marked 2/5 zip as present and the loop accepted 'verified'.
        A zip that fails the member/format check keeps the gate closed and its prose answer is refused."""
        import harness as harness_module
        old_gate = harness_module.WRITE_GATE_CALL
        harness_module.WRITE_GATE_CALL = 1
        try:
            session = ZipFakeSession(self.INSTRUCTION)
            session.zip_checks = [
                {"zip": "/app/proj/output/submission.zip", "missing": ["table.csv"],
                 "invalid": [], "members": {"report.md": 12}},
                {"zip": "/app/proj/output/submission.zip", "missing": [], "invalid": [],
                 "members": {"report.md": 12, "table.csv": 20}},
            ]
            model = ScriptedModel([
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK")], finish_reason="tool_calls"),
                Reply(content="I made a first version of the archive."),
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK2")], finish_reason="tool_calls"),
                Reply(content="Completed and checked the archive."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.WRITE_GATE_CALL = old_gate
        self.assertEqual(session.zip_check_count, 2)
        third = " ".join(str(m.get("content", "")) for m in model.calls[2])
        self.assertIn("table.csv", third)
        self.assertIn("That cannot be your final answer", third)
        self.assertNotIn("read_file", model.tool_lists[1])
        self.assertNotIn("read_file", model.tool_lists[2])
        self.assertIn("Submission check: ok", final)

    async def test_gate_log_and_final_message_show_submission_failure(self):
        import harness as harness_module
        old_calls = harness_module.MAX_MODEL_CALLS
        harness_module.MAX_MODEL_CALLS = 2
        try:
            session = ZipFakeSession(self.INSTRUCTION)
            failing = {"zip": "/app/proj/output/submission.zip", "missing": ["table.csv"],
                       "invalid": ["report.md: empty file"], "members": {"report.md": 0}}
            session.zip_checks = [dict(failing) for _ in range(4)]
            model = ScriptedModel([
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK")], finish_reason="tool_calls"),
                Reply(content="First version only."),
                Reply(content="Still incomplete."),
                Reply(content="Still incomplete."),
                Reply(content="Still incomplete."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS = old_calls
        self.assertIn("Submission check: FAILED", final)
        self.assertIn("table.csv", final)
        self.assertTrue(any("zip check" in entry for entry in session.logs))

    async def test_first_zip_pass_injects_format_passed_prompt(self):
        """2026-12-22 밤샘 4차: zip did not exist at call 14 (problems=[]) and passed at call 15
        (problems=[]), so before/after equality hid the pass. The FIRST pass must log ok and
        inject the 'content not verified, keep working' prompt with the calls left."""
        import harness as harness_module
        old_gate = harness_module.WRITE_GATE_CALL
        harness_module.WRITE_GATE_CALL = 1
        try:
            session = ZipFakeSession(self.INSTRUCTION)
            session.zip_checks = [
                {"zip": "/app/proj/output/submission.zip", "missing": [], "invalid": [],
                 "members": {"report.md": 12, "table.csv": 20}},
            ]
            model = ScriptedModel([
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK")], finish_reason="tool_calls"),
                Reply(content="Done."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.WRITE_GATE_CALL = old_gate
        second = " ".join(str(m.get("content", "")) for m in model.calls[1])
        self.assertIn("FORMAT CHECK PASSED", second)
        self.assertIn("CONTENT NOT YET VERIFIED", second)
        self.assertIn("model calls", second)
        self.assertTrue(any("zip check at call 1: ok" in entry for entry in session.logs))
        self.assertIn("Submission check: ok", final)

    async def test_unchanged_archive_after_a_patch_gets_a_stale_rebuild_nudge(self):
        """P0-8b: the model edited submission_temp/*.csv but never rebuilt the zip; the check
        returned the same problems and no prompt was injected. A short nudge must tell it to
        rebuild the archive in the same exec call."""
        import harness as harness_module
        old_gate = harness_module.WRITE_GATE_CALL
        old_calls = harness_module.MAX_MODEL_CALLS
        harness_module.WRITE_GATE_CALL = 1
        harness_module.MAX_MODEL_CALLS = 3
        try:
            session = ZipFakeSession(self.INSTRUCTION)
            failing = {"zip": "/app/proj/output/submission.zip", "missing": ["table.csv"],
                       "invalid": ["report.md: empty file"], "members": {"report.md": 0}}
            session.zip_checks = [dict(failing) for _ in range(6)]
            edit = ToolCall(id="call_2", name="exec", arguments=json.dumps(
                {"command": "python3 - <<'PY'\n# write submission_temp/table.csv\nPY", "timeout_sec": 30}))
            model = ScriptedModel([
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK")], finish_reason="tool_calls"),
                Reply(tool_calls=[edit], finish_reason="tool_calls"),
                Reply(content="Done."),
                Reply(content="Done."),
                Reply(content="Done."),
                Reply(content="Done."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.WRITE_GATE_CALL = old_gate
            harness_module.MAX_MODEL_CALLS = old_calls
        third = " ".join(str(m.get("content", "")) for m in model.calls[2])
        self.assertIn("SUBMISSION ARCHIVE UNCHANGED", third)
        self.assertIn("submission_temp", third)
        self.assertIn("SAME script", third)
        self.assertIn("zipfile.ZipFile", third)
        self.assertTrue(any("archive unchanged, stale nudge" in entry for entry in session.logs))
        # a direct unit check of the prompt text
        p = harness_module._zip_stale_prompt(["table.csv: missing"], 16)
        self.assertIn("SUBMISSION ARCHIVE UNCHANGED", p)
        self.assertIn("table.csv: missing", p)
        self.assertIn("%d model calls left" % max(0, harness_module.MAX_MODEL_CALLS - 16), p)

    async def test_empty_sheet_problem_keeps_gate_and_refuses_answer(self):
        import harness as harness_module
        old_gate = harness_module.WRITE_GATE_CALL
        old_calls = harness_module.MAX_MODEL_CALLS
        harness_module.WRITE_GATE_CALL = 1
        harness_module.MAX_MODEL_CALLS = 2
        try:
            session = ZipFakeSession(self.INSTRUCTION)
            empty_sheet = {"zip": "/app/proj/output/submission.zip", "missing": [],
                           "invalid": ["table.csv: empty sheet(s) with no data rows: Sheet1"],
                           "members": {"report.md": 12, "table.csv": 20}}
            session.zip_checks = [dict(empty_sheet) for _ in range(6)]
            model = ScriptedModel([
                Reply(tool_calls=[write_call("/app/proj/output/submission.zip", "PK")], finish_reason="tool_calls"),
                Reply(content="Placeholder only."),
                Reply(content="Still placeholder."),
                Reply(content="Still placeholder."),
                Reply(content="Still placeholder."),
                Reply(content="Still placeholder."),
            ])
            final = await solve(session, model)
        finally:
            harness_module.WRITE_GATE_CALL = old_gate
            harness_module.MAX_MODEL_CALLS = old_calls
        second = " ".join(str(m.get("content", "")) for m in model.calls[1])
        self.assertIn("empty sheet", second)
        self.assertTrue(any("empty sheet" in entry for entry in session.logs))
        self.assertIn("Submission check: FAILED", final)
        self.assertIn("empty sheet", final)


    def test_tool_error_signature_and_pivot_prompt(self):
        """2026-12-22 밤샘 5차: 같은 실패 2회 연속 감지용 서명과 전환 안내."""
        import harness
        sig1 = harness._tool_error_signature("exec", {"ok": False, "output": "Traceback\nModuleNotFoundError: x"})
        sig2 = harness._tool_error_signature("exec", {"ok": True, "output": "Boundary not found in A-ROOF"})
        self.assertEqual(sig1, "exec: ModuleNotFoundError: x")
        self.assertEqual(sig2, "exec: Boundary not found in A-ROOF")
        self.assertEqual(harness._tool_error_signature("exec", {"ok": True, "output": "done"}), "")
        self.assertIn("twice in a row", harness._pivot_prompt(sig1))

    def test_zip_check_template_flags_placeholder_rows(self):
        """5차 내용 게이트 보완: xlsx 데이터 셀의 TBD/placeholder/representative 를 invalid 로 잡는다."""
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import openpyxl
        import harness

        def make_zip(path, rows):
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Sheet1"
            for r in rows:
                ws.append(r)
            buf = io.BytesIO()
            wb.save(buf)
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("tbl.xlsx", buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            ok_zip = os.path.join(td, "ok.zip")
            make_zip(ok_zip, [["a", "b"], [1, 2.5]])
            bad_zip = os.path.join(td, "bad.zip")
            make_zip(bad_zip, [["a", "b"], ["TBD", "representative values"]])

            def check(zp):
                script = harness._zip_check_script(zp, ["tbl.xlsx"])
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    exec(compile(script, "zipcheck", "exec"), {})
                line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
                return json.loads(line.split("=", 1)[1])

            good = check(ok_zip)
            bad = check(bad_zip)
        self.assertEqual(good["invalid"], [])
        self.assertTrue(any("placeholder" in x for x in bad["invalid"]))
class ZipTextGateTest(unittest.TestCase):
    """P0-2: the smoke zip passed with 25-byte dummies (`header1,header2`,
    `{"status": "placeholder"}`, `# MOP`) because the content gate looked at xlsx cells only."""

    GOOD = {
        "flush_plan.csv": ("station,flow_m3_per_h,pressure_drop_kpa,status\n"
                           "CW-01,12.5,45.2,accepted\nCW-02,11.8,44.9,accepted\nCW-03,13.1,46.0,accepted\n"),
        "resources.json": ('{"resources": [{"id": "P-101", "type": "pump", "rated_kw": 7.5}, '
                           '{"id": "T-201", "type": "tank", "volume_m3": 12.0}]}'),
        "MOP.md": ("# Method of Operation\n\n"
                   "1. Open the isolation valve on the cooling water supply and confirm the flow rate reaches 12.5 m3/h.\n"
                   "2. Flush the loop for 30 minutes until the conductivity falls below 20 uS/cm.\n"
                   "3. Record the pressure drop at every station and sign the acceptance sheet.\n"),
    }

    def _check(self, files: dict):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_smoke_dummy_files_are_rejected(self):
        result = self._check({
            "flush_plan.csv": "header1,header2\nval1,val2",
            "resources.json": '{"status": "placeholder"}',
            "MOP.md": "# MOP",
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("flush_plan.csv", joined)
        self.assertIn("resources.json", joined)
        self.assertIn("MOP.md", joined)

    def test_real_text_files_pass(self):
        self.assertEqual(self._check(self.GOOD)["invalid"], [])

    def test_placeholder_cells_and_invalid_json_are_rejected(self):
        result = self._check({
            "flush_plan.csv": ("station,flow_m3_per_h,pressure_drop_kpa\n"
                               "CW-01,TBD,45.2\nCW-02,11.8,44.9\nCW-03,13.1,46.0\n"),
            "resources.json": "{status: ok}",
            "MOP.md": self.GOOD["MOP.md"],
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("flush_plan.csv", joined)
        self.assertIn("TBD", joined)
        self.assertIn("not valid JSON", joined)

    def test_csv_needs_two_data_rows_and_markdown_needs_body(self):
        result = self._check({
            "flush_plan.csv": "station,flow_m3_per_h\nCW-01,12.5\n",
            "MOP.md": "# MOP\n\nshort",
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("at least 2 data rows", joined)
        self.assertIn("too short", joined)

    # P0-3: the P0-2 smoke zip passed with header + two rows of `--` and an empty resources.json.
    def test_unfilled_template_csv_and_empty_json_are_rejected(self):
        result = self._check({
            "flush_plan.csv": ("circuit_id,stage,skid_id,flow_gpm,reynolds,duration_h\n"
                               "--,--,--,--,--,--\n--,--,--,--,--,--\n"),
            "resources.json": ('{"skid_assignment": {}, "water_profile": {}, "discharge_profile": {}, '
                               '"power_check": {}, "chemical_orders": [], "cost": {"total_usd": 0}}'),
            "MOP.md": self.GOOD["MOP.md"],
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("unfilled template", joined)
        self.assertIn("data row 2 has only", joined)
        self.assertIn("no computed values", joined)
        self.assertIn("empty objects/lists: 5", joined)

    def test_template_with_empty_json_objects_is_rejected_even_with_one_number(self):
        result = self._check({
            "resources.json": ('{"skid_assignment": {}, "water_profile": {}, "chemical_orders": [], '
                               '"cost": {"total_usd": 0, "contingency_usd": 0.0}}'),
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("no computed values", joined)

    def test_unused_cells_with_dashes_but_computed_numbers_pass(self):
        result = self._check({
            "flush_plan.csv": ("circuit_id,stage,skid_id,flow_gpm,duration_h\n"
                               "C1,FLUSH,S1,120.5,3.5\n"
                               "C1,HOLD,--,--,2.0\n"
                               "C2,FLUSH,S2,118.0,3.2\n"),
            "resources.json": ('{"skid_assignment": {"C1": "S1", "C2": "S2"}, '
                               '"cost": {"total_usd": 12400.5, "contingency": 0}}'),
        })
        joined = " | ".join(result["invalid"])
        self.assertNotIn("unfilled template", joined)
        self.assertNotIn("numeric column", joined)
        self.assertNotIn("no computed values", joined)

    def test_numeric_column_with_only_dashes_is_rejected(self):
        result = self._check({
            "flush_plan.csv": ("circuit_id,stage,flow_gpm,duration_h\n"
                               "C1,FLUSH,--,3.5\n"
                               "C2,FLUSH,--,3.2\n"),
        })
        joined = " | ".join(result["invalid"])
        self.assertIn("numeric column 'flow_gpm' has no computed values", joined)

    def test_zip_passed_prompt_says_only_computed_values_count(self):
        import harness

        text = harness._zip_passed_prompt(7)
        self.assertIn("Only values you actually computed", text)
        self.assertIn("unfilled template", text)
        self.assertIn("scores zero", text)
        self.assertIn("7 model calls", text)
        fix = harness._zip_fix_prompt(["flush_plan.csv: unfilled template"], 4)
        self.assertIn("Replace every `--`/blank skeleton row", fix)
        # P0-6 (3석 R1 수렴): 거절 후 전체 재작성 대형 heredoc 금지 · 거절된 파일만 짧게 패치
        self.assertIn("do NOT rewrite all the files in one large exec heredoc", fix)
        self.assertIn("Fix ONLY the files named", fix)
        self.assertIn("under ~15 lines", fix)
        # P0-8: register 문구는 zip check 의 hard-row 표를 가리키도록 축약(짧은 프롬프트)
        self.assertIn("add the hard rows listed above", fix)
        self.assertIn("hard requirement missing", fix)
        self.assertIn("pandas is NOT installed", fix)

    # P0-7: [Circuit ID] 같은 대괄호 템플릿 자리표시자는 지금까지 md 게이트를 통과했다(P0-6a MOP).
    def test_bracket_placeholder_in_markdown_is_rejected(self):
        mop = ("# Method of Procedure\n\n"
               "The flushing contractor shall flush every circuit in sequence.\n"
               "- [Circuit ID]: Governing constraint [Governing Constraint], margin [Margin].\n"
               "- Record the readings and sign the turnover sheet for each circuit.\n")
        result = self._check({"MOP.md": mop})
        joined = " | ".join(result["invalid"])
        self.assertIn("unfilled template placeholder", joined)
        self.assertIn("[Circuit ID]", joined)

    def test_markdown_link_is_not_a_bracket_placeholder(self):
        mop = ("# Method of Procedure\n\n"
               "The flushing contractor shall flush every circuit in sequence per the spec.\n"
               "See [the basis note](notes/basis.md) for the governing constraint and margin.\n"
               "Record the readings and sign the turnover sheet for each circuit.\n")
        self.assertEqual(self._check({"MOP.md": mop})["invalid"], [])

    def test_zip_passed_prompt_adds_register_nudge_when_few_rows(self):
        import harness

        text = harness._zip_passed_prompt(5, {"rows": 3, "documents": ["SW-01", "23 25 16"]})
        self.assertIn("only 3 row(s)", text)
        self.assertIn("hard requirement", text)
        self.assertIn("SW-01", text)
        self.assertIn("5 model calls", text)
        full = harness._zip_passed_prompt(5, {"rows": 15, "documents": ["SW-01"]})
        self.assertNotIn("constraint_register.csv has only", full)
        self.assertNotIn("Your constraint_register.csv", harness._zip_passed_prompt(5))
        self.assertEqual(harness._register_info_from_state(
            {"report": {"sub.zip": {"register_info": {"rows": 3, "documents": ["SW-01"]}}}}),
            {"rows": 3, "documents": ["SW-01"]})
        self.assertIsNone(harness._register_info_from_state({"report": {}}))


class ContextCapAndGateTest(unittest.IsolatedAsyncioTestCase):
    """P0-4: the P0-3 smoke spent +5,130 input tokens on one exec result at call 11 and reached
    32,136/32,768 input tokens at call 20 (output cut at 629). The write gate opened at call 12
    and only 4 of the 7 zip members were written before the context ran out."""

    def test_tool_result_cap_is_4500_chars(self):
        self.assertEqual(MAX_TOOL_RESULT_CHARS, 4_500)

    async def test_long_exec_output_keeps_head_and_tail_within_the_cap(self):
        session = FakeSession("Inspect the logs.")
        long_output = "HEAD-MARKER-" + "h" * 80 + "x" * (MAX_TOOL_RESULT_CHARS * 3) + "t" * 80 + "-TAIL-MARKER"

        async def noisy_exec(command, timeout_sec=120):
            return {"exit_code": 0, "output": long_output, "truncated": False, "timed_out": False}

        session.exec = noisy_exec
        model = ScriptedModel([
            Reply(tool_calls=[ToolCall(id="call_1", name="exec", arguments=json.dumps({"command": "cat big.log"}))]),
            Reply(content="Done."),
        ])
        await solve(session, model)
        tool_message = [m for m in model.calls[-1] if m.get("role") == "tool"][0]["content"]
        self.assertLessEqual(len(tool_message), MAX_TOOL_RESULT_CHARS)
        self.assertIn("output_truncated", tool_message)
        self.assertIn("HEAD-MARKER-", tool_message)
        self.assertIn("-TAIL-MARKER", tool_message)
        self.assertIn("Print only the rows/columns", tool_message)
        self.assertIn("short summary", tool_message)

    async def test_long_read_file_is_capped_and_says_how_to_read_a_part(self):
        session = FakeSession("Read the manual.")
        session.files["/app/manual.md"] = "START-MARK " + "y" * (MAX_TOOL_RESULT_CHARS * 4) + " END-MARK"
        model = ScriptedModel([
            Reply(tool_calls=[ToolCall(id="r1", name="read_file", arguments=json.dumps({"path": "/app/manual.md"}))]),
            Reply(content="Done."),
        ])
        await solve(session, model)
        tool_message = [m for m in model.calls[-1] if m.get("role") == "tool"][0]["content"]
        self.assertLessEqual(len(tool_message), MAX_TOOL_RESULT_CHARS)
        self.assertIn("output_truncated", tool_message)
        self.assertIn("START-MARK", tool_message)
        self.assertIn("END-MARK", tool_message)
        self.assertIn("grep -n", tool_message)
        self.assertIn("short summary", tool_message)

    def test_to_json_truncates_above_the_cap_and_keeps_both_ends(self):
        from ple_agent.tools import to_json

        text = to_json({"ok": True, "output": "A" * 3000 + "B" * 3000, "note": "END-NOTE"})
        self.assertLessEqual(len(text), MAX_TOOL_RESULT_CHARS + 100)
        self.assertTrue(text.startswith('{"ok": true'))
        self.assertIn("END-NOTE", text)
        self.assertIn("json truncated", text)

    def test_write_gate_turns_on_at_call_8_by_default(self):
        import os
        import time
        import harness

        if "PLE_WRITE_GATE_CALL" in os.environ:
            self.skipTest("PLE_WRITE_GATE_CALL set in the environment")
        self.assertEqual(harness.WRITE_GATE_CALL, 8)
        parsed = {"deliverables": ["/app/report.md"]}
        session = FakeSession("Write the report to /app/report.md.")
        old_sec = harness.WRITE_GATE_SEC
        harness.WRITE_GATE_SEC = 0
        try:
            self.assertFalse(harness._write_gate_active(parsed, session, 7, time.monotonic()))
            self.assertTrue(harness._write_gate_active(parsed, session, 8, time.monotonic()))
        finally:
            harness.WRITE_GATE_SEC = old_sec

    def test_gate_prompt_asks_for_the_schema_first_and_exact_unit_ids(self):
        import harness
        from ple_agent.parse import parse_input

        instruction = "Write the final report to /app/report.md."
        parsed = parse_input(instruction)
        session = FakeSession(instruction)
        missing_prompt = harness._gate_prompt(parsed, session, 8)
        self.assertIn("STOP EXPLORING", missing_prompt)
        self.assertIn("CSV header row", missing_prompt)
        self.assertIn("then fill in the values", missing_prompt)
        self.assertIn("FS-1200-A", missing_prompt)
        self.assertIn("exactly as written in the task documents", missing_prompt)

        zip_instruction = "Write the archive to /app/output/submission.zip."
        zip_parsed = parse_input(zip_instruction)
        self.assertIn("/app/output/submission.zip", zip_parsed["deliverables"])
        zip_session = FakeSession(zip_instruction)
        zip_session.written.append("/app/output/submission.zip")
        zip_session._zip_state = {"checked": True, "problems": ["flush_plan.csv missing"], "report": {}}
        zip_prompt = harness._gate_prompt(zip_parsed, zip_session, 8)
        self.assertIn("submission archive is still incomplete", zip_prompt)
        self.assertIn("then fill in the values", zip_prompt)
        self.assertIn("FS-1200-A", zip_prompt)


class CrossFileConsistencyTest(unittest.IsolatedAsyncioTestCase):
    """P0-5a: the P0-4 smoke zip passed the format check while its schedule.csv had activity rows
    only for HYDRO (stage INITIAL_FLUSH rows missing → verifier H20 NO) and its constraint_register
    cited a made-up document (SPEC, CL.3.9). The zip check now compares the stage tokens of the
    plan table with the schedule table and checks the register's document citations against the
    task's own document files — general rules, no stage or task names hardcoded."""

    PLAN = (
        "circuit_id,stage,skid_id,skids_parallel,flow_gpm,duration_h,circuit_volume_gal\n"
        "C1,HYDRO,NONE,0,,10,28974.74\n"
        "C1,INITIAL_FLUSH,FS-600,1,50,5,28974.74\n"
        "C2,HYDRO,NONE,0,,10,4955.62\n"
        "C2,INITIAL_FLUSH,FS-600,1,50,5,4955.62\n"
    )
    SCHED_HYDRO_ONLY = (
        "activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
        "ACT-0,C1,HYDRO,,0,10,NONE,CREW-1,0\n"
        "ACT-1,C2,HYDRO,,0,10,NONE,CREW-1,0\n"
    )
    # P0-8: the crew must not be double-booked (C1 and C2 HYDRO at once was caught as an overlap)
    SCHED_FULL = (
        "activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
        "ACT-0,C1,HYDRO,,0,10,NONE,CREW-1,0\n"
        "ACT-1,C2,HYDRO,,10,20,NONE,CREW-2,0\n"
        "ACT-2,C1,INITIAL_FLUSH,ACT-0,10,15,FS-600,CREW-1,28974.74\n"
        "ACT-3,C2,INITIAL_FLUSH,ACT-1,20,25,FS-600,CREW-2,4955.62\n"
    )
    REGISTER = (
        "id,document,clause,requirement,value,items_bound\n"
        "1,23 25 16,3.9.1,Conductivity limit,50,Rinse\n"
        "2,23 25 16,3.9.2,pH range,8.5-9.5,Passivation\n"
        "3,M-601,Table 2,Flush velocity minimum,1.5,Flush\n"
    )
    DOCS = ("23_25_16_PCW_Cleaning_Flushing_and_Passivation_Rev3.docx",
            "M-601_PCW_Pipe_Schedule_RevC.xlsx")
    # P0-16: the task documents the hard-row guide cites (its entries are kept only for a task whose
    # documents they match; see P16WorkbookRegisterTest).
    HARD_DOCS = ("UFC_3-230-13_Industrial_Water_Treatment_Operation_and_Maintenance_2023.pdf",
                 "DOE-HDBK-1012-3-92_Fluid_Flow_Volume_3.pdf",
                 "40_CFR_403_General_Pretreatment_Regulations_2024.pdf",
                 "SW-01_Construction_Water_Availability_Memo.docx",
                 "SW-03_Sanitary_Sewer_Discharge_Authorization.pdf",
                 "23_21_16_Hydronic_Piping_excerpt_Rev3.docx",
                 "VD-05_Temporary_Strainer_and_Hose_Data.pdf",
                 "CX-01_Turnover_Milestones_RevB.xlsx")

    def _check(self, files: dict, docs=DOCS):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            docs_dir = os.path.join(td, "specs")
            os.makedirs(docs_dir)
            for name in docs:
                with open(os.path.join(docs_dir, name), "wb") as fh:
                    fh.write(b"doc")
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_plan_stage_missing_from_schedule_is_rejected(self):
        result = self._check({"flush_plan.csv": self.PLAN, "schedule.csv": self.SCHED_HYDRO_ONLY})
        joined = " | ".join(result["invalid"])
        self.assertIn("schedule.csv: missing stage INITIAL_FLUSH rows", joined)
        self.assertIn("C1, C2", joined)
        self.assertIn("APPEND a schedule.csv row per circuit", joined)
        self.assertNotIn("drop the stage", joined)
        self.assertNotIn("stage HYDRO", joined)

    def test_plan_stages_covered_by_schedule_pass(self):
        result = self._check({"flush_plan.csv": self.PLAN, "schedule.csv": self.SCHED_FULL})
        self.assertEqual(result["invalid"], [])

    def test_register_with_unmatched_document_and_two_rows_is_rejected(self):
        register = ("id,document,clause,requirement,value,items_bound\n"
                    "1,SPEC,CL.3.9,Conductivity limit,50,Rinse\n"
                    "2,SPEC,CL.3.9,pH range,8.5-9.5,Passivation\n")
        result = self._check({"constraint_register.csv": register})
        joined = " | ".join(result["invalid"])
        self.assertIn("only 2 requirement row(s)", joined)
        self.assertIn("matches no task document file", joined)
        self.assertIn("SPEC", joined)

    def test_register_citing_a_superseded_document_is_rejected(self):
        docs = self.DOCS + ("M-PID-103_Pcw_Cdu_Distribution_RevA_SUPERSEDED.dxf",
                            "M-PID-103_Pcw_Cdu_Distribution_RevC.dxf")
        register = (self.REGISTER.replace("3,M-601,Table 2", "3,M-PID-103 RevA,Table 2"))
        result = self._check({"constraint_register.csv": register}, docs=docs)
        joined = " | ".join(result["invalid"])
        self.assertIn("superseded/cancelled", joined)
        self.assertIn("M-PID-103 RevA", joined)

    def test_register_with_real_document_clauses_passes(self):
        result = self._check({"constraint_register.csv": self.REGISTER})
        self.assertEqual(result["invalid"], [])
        info = result.get("register_info") or {}
        self.assertEqual(info.get("rows"), 3)
        self.assertEqual(info.get("documents"), ["23 25 16", "M-601"])

    # P0-8a 사고: 6열 헤더(id,...) 아래에 모델이 id 없이 5열 행을 써서 document 열이 밀렸다.
    def test_register_rows_missing_the_id_column_are_reported_as_shifted(self):
        register = ("id,document,clause,requirement,value,items_bound\n"
                    "1,23 25 16,3.9.1,Conductivity limit,50,Rinse\n"
                    "23 25 16,cl. 3.9,Rinse conductivity limit,50,Rinse\n"
                    "M-601,Table 2,Flush velocity minimum,3.28,Flush\n")
        result = self._check({"constraint_register.csv": register})
        joined = " | ".join(result["invalid"])
        self.assertIn("are shifted", joined)
        self.assertIn("id,document,clause,requirement,value,items_bound", joined)
        self.assertIn("put the id first", joined)

    # P0-8: register 거절 도움말이 누락 hard 11행 압축표(문서|조항|요구|값)로 교체됐다.
    def test_register_problem_lists_hard_rows_compactly(self):
        register = ("id,document,clause,requirement,value,items_bound\n"
                    "1,SPEC,CL.3.9,Conductivity limit,50,Rinse\n"
                    "2,SPEC,CL.3.9,pH range,8.5-9.5,Passivation\n")
        result = self._check({"constraint_register.csv": register}, docs=self.DOCS + self.HARD_DOCS)
        joined = " | ".join(result["invalid"])
        self.assertIn("hard requirement missing", joined)
        self.assertIn("document | clause | requirement | value", joined)
        for frag in ("5-3.7", "3.28 ft/s", "3500", "800 ppm", "10-1.1", "100-125 ppm",
                     "Table 5-15", "14-21 days", "5-7.3.2.2(e)", "40 CFR 403", "403.5(b)(2)",
                     "SW-03", "SW-01", "62000 + 30000", "23 21 16", "VD-05", "CX-01", "TM-4", "day 47"):
            self.assertIn(frag, joined)
        self.assertNotIn("Current document codes:", joined)  # P0-8: 코드 목록은 hard-row 표로 대체
        self.assertLess(len(joined), 2000)

    def test_gate_prompt_keeps_the_p0_6_wording(self):
        """P0-7b: a register hint in the call-8 gate prompt changed the greedy trajectory (P0-7 smoke
        0.0). The gate prompt must stay as in P0-6; register guidance lives in the zip prompts."""
        import harness
        from ple_agent.parse import parse_input

        instruction = "Write the final report to /app/report.md."
        parsed = parse_input(instruction)
        prompt = harness._gate_prompt(parsed, FakeSession(instruction), 8)
        self.assertIn("FS-1200-A", prompt)
        self.assertNotIn("constraint_register.csv", prompt)

    async def test_low_context_guard_shrinks_the_cap_and_guides_short_patches(self):
        """P0-5b: the P0-4 smoke cut calls 18-20 because remaining context (2,825 → 2,591) was
        smaller than the 2,800-token output cap. Near the window end the next call's cap must be
        min(cap, window - predicted - 800) with a 512 floor, plus short-patch guidance."""
        import harness
        from ple_agent.model import guarded_output_cap

        session = FakeSession("Compute the load and write it to /app/out.txt.")
        seen = []

        class GuardModel(ScriptedModel):
            async def chat(self, messages, tools=None, **kwargs):
                seen.append(kwargs)
                return await super().chat(messages, tools, **kwargs)

        model = GuardModel([
            Reply(tool_calls=[write_call("/app/out.txt", "222.4 N")], finish_reason="tool_calls",
                  input_tokens=29_900, output_tokens=500),
            Reply(content="Wrote /app/out.txt."),
        ])
        final = await solve(session, model)
        self.assertIn("Files written: /app/out.txt", final)
        self.assertIsNone(seen[0].get("max_output_tokens"))
        from ple_agent.model import next_input_estimate
        self.assertEqual(seen[1].get("max_output_tokens"),
                         guarded_output_cap(next_input_estimate(29_900, 500)))
        second_messages = " ".join(str(m.get("content", "")) for m in model.calls[1])
        self.assertIn("CONTEXT IS NEARLY FULL", second_messages)
        self.assertIn("write_file", second_messages)
        self.assertTrue(any("low context guard" in entry for entry in session.logs))

    async def test_blocked_tool_call_output_is_not_counted_in_the_next_input_estimate(self):
        """P0-6 (페이블 R1): a truncated tool call is not appended to the conversation (only a short
        note is), so summing its 2,800 output tokens gave ensure 2 a 512 cap when 2,640 fit."""
        import harness
        from ple_agent.model import guarded_output_cap, next_input_estimate

        session = FakeSession("Compute the load and write it to /app/out.txt.")
        seen = []

        class GuardModel(ScriptedModel):
            async def chat(self, messages, tools=None, **kwargs):
                seen.append(kwargs)
                return await super().chat(messages, tools, **kwargs)

        model = GuardModel([
            Reply(tool_calls=[write_call("/app/out.txt", "222.4 N")], finish_reason="length",
                  input_tokens=28_771, output_tokens=2_800),
            Reply(tool_calls=[write_call("/app/out.txt", "222.4 N")], finish_reason="tool_calls",
                  input_tokens=29_371, output_tokens=60),
            Reply(content="Wrote /app/out.txt."),
        ])
        await solve(session, model)
        expected = guarded_output_cap(next_input_estimate(28_771, 2_800, output_appended=False))
        counted = guarded_output_cap(next_input_estimate(28_771, 2_800, output_appended=True))
        self.assertNotEqual(expected, 512)
        self.assertGreater(expected, counted)
        self.assertEqual(seen[1].get("max_output_tokens"), expected)

    def test_guard_cap_floor_is_512(self):
        from ple_agent.model import guarded_output_cap

        self.assertEqual(guarded_output_cap(27_999, base_cap=2800), 2800)
        self.assertEqual(guarded_output_cap(28_000, base_cap=2800), 2800)
        self.assertEqual(guarded_output_cap(29_000, base_cap=2800), 2800)  # room 2,968 > cap
        self.assertEqual(guarded_output_cap(29_359, base_cap=2800), 32768 - 29359 - 800)
        self.assertEqual(guarded_output_cap(31_500, base_cap=2800), 512)
        self.assertEqual(guarded_output_cap(40_000, base_cap=2800), 512)

    def test_context_relief_shortens_only_older_tool_results(self):
        import harness

        big = "x" * 3000
        messages = [{"role": "system", "content": "sys"}]
        for i in range(6):
            messages.append({"role": "assistant", "content": "", "tool_calls": []})
            messages.append({"role": "tool", "tool_call_id": "c%d" % i, "content": big})
        freed = harness._relieve_context(messages)
        self.assertGreater(freed, 0)
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(len(tools[-1]["content"]), 3000)      # recent results stay intact
        self.assertEqual(len(tools[-4]["content"]), 3000)
        self.assertLess(len(tools[0]["content"]), 1200)       # old results are shortened
        self.assertIn("re-run the command", tools[0]["content"])
        self.assertEqual(tools[0]["content"][:500], "x" * 500)  # head kept
        self.assertEqual(len(messages[0]["content"]), 3)        # non-tool messages untouched
        # small tool results are left alone
        small = [{"role": "tool", "content": "y" * 200}]
        self.assertEqual(harness._relieve_context(small), 0)


class P08ScheduleGateTest(unittest.TestCase):
    """P0-8: the zip check now reads the rented unit ids, delivery hours, crew limit and daily
    water limit from the task's own .docx/.txt documents (dynamic extraction, no hardcoded ids) and
    rejects a schedule that double-books a crew or unit, uses a model name / NONE as a unit id on a
    pumped stage, books a unit before delivery, exceeds the crew limit, or draws more water in a
    calendar day than the memo allows.  HYDRO/HOLD rows keep their NONE skid_id (not pumped)."""

    SW01 = ("SW-01 - CONSTRUCTION WATER AVAILABILITY MEMORANDUM\n"
            "The site construction water meter is limited by the utility agreement to 62,000 gallons in any calendar day, for all trades.\n"
            "Additional potable water may be trucked in, up to 30,000 gallons in any calendar day, at $19.80 per 1,000 gallons delivered.\n"
            "THE LIMIT ON A DAY'S DRAW. The most water this scope may draw in any one calendar day is 92,000 gallons - the 62,000 gallon metered allocation PLUS the 30,000 gallon trucked entitlement.\n"
            "Three flush skids are AVAILABLE to this scope: two FS-600 units (FS-600-A, FS-600-B) and one FS-1200 unit (FS-1200-A). No further units are available, and no unit may serve two circuits at the same time.\n"
            "Commissioning crews are engaged by the shift, of 12 hours. No more than 2 crews may be on the works at once.")
    SI05 = ("SI-05 - SITE INSTRUCTION: FLUSH SKID DELIVERY\n"
            "FS-1200-A will be delivered to the yard pad at hour 48 from mobilisation (the start of project day 2) and is not available to the works before then.\n"
            "FS-600-A and FS-600-B are delivered at mobilisation as planned.")

    PLAN = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
            "C1,HYDRO,NONE,0,,0\n"
            "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n"
            "C2,HYDRO,NONE,0,,0\n"
            "C2,INITIAL_FLUSH,FS-600-B,1,50,30000\n")
    SCHED = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
             "ACT-0,C1,HYDRO,0,10,NONE,CREW-1,0\n"
             "ACT-1,C2,HYDRO,10,20,NONE,CREW-2,0\n"
             "ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1,30000\n"
             "ACT-3,C2,INITIAL_FLUSH,20,30,FS-600-B,CREW-2,30000\n")

    @staticmethod
    def _docx_bytes(text: str) -> bytes:
        import io
        import zipfile
        body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % ln
                       for ln in text.splitlines())
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + body + '</w:body></w:document>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", xml)
        return buf.getvalue()

    def _check(self, files: dict, docs: dict | None = None):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        if docs is None:
            docs = {"SW-01_Construction_Water_Availability_Memo.docx": self.SW01,
                    "SI-05_Site_Instruction_Flush_Skid_Delivery.docx": self.SI05}
        with tempfile.TemporaryDirectory() as td:
            site = os.path.join(td, "site")
            os.makedirs(site)
            for name, text in docs.items():
                with open(os.path.join(site, name), "wb") as fh:
                    fh.write(self._docx_bytes(text))
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_good_schedule_with_rented_units_passes(self):
        result = self._check({"flush_plan.csv": self.PLAN, "schedule.csv": self.SCHED})
        self.assertEqual(result["invalid"], [])

    def test_model_name_and_none_skid_ids_on_pumped_rows_are_rejected(self):
        plan = self.PLAN.replace("FS-600-A,1", "FS-600,1")
        sched = self.SCHED.replace("ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A",
                                   "ACT-2,C1,INITIAL_FLUSH,10,20,NONE")
        result = self._check({"flush_plan.csv": plan, "schedule.csv": sched})
        joined = " | ".join(result["invalid"])
        self.assertIn("flush_plan.csv: pumped-stage skid_id must be a rented unit", joined)
        self.assertIn("C1/INITIAL_FLUSH=FS-600", joined)
        self.assertIn("schedule.csv: pumped-stage skid_id must be a rented unit named in the documents", joined)
        self.assertIn("C1/INITIAL_FLUSH=NONE", joined)
        self.assertNotIn("C1/HYDRO=NONE", joined)   # HYDRO/HOLD rows may carry NONE
        self.assertIn("FS-1200-A, FS-600-A, FS-600-B", joined)  # ids come from the docs themselves

    def test_crew_overlap_is_rejected_but_back_to_back_is_not(self):
        sched = self.SCHED.replace("ACT-3,C2,INITIAL_FLUSH,20,30,FS-600-B,CREW-2",
                                   "ACT-3,C2,INITIAL_FLUSH,15,25,FS-600-B,CREW-1")
        joined = " | ".join(self._check({"flush_plan.csv": self.PLAN, "schedule.csv": sched})["invalid"])
        self.assertIn("crew CREW1 is double-booked", joined)
        self.assertIn("C1/INITIAL_FLUSH [10-20 h] and C2/INITIAL_FLUSH [15-25 h]", joined)
        self.assertIn("5.00 h overlap", joined)
        # [0-10] then [10-20] for the same crew is half-open, not an overlap
        sched2 = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
                  "ACT-0,C1,HYDRO,0,10,NONE,CREW-1,0\n"
                  "ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1,30000\n")
        plan2 = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
                 "C1,HYDRO,NONE,0,,0\n"
                 "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n")
        joined2 = " | ".join(self._check({"flush_plan.csv": plan2, "schedule.csv": sched2})["invalid"])
        self.assertNotIn("double-booked", joined2)

    def test_same_circuit_stage_split_activities_are_merged(self):
        sched = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
                 "ACT-0,C1,HYDRO,0,5,NONE,CREW-1,0\n"
                 "ACT-1,C1,HYDRO,5,10,NONE,CREW-1,0\n"
                 "ACT-2,C1,INITIAL_FLUSH,10,15,FS-600-A,CREW-1,15000\n"
                 "ACT-3,C1,INITIAL_FLUSH,15,20,FS-600-A,CREW-1,15000\n")
        plan = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
                "C1,HYDRO,NONE,0,,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertNotIn("double-booked", joined)

    def test_daily_water_limit_extracted_from_memo_is_enforced(self):
        plan = self.PLAN.replace("C1,INITIAL_FLUSH,FS-600-A,1,50,30000", "C1,INITIAL_FLUSH,FS-600-A,1,50,50000")
        plan = plan.replace("C2,INITIAL_FLUSH,FS-600-B,1,50,30000", "C2,INITIAL_FLUSH,FS-600-B,1,50,50000")
        sched = self.SCHED.replace("ACT-3,C2,INITIAL_FLUSH,20,30", "ACT-3,C2,INITIAL_FLUSH,10,20")
        sched = sched.replace("ACT-1,C2,HYDRO,10,20,NONE,CREW-2", "ACT-1,C2,HYDRO,0,10,NONE,CREW-2")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("day 0 draws 100,000 gal against the 92,000 gal/day limit", joined)
        self.assertIn("spread it over more days", joined)

    def test_unit_cannot_be_booked_before_its_delivery_hour(self):
        sched = self.SCHED.replace("ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1",
                                   "ACT-2,C1,INITIAL_FLUSH,10,20,FS-1200-A,CREW-1")
        plan = self.PLAN.replace("C1,INITIAL_FLUSH,FS-600-A,1", "C1,INITIAL_FLUSH,FS-1200-A,1")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("FS-1200-A booked for C1/INITIAL_FLUSH from 10 h but delivered at hour 48", joined)

    def test_crew_limit_extracted_from_memo_is_enforced(self):
        sched = self.SCHED.replace("CREW-2", "CREW-2")
        sched = sched.replace("ACT-1,C2,HYDRO,10,20,NONE,CREW-2", "ACT-1,C2,HYDRO,10,20,NONE,CREW-3")
        joined = " | ".join(self._check({"flush_plan.csv": self.PLAN, "schedule.csv": sched})["invalid"])
        self.assertIn("3 crew ids", joined)
        self.assertIn("exceed the 2 crews the documents allow", joined)

    def test_without_documents_dynamic_checks_are_skipped(self):
        plan = self.PLAN.replace("FS-600-A,1", "FS-600,1")
        sched = self.SCHED.replace("ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A",
                                   "ACT-2,C1,INITIAL_FLUSH,10,20,NONE")
        result = self._check({"flush_plan.csv": plan, "schedule.csv": sched}, docs={})
        self.assertEqual(result["invalid"], [])

    def test_a_table_that_lost_circuits_in_a_truncated_rewrite_is_rejected(self):
        """P0-8c: a cut-off exec rewrote flush_plan.csv with only C1,C2 (604 B) → grader P=0 for
        C3..C8 (valid 0.0). The cross-table circuit set must be flagged."""
        plan = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n")
        sched = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"
                 "ACT-2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1,30000\n"
                 "ACT-3,C2,INITIAL_FLUSH,20,30,FS-600-B,CREW-2,30000\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("flush_plan.csv: lists only C1", joined)
        self.assertIn("restore the missing circuit rows", joined)
        self.assertIn("keep the full member", joined)

class P09HydroGateTest(unittest.TestCase):
    """P0-9: HYDRO performed / not performed. The zip check reads the hydrostatic test record (CX-02
    csv: chart_record, result) and checks the cited chart file is filed (01 91 13 cl.1.3): a PASS with
    its chart on file is accepted and must not carry a positive HYDRO span (a retest breaks H12/H18);
    a circuit without an accepted record must carry a real HYDRO (test pressure and hold read from the
    23 21 16 spec paragraph, discharge route to sewer/haul, activity finishing before CHEM_CLEAN)."""

    SPEC = ("SECTION 23 21 16 - HYDRONIC PIPING\n"
            "3.3 HYDROSTATIC TESTING\n"
            "Test each circuit hydrostatically at 1.5 times the system operating pressure of 85 psig, "
            "and in no case less than 125 psig, held for not less than 120 minutes with no loss of pressure "
            "and no visible leakage.\n"
            "Circuits recorded as tested and accepted in CX-02 shall not be retested; any circuit not so "
            "recorded shall be tested before chemical cleaning begins.")
    CX02 = ("circuit_tie_in,test_date,test_medium,test_pressure_psig,hold_minutes,result,witness,chart_record\n"
            "TI-C1-01 / TI-C1-02,2026-06-22,water,127.5,120,PASS,\"R. Aldana, CxA\",TR-0412\n"
            "TI-C2-01 / TI-C2-02,2026-06-23,water,127.5,120,PASS,\"R. Aldana, CxA\",TR-0413\n")
    HDR = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,duration_h,discharge_route,test_pressure_psig\n")
    SHDR = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n")

    @staticmethod
    def _docx_bytes(text: str) -> bytes:
        import io
        import zipfile
        body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % ln for ln in text.splitlines())
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + body + '</w:body></w:document>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", xml)
        return buf.getvalue()

    def _check(self, files: dict, charts=("TR-0412_Hydrostatic_Pressure_Chart.pdf",), cx02=None, spec=True):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            comm = os.path.join(td, "commissioning")
            spec_dir = os.path.join(td, "specs")
            os.makedirs(comm)
            os.makedirs(spec_dir)
            if spec:
                with open(os.path.join(spec_dir, "23_21_16_Hydronic_Piping_Rev3.docx"), "wb") as fh:
                    fh.write(self._docx_bytes(self.SPEC))
            with open(os.path.join(comm, "CX-02_Hydrostatic_Test_Record_partial.csv"), "w",
                      encoding="utf-8") as fh:
                fh.write(self.CX02 if cx02 is None else cx02)
            for cname in charts:
                with open(os.path.join(comm, cname), "wb") as fh:
                    fh.write(b"%PDF-1.3\n%%EOF")
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_accepted_circuit_scheduled_for_hydro_is_rejected(self):
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,10,SEWER,0\n"
                "C2,HYDRO,NONE,0,,2,SEWER,127.5\n"
                "C2,INITIAL_FLUSH,FS-600-B,1,50,10,SEWER,0\n")
        sched = (self.SHDR +
                 "A1,C1,HYDRO,0,10,NONE,CREW-1,0\n"
                 "A2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1,0\n"
                 "A3,C2,HYDRO,20,22,NONE,CREW-2,0\n"
                 "A4,C2,CHEM_CLEAN,22,32,FS-600-B,CREW-2,0\n"
                 "A5,C2,INITIAL_FLUSH,32,42,FS-600-B,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("DELETE schedule.csv HYDRO rows for C1", joined)
        self.assertIn("do NOT rebuild either CSV", joined)
        self.assertNotIn("C2 have no accepted hydrostatic test", joined)

    def test_accepted_hydro_problem_is_a_short_imperative_delete_command(self):
        # P0-11: call 20 rebuilt schedule.csv instead of deleting the four named rows. The message
        # must lead with DELETE <circuit> and stay short enough for a late-context zip prompt.
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,10,SEWER,0\n"
                "C2,HYDRO,NONE,0,,0,NONE,0\n"
                "C2,INITIAL_FLUSH,FS-600-B,1,50,10,SEWER,0\n")
        sched = (self.SHDR +
                 "A1,C1,HYDRO,0,10,NONE,CREW-1,0\n"
                 "A2,C1,INITIAL_FLUSH,10,20,FS-600-A,CREW-1,0\n")
        msgs = [m for m in self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"]
                if "DELETE schedule.csv HYDRO rows" in m]
        self.assertEqual(len(msgs), 1)
        self.assertTrue(msgs[0].startswith("DELETE schedule.csv HYDRO rows for C1"))
        self.assertIn("flush_plan.csv to duration_h=0", msgs[0])
        self.assertLess(len(msgs[0]), 260)

    def test_circuit_without_filed_chart_needs_a_real_test(self):
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,10,SEWER,0\n"
                "C2,HYDRO,NONE,0,,0,NONE,0\n"
                "C2,INITIAL_FLUSH,FS-600-B,1,50,10,SEWER,0\n")
        sched = (self.SHDR +
                 "A1,C1,INITIAL_FLUSH,0,10,FS-600-A,CREW-1,0\n"
                 "A2,C2,INITIAL_FLUSH,10,20,FS-600-B,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("C2 have no accepted hydrostatic test on file", joined)
        self.assertIn("duration >=2 h", joined)
        self.assertIn("test_pressure >=127.5 psig", joined)
        self.assertIn("discharge_route SEWER", joined)
        self.assertNotIn("DELETE schedule.csv HYDRO rows", joined)

    def test_valid_test_and_zero_duration_accepted_rows_pass(self):
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,10,SEWER,0\n"
                "C2,HYDRO,NONE,0,,2,SEWER,127.5\n"
                "C2,INITIAL_FLUSH,FS-600-B,1,50,10,SEWER,0\n")
        sched = (self.SHDR +
                 "A1,C1,INITIAL_FLUSH,0,10,FS-600-A,CREW-1,0\n"
                 "A2,C2,HYDRO,10,12,NONE,CREW-2,0\n"
                 "A3,C2,CHEM_CLEAN,12,22,FS-600-B,CREW-2,0\n"
                 "A4,C2,INITIAL_FLUSH,22,32,FS-600-B,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertNotIn("HYDRO", joined)

    def test_pressure_below_the_spec_regime_is_rejected(self):
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,10,SEWER,0\n"
                "C2,HYDRO,NONE,0,,2,SEWER,100\n"
                "C2,INITIAL_FLUSH,FS-600-B,1,50,10,SEWER,0\n")
        sched = (self.SHDR +
                 "A1,C1,INITIAL_FLUSH,0,10,FS-600-A,CREW-1,0\n"
                 "A2,C2,HYDRO,10,12,NONE,CREW-2,0\n"
                 "A3,C2,CHEM_CLEAN,12,22,FS-600-B,CREW-2,0\n"
                 "A4,C2,INITIAL_FLUSH,22,32,FS-600-B,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("C2 have no accepted hydrostatic test on file", joined)

    def test_without_hydro_spec_in_docs_the_check_is_skipped(self):
        plan = (self.HDR +
                "C1,HYDRO,NONE,0,,0,NONE,0\n"
                "C2,HYDRO,NONE,0,,0,NONE,0\n")
        sched = self.SHDR + "A1,C1,INITIAL_FLUSH,0,10,FS-600-A,CREW-1,0\n"
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched},
                                           spec=False)["invalid"])
        self.assertNotIn("hydrostatic test", joined)
        self.assertNotIn("DELETE schedule.csv HYDRO rows", joined)


class P09PowerGateTest(unittest.TestCase):
    """P0-9b: temporary power per tie-in location, all three tables read from the task documents:
    the xlsx sheet carrying a location column and an available-kW column, the xlsx sheet carrying a
    circuit column and a tie-in location column, and the vendor pdf's 'connected load N kW' matched
    to a rented unit by its model name. Concurrent skid kW at a location must fit the available kW."""

    SW01 = ("SW-01 - CONSTRUCTION WATER AVAILABILITY MEMORANDUM\n"
            "Three flush skids are AVAILABLE to this scope: FS-600-A, FS-600-B and FS-1200-A. "
            "No unit may serve two circuits at the same time.\n")
    HDR = "circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
    SHDR = "activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"

    @staticmethod
    def _docx_bytes(text: str) -> bytes:
        import io
        import zipfile
        body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % ln for ln in text.splitlines())
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + body + '</w:body></w:document>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", xml)
        return buf.getvalue()

    @staticmethod
    def _xlsx_bytes(rows) -> bytes:
        import io
        import zipfile

        def col(n):
            s = ""
            while n > 0:
                n, r = divmod(n - 1, 26)
                s = chr(65 + r) + s
            return s

        sheet = []
        for i, row in enumerate(rows, 1):
            cells = []
            for j, val in enumerate(row):
                ref = col(j + 1) + str(i)
                if isinstance(val, (int, float)):
                    cells.append('<c r="%s"><v>%s</v></c>' % (ref, val))
                else:
                    v = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    cells.append('<c r="%s" t="inlineStr"><is><t>%s</t></is></c>' % (ref, v))
            sheet.append('<row r="%d">%s</row>' % (i, "".join(cells)))
        sx = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<sheetData>' + "".join(sheet) + '</sheetData></worksheet>')
        wb = ('<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
              'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
              '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Type="ws" Target="worksheets/sheet1.xml" Id="rId1"/></Relationships>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("xl/workbook.xml", wb)
            z.writestr("xl/_rels/workbook.xml.rels", rels)
            z.writestr("xl/worksheets/sheet1.xml", sx)
        return buf.getvalue()

    @staticmethod
    def _pdf_bytes(text: str) -> bytes:
        stream = ("BT /F1 9 Tf (%s) Tj ET" % text).encode("latin-1")
        head = b"%%PDF-1.3\n1 0 obj\n<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        return head + stream + b"\nendstream\nendobj\n%%EOF\n"

    def _check(self, files: dict):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "site"))
            os.makedirs(os.path.join(td, "schedules"))
            os.makedirs(os.path.join(td, "vendor_data"))
            with open(os.path.join(td, "site", "SW-01_Memo.docx"), "wb") as fh:
                fh.write(self._docx_bytes(self.SW01))
            with open(os.path.join(td, "site", "SW-04_Power_RevB.xlsx"), "wb") as fh:
                fh.write(self._xlsx_bytes([
                    ["Tie-in Location", "Temporary Panel", "Available kW for Flush Equipment"],
                    ["MER-1", "TP-MER-1", 150],
                    ["ROOF", "TP-ROOF", 45],
                ]))
            with open(os.path.join(td, "schedules", "M-603_Tie-In.xlsx"), "wb") as fh:
                fh.write(self._xlsx_bytes([
                    ["Tag", "Circuit Designation", "Tie-in Location"],
                    ["TI-C1-01", "C1", "MER-1"],
                    ["TI-C7-01", "C7", "ROOF"],
                ]))
            with open(os.path.join(td, "vendor_data", "VD-01_FlushSkid_FS-600.pdf"), "wb") as fh:
                fh.write(self._pdf_bytes("Motor rating, connected load 30 kW at 480 V"))
            with open(os.path.join(td, "vendor_data", "VD-02_FlushSkid_FS-1200.pdf"), "wb") as fh:
                fh.write(self._pdf_bytes("Motor rating, connected load 75 kW at 480 V"))
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_location_over_its_available_kw_is_rejected(self):
        plan = (self.HDR +
                "C7,CHEM_CLEAN,FS-1200-A,1,50,4000\n"
                "C1,CHEM_CLEAN,FS-600-A,1,50,30000\n")
        sched = (self.SHDR +
                 "A1,C7,CHEM_CLEAN,0,10,FS-1200-A,CREW-1,0\n"
                 "A2,C1,CHEM_CLEAN,10,20,FS-600-A,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("ROOF draws 75 kW at 5.0 h (C7/CHEM_CLEAN) against the 45 kW available there", joined)
        self.assertNotIn("MER-1 draws", joined)

    def test_smaller_unit_on_the_same_location_passes(self):
        plan = (self.HDR +
                "C7,CHEM_CLEAN,FS-600-A,1,50,4000\n"
                "C1,CHEM_CLEAN,FS-1200-A,1,50,30000\n")
        sched = (self.SHDR +
                 "A1,C7,CHEM_CLEAN,0,10,FS-600-A,CREW-1,0\n"
                 "A2,C1,CHEM_CLEAN,10,20,FS-1200-A,CREW-2,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertNotIn("draws", joined)

    def test_non_pumped_rows_do_not_count_toward_power(self):
        plan = (self.HDR +
                "C7,HYDRO,NONE,0,,0\n"
                "C7,CHEM_CLEAN,FS-600-A,1,50,4000\n")
        sched = (self.SHDR +
                 "A1,C7,HYDRO,0,10,NONE,CREW-1,0\n"
                 "A2,C7,CHEM_CLEAN,10,20,FS-600-A,CREW-1,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertNotIn("draws", joined)

    def test_over_kw_message_lists_every_offending_stage_at_the_location(self):
        # P0-10: 9b showed only the first over-instant (C7/PASSIVATE at 71 h) and the model fixed
        # that stage alone, leaving the other ROOF stages on FS-1200-A. Every event must be named.
        plan = (self.HDR +
                "C7,CHEM_CLEAN,FS-1200-A,1,50,4000\n"
                "C7,PASSIVATE,FS-1200-A,1,50,4000\n")
        sched = (self.SHDR +
                 "A1,C7,CHEM_CLEAN,0,10,FS-1200-A,CREW-1,0\n"
                 "A2,C7,PASSIVATE,10,20,FS-1200-A,CREW-1,0\n")
        joined = " | ".join(self._check({"flush_plan.csv": plan, "schedule.csv": sched})["invalid"])
        self.assertIn("ROOF draws 75 kW at 5.0 h (C7/CHEM_CLEAN) against the 45 kW available there", joined)
        self.assertIn("every ROOF event over 45 kW", joined)
        self.assertIn("C7/CHEM_CLEAN uses FS-1200-A (75 kW)", joined)
        self.assertIn("C7/PASSIVATE uses FS-1200-A (75 kW)", joined)


class P10DurationGateTest(unittest.TestCase):
    """P0-10: occupied-hours gate (23 25 16 cl.3.10 b). Each stage's scheduled span must cover
    n x V_f / (q x 60) plus the periods read from the documents: cleaning circulation 'circulate
    for 24 hours' (UFC 3-230-13 5-7.3.2.2(b)), post-fill recirculation 'circulate for 30
    minutes' (5-7.3.2.2(d)) and Table 5-14 'Film Formation ... 14-21 days' for a declared HOLD."""

    SPEC = ("SECTION 23 21 16 - HYDRONIC PIPING\n"
            "3.3 HYDROSTATIC TESTING\n"
            "Test each circuit hydrostatically at 1.5 times the system operating pressure of 85 psig, "
            "and in no case less than 125 psig, held for not less than 120 minutes.\n")
    UFC_TEXT = ("(5-7.3.2.2 Pre-operational Cleaning Procedure.) Tj "
                "(b. Dose and circulatfor 24 hours a sufficient amount of a cleaning formula.) Tj "
                "(d. Fill the system with makeup water and circulate for 30 minutes.) Tj "
                "(Table 5-14 Film Formation Polyphosphate 40-60 ppm 6.5-7.9 14-21 days) Tj")
    HDR = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,duration_h,circuit_volume_gal,"
           "system_volume_gal,passes,turnover_method\n")
    SHDR = "activity_id,circuit_id,stage,start_h,finish_h,skid_id,crew_id,water_draw_gal\n"

    @staticmethod
    def _docx_bytes(text: str) -> bytes:
        import io
        import zipfile
        body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % ln for ln in text.splitlines())
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + body + '</w:body></w:document>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", xml)
        return buf.getvalue()

    @staticmethod
    def _big_text_pdf(text: str) -> bytes:
        """A >400 kB PDF with one Flate stream whose Tj strings carry the text (standards shape)."""
        import zlib
        stream = zlib.compress(("BT %s ET" % text).encode("latin-1"))
        pad = b"%" + b" " * 420000 + b"\n"
        return (b"%PDF-1.4\n" + pad + b"1 0 obj\n<< /Length " + str(len(stream)).encode()
                + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n%%EOF\n")

    def _check(self, files: dict, ufc=True, m602=False):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "specs"))
            os.makedirs(os.path.join(td, "standards"))
            with open(os.path.join(td, "specs", "23_21_16_Hydronic_Piping_Rev3.docx"), "wb") as fh:
                fh.write(self._docx_bytes(self.SPEC))
            if m602:
                os.makedirs(os.path.join(td, "schedules"))
                with open(os.path.join(td, "schedules", "M-602_Equipment_Schedule.xlsx"), "wb") as fh:
                    fh.write(P09PowerGateTest._xlsx_bytes([
                        ["Tag", "Description", "Hold-up Volume (gal)", "Isolation and Bypass Provision"],
                        ["PMP-101", "Primary PCW pump set", 2400,
                         "No bypass; component remains in the flushed path"],
                        ["HX-201A", "Plate heat exchanger", 2350,
                         "Full-size temporary bypass spool provided"],
                    ]))
            if ufc:
                with open(os.path.join(td, "standards",
                                       "UFC_3-230-13_Industrial_Water_Treatment_2023.pdf"), "wb") as fh:
                    fh.write(self._big_text_pdf(self.UFC_TEXT))
                with open(os.path.join(td, "standards",
                                       "UFC_3-240-13FN_Industrial_Water_Treatment_2005_CANCELLED.pdf"),
                          "wb") as fh:
                    fh.write(self._big_text_pdf("(circulate for 48 hours) Tj (Film Formation 30-60 days) Tj"))
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def _plan(self, vf1="30000", vf2="6000", hold=False, cl_vol=None):
        rows = [
            "C1,INITIAL_FLUSH,FS-600-A,1,50,8,%s,%s,1,RETAIN_AND_TOP_UP" % (vf1, vf1),
            "C1,CHEM_CLEAN,FS-600-A,1,50,8,%s,%s,1,RETAIN_AND_TOP_UP" % (vf1, vf1),
            "C2,INITIAL_FLUSH,FS-600-B,1,50,8,%s,%s,1,RETAIN_AND_TOP_UP" % (vf2, vf2),
            "C2,CHEM_CLEAN,FS-600-B,1,50,8,%s,%s,1,RETAIN_AND_TOP_UP" % (vf2, vf2),
        ]
        if hold:
            rows.append("C2,HOLD,NONE,0,,8,%s,%s,1,RETAIN_AND_TOP_UP" % (vf2, vf2))
        return self.HDR + "\n".join(rows) + "\n"

    def _sched(self, c1_flush=(0, 16), c1_clean=(16, 40), c2_flush=(40, 48), c2_clean=(48, 72),
               c2_hold=(72, 408)):
        rows = [
            "A1,C1,INITIAL_FLUSH,%g,%g,FS-600-A,CREW-1,0" % c1_flush,
            "A2,C1,CHEM_CLEAN,%g,%g,FS-600-A,CREW-1,0" % c1_clean,
            "A3,C2,INITIAL_FLUSH,%g,%g,FS-600-B,CREW-2,0" % c2_flush,
            "A4,C2,CHEM_CLEAN,%g,%g,FS-600-B,CREW-2,0" % c2_clean,
        ]
        if c2_hold:
            rows.append("A5,C2,HOLD,%g,%g,NONE,CREW-2,0" % c2_hold)
        return self.SHDR + "\n".join(rows) + "\n"

    def test_short_initial_flush_and_clean_span_are_flagged(self):
        short = self._sched(c1_flush=(0, 8), c1_clean=(8, 16), c2_hold=None)
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(), "schedule.csv": short})["invalid"])
        self.assertIn("C1: INITIAL_FLUSH 8.00<10.00 h", joined)
        self.assertIn("CHEM_CLEAN schedule span 8.00 h < the 24.00 h", joined)
        self.assertIn("UFC 3-230-13 5-7.3.2.2(b)", joined)

    def test_spans_that_cover_the_required_occupied_hours_pass(self):
        ok = self._sched(c1_flush=(0, 12), c1_clean=(12, 36), c2_flush=(36, 44), c2_clean=(44, 68),
                         c2_hold=None)
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(), "schedule.csv": ok})["invalid"])
        self.assertNotIn("CHEM_CLEAN schedule span", joined)
        self.assertNotIn("stage spans fall short", joined)

    def test_declared_hold_shorter_than_the_film_period_is_flagged(self):
        s = self._sched(c2_hold=(72, 80))
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(hold=True), "schedule.csv": s})["invalid"])
        self.assertIn("HOLD span 8.00 h < the 336 h film-formation hold", joined)
        self.assertIn("Table 5-14", joined)

    def test_no_hold_row_means_no_hold_requirement(self):
        s = self._sched(c1_flush=(0, 12), c1_clean=(12, 36), c2_flush=(36, 44), c2_clean=(44, 68),
                        c2_hold=None)
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(hold=False), "schedule.csv": s})["invalid"])
        self.assertNotIn("HOLD span", joined)

    def test_one_volume_for_every_circuit_is_flagged(self):
        s = self._sched(c1_flush=(0, 12), c1_clean=(12, 36), c2_flush=(36, 44), c2_clean=(44, 68),
                        c2_hold=None)
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(vf1="30000", vf2="30000"),
                                           "schedule.csv": s})["invalid"])
        self.assertIn("circuit_volume_gal is 30000.00 on every circuit", joined)

    def test_no_bypass_hold_up_is_named_in_the_shortfall_message(self):
        short = self._sched(c1_flush=(0, 8), c1_clean=(8, 16), c2_hold=None)
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(), "schedule.csv": short},
                                           m602=True)["invalid"])
        self.assertIn("M-602: PMP-101 2,400", joined)
        self.assertNotIn("HX-201A", joined)

    def test_zip_check_line_stays_inside_the_tool_result_clip(self):
        # P0-10b: a skeleton archive with many problems produced a 5,229-char PLE_ZIP_CHECK line;
        # the exec tool clips at 4,500 (head + tail) and the parsed check was lost. The printed
        # line must hold at most 8 shortened problems and stay under 4,000 chars.
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness
        rows = ["C%d,INITIAL_FLUSH,FS-600-A,1,50,8,30000,30000,1,RETAIN_AND_TOP_UP" % i
                for i in range(1, 9)]
        files = {"flush_plan.csv": self.HDR + "\n".join(rows) + "\n",
                 "schedule.csv": self.SHDR}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        self.assertLess(len(line), 4000)
        res = json.loads(line.split("=", 1)[1])
        self.assertLessEqual(len(res["invalid"]), 8)
        self.assertGreaterEqual(res["invalid_total"], len(res["invalid"]))

    def test_no_bypass_hold_up_is_added_to_the_declared_flush_volume(self):
        # P0-10c: V_f = pipework + hold-up of components NOT bypassed (23 25 16 3.6): 30,000 + 2,400
        # = 32,400 gal at 50 gpm = 10.80 h; a 10.50 h span passes without the hold-up and fails with it.
        s = self._sched(c1_flush=(0, 10.5), c1_clean=(10.5, 34.5), c2_flush=(34.5, 42.5),
                        c2_clean=(42.5, 66.5), c2_hold=None)
        without = " | ".join(self._check({"flush_plan.csv": self._plan(), "schedule.csv": s})["invalid"])
        self.assertNotIn("C1: INITIAL_FLUSH", without)
        withj = " | ".join(self._check({"flush_plan.csv": self._plan(), "schedule.csv": s},
                                         m602=True)["invalid"])
        self.assertIn("INITIAL_FLUSH 10.50<10.80 h", withj)

    def test_cancelled_standard_is_not_used_for_the_periods(self):
        # the cancelled 2005 UFC says 48 h / 30-60 days; the current edition's 24 h / 14 days must win
        s = self._sched(c1_flush=(0, 12), c1_clean=(12, 36), c2_flush=(36, 44), c2_clean=(44, 68),
                        c2_hold=(72, 408))
        joined = " | ".join(self._check({"flush_plan.csv": self._plan(hold=True), "schedule.csv": s},
                                           ufc=True)["invalid"])
        self.assertNotIn("48.00 h", joined)
        self.assertNotIn("HOLD span", joined)


class P11ContextRegressionTest(unittest.IsolatedAsyncioTestCase):
    """P0-11: 4th smoke (905a389) lost H12/H18 on C4/C8 and H15 on every circuit because call 20
    rebuilt schedule.csv from flush_plan (resurrecting the accepted-HYDRO rows fixed at call 18,
    inventing FS-1200-B and breaking the plan/schedule skid match). The three ensure rounds were
    each cut off (in 30,549 / 31,147 / 31,745 of 32,768 tokens) so no fix ever landed."""

    @staticmethod
    def _zipcheck(files: dict) -> dict:
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_stage_coverage_says_append_and_never_drop_the_stage(self):
        flush = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
                 "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n"
                 "C1,CHEM_CLEAN,FS-600-A,1,50,30000\n")
        sched = ("activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,"
                 "water_draw_gal\n"
                 "A1,C1,INITIAL_FLUSH,,0,8,FS-600-A,CREW1,0\n")
        joined = " | ".join(self._zipcheck({"flush_plan.csv": flush, "schedule.csv": sched})["invalid"])
        self.assertIn("schedule.csv: missing stage CHEM_CLEAN rows for C1", joined)
        self.assertIn("APPEND a schedule.csv row per circuit", joined)
        self.assertIn("do NOT rebuild schedule.csv", joined)
        self.assertNotIn("drop the stage", joined)

    def test_zip_fix_prompt_marks_a_regression_and_forbids_rebuilding_a_csv(self):
        import harness
        plain = harness._zip_fix_prompt(["flush_plan.csv: x"], 20)
        self.assertNotIn("REGRESSION", plain)
        self.assertIn("NEVER rebuild a whole CSV", plain)
        reg = harness._zip_fix_prompt(["flush_plan.csv: x"], 20,
                                      regressed=["DELETE schedule.csv HYDRO rows for C1,C2,C4,C8"])
        self.assertIn("REGRESSION", reg)
        self.assertIn("DELETE schedule.csv HYDRO rows for C1", reg)

    def test_relieve_context_trims_old_tool_results_and_arguments_but_keeps_the_last_calls(self):
        import harness
        messages = [{"role": "system", "content": "sys"}]
        for i in range(6):
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c%d" % i, "type": "function",
                 "function": {"name": "exec", "arguments": json.dumps({"command": "x" * 3000})}}]})
            messages.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "y" * 4000})
        freed = harness._relieve_context(messages, keep_recent=2, min_chars=300, head=200, tail=120,
                                         trim_arguments=True)
        self.assertGreater(freed, 3000)
        calls = [m for m in messages if m.get("role") == "assistant"]
        # the last two calls stay intact; older arguments become a valid JSON note
        for m in calls[-2:]:
            self.assertGreater(len(m["tool_calls"][0]["function"]["arguments"]), 2500)
        self.assertEqual(calls[0]["tool_calls"][0]["function"]["arguments"], harness.CONTEXT_RELIEF_ARG_NOTE)
        self.assertIsInstance(json.loads(calls[0]["tool_calls"][0]["function"]["arguments"]), dict)
        self.assertEqual(calls[0]["tool_calls"][0]["id"], "c0")
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertLess(len(tools[0]["content"]), 500)
        self.assertEqual(len(tools[-1]["content"]), 4000)
        self.assertEqual(len(messages[0]["content"]), 3)

    async def test_ensure_relieves_context_and_sizes_the_output_cap_to_the_window(self):
        import harness as harness_module
        from ple_agent.model import guarded_output_cap

        class RecordingModel(ScriptedModel):
            def __init__(self, script, last_in):
                super().__init__(script)
                self.last_input_tokens = last_in
                self.last_output_tokens = 1330
                self.last_output_appended = True
                self.kwargs = []

            async def chat(self, messages, tools=None, **kwargs):
                self.kwargs.append(kwargs)
                return await super().chat(messages, tools, **kwargs)

        old_calls, old_ensure = harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS
        harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = 3, 2
        try:
            session = FakeSession("Write the report to /app/report.md.")
            big = lambda i: ToolCall(id="c%d" % i, name="exec",
                                     arguments=json.dumps({"command": "x" * 3000}))
            model = RecordingModel([
                Reply(tool_calls=[big(1)], finish_reason="tool_calls"),
                Reply(tool_calls=[big(2)], finish_reason="tool_calls"),
                Reply(tool_calls=[big(3)], finish_reason="tool_calls"),
                Reply(content="Explored only."),
                Reply(tool_calls=[write_call("/app/report.md", "# Report\n")], finish_reason="tool_calls"),
            ], last_in=30000)
            await solve(session, model)
        finally:
            harness_module.MAX_MODEL_CALLS, harness_module.ENSURE_EXTRA_CALLS = old_calls, old_ensure
        relief = [lg for lg in session.logs if "ensure 1 context relief" in lg]
        self.assertTrue(relief, "ensure must relieve context before its first chat")
        freed = int(relief[0].split("freed ~")[1].split(" ")[0])
        self.assertGreater(freed, 500)
        # The ensure call gets an explicit cap computed from the relieved estimate, not the
        # unrelieved 32,430 which would force the 512 floor.
        self.assertGreater(model.kwargs[-1].get("max_output_tokens", 0), 512)
        self.assertLessEqual(model.kwargs[-1]["max_output_tokens"],
                             guarded_output_cap(30000 + 1330 + 600 - freed))

    def test_stage_order_violation_is_flagged_and_sequential_schedule_passes(self):
        flush = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,water_volume_gal\n"
                 "C1,INITIAL_FLUSH,FS-600-A,1,50,30000\n"
                 "C1,CHEM_CLEAN,FS-600-A,1,50,30000\n")
        hdr = ("activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,"
               "water_draw_gal\n")
        overlap = (hdr + "A1,C1,INITIAL_FLUSH,,0,12,FS-600-A,CREW1,0\n"
                   "A2,C1,CHEM_CLEAN,,8,32,FS-600-A,CREW1,0\n")
        joined = " | ".join(self._zipcheck({"flush_plan.csv": flush, "schedule.csv": overlap})["invalid"])
        self.assertIn("schedule.csv: stage order — C1/CHEM_CLEAN starts at 8 h before INITIAL_FLUSH ends at 12 h",
                      joined)
        sequential = (hdr + "A1,C1,INITIAL_FLUSH,,0,12,FS-600-A,CREW1,0\n"
                      "A2,C1,CHEM_CLEAN,,12,36,FS-600-A,CREW1,0\n")
        joined_ok = " | ".join(self._zipcheck({"flush_plan.csv": flush, "schedule.csv": sequential})["invalid"])
        self.assertNotIn("stage order", joined_ok)

    def test_auto_repair_deletes_accepted_hydro_schedule_rows_and_zeroes_plan(self):
        import contextlib
        import harness
        import io
        import os
        import tempfile
        import zipfile
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "submission.zip")
            plan = ("circuit_id,stage,skid_id,duration_h\n"
                    "C1,HYDRO,NONE,2\nC1,INITIAL_FLUSH,FS-600-A,5\n"
                    "C2,HYDRO,NONE,2\nC2,INITIAL_FLUSH,FS-600-B,5\n")
            sched = ("activity_id,circuit_id,stage,start_h,finish_h,skid_id\n"
                     "A1,C1,HYDRO,0,2,NONE\nA2,C1,INITIAL_FLUSH,2,7,FS-600-A\n"
                     "A3,C2,HYDRO,7,9,NONE\nA4,C2,INITIAL_FLUSH,9,14,FS-600-B\n")
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr("flush_plan.csv", plan)
                z.writestr("schedule.csv", sched)
            script = (harness._HYDRO_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(zp))
                      .replace("__CIDS__", repr(["C1"])))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "repair", "exec"), {})
            self.assertIn("__hydro_repair__ removed=1 zeroed=1", out.getvalue())
            z = zipfile.ZipFile(zp)
            sched_txt = z.read("schedule.csv").decode("utf-8")
            self.assertNotIn("C1,HYDRO", sched_txt)
            self.assertIn("C2,HYDRO", sched_txt)
            plan_txt = z.read("flush_plan.csv").decode("utf-8")
            self.assertIn("C1,HYDRO,NONE,0", plan_txt)
            self.assertIn("C2,HYDRO,NONE,2", plan_txt)


class P12ScheduleRepairTest(unittest.IsolatedAsyncioTestCase):
    """P0-12: deterministic schedule repair — merge split (circuit, stage) rows, copy skid_id from
    flush_plan, sequence on one crew inside precedence / delivery / chemical lead-time limits."""

    PLAN_HDR = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,circuit_volume_gal,passes,duration_h\n")
    SCHED_HDR = ("activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,"
                 "water_draw_gal\n")
    UNITS = ("Three flush skids are AVAILABLE to this scope: FS-600-A, FS-600-B and FS-1200-A. "
             "No unit may serve two circuits at the same time. No more than 2 crews may be deployed.")
    DELIVERY = ("FS-1200-A is delivered to site at hour 48; it cannot be booked before that hour.")

    @staticmethod
    def _docx_bytes(text: str) -> bytes:
        import io
        import zipfile
        body = "".join("<w:p><w:r><w:t>%s</w:t></w:r></w:p>" % ln for ln in text.splitlines())
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body>' + body + '</w:body></w:document>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", xml)
        return buf.getvalue()

    @staticmethod
    def _xlsx_bytes(rows) -> bytes:
        import io
        import zipfile

        def col(n):
            s = ""
            while n > 0:
                n, r = divmod(n - 1, 26)
                s = chr(65 + r) + s
            return s

        sheet = []
        for i, row in enumerate(rows, 1):
            cells = []
            for j, val in enumerate(row):
                ref = col(j + 1) + str(i)
                if isinstance(val, (int, float)):
                    cells.append('<c r="%s"><v>%s</v></c>' % (ref, val))
                else:
                    v = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    cells.append('<c r="%s" t="inlineStr"><is><t>%s</t></is></c>' % (ref, v))
            sheet.append('<row r="%d">%s</row>' % (i, "".join(cells)))
        sx = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<sheetData>' + "".join(sheet) + '</sheetData></worksheet>')
        wb = ('<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
              'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
              '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Type="ws" Target="worksheets/sheet1.xml" Id="rId1"/></Relationships>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("xl/workbook.xml", wb)
            z.writestr("xl/_rels/workbook.xml.rels", rels)
            z.writestr("xl/worksheets/sheet1.xml", sx)
        return buf.getvalue()

    def _run_repair(self, files: dict):
        import contextlib
        import io
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "site"))
            with open(os.path.join(td, "site", "SW-01_Scope.docx"), "wb") as fh:
                fh.write(self._docx_bytes(self.UNITS + "\n" + self.DELIVERY))
            with open(os.path.join(td, "site", "SW-04_Power.xlsx"), "wb") as fh:
                fh.write(self._xlsx_bytes([["Tie-in Location", "Available kW for Flush Equipment"],
                                           ["MER-1", 150], ["ROOF", 45]]))
            with open(os.path.join(td, "site", "M-603_Tie-In.xlsx"), "wb") as fh:
                fh.write(self._xlsx_bytes([["Tag", "Circuit Designation", "Tie-in Location"],
                                           ["T1", "C1", "MER-1"], ["T2", "C7", "ROOF"]]))
            zp = os.path.join(td, "submission.zip")
            with zipfile.ZipFile(zp, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = (harness._SCHEDULE_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(zp))
                      .replace("__TASK_ROOT__", repr(td)))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "repair", "exec"), {})
            z = zipfile.ZipFile(zp)
            sched = z.read("schedule.csv").decode("utf-8")
            plan = z.read("flush_plan.csv").decode("utf-8")
        return out.getvalue(), sched, plan

    def test_repair_gate_matches_schedule_or_power_problems_only(self):
        import harness
        self.assertTrue(harness._schedule_repair_needed(
            ["schedule.csv: crew CREW1 is double-booked on C1/INITIAL_FLUSH [0-10 h] and ..."]))
        self.assertTrue(harness._schedule_repair_needed(
            ["schedule.csv: stage order — C1/CHEM_CLEAN starts at 110 h before INITIAL_FLUSH ends"]))
        self.assertTrue(harness._schedule_repair_needed(
            ["schedule.csv: ROOF draws 75 kW at 70.0 h (C7/DRAIN_RINSE) against the 45 kW"]))
        self.assertFalse(harness._schedule_repair_needed(
            ["resources.json has too little content (dummy/placeholder)"]))

    def test_repair_merges_rows_copies_skid_and_sequences_with_lead_time(self):
        plan = (self.PLAN_HDR +
                "C1,HYDRO,NONE,0,,30000,0,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,30000,1,10\n"
                "C7,HYDRO,NONE,0,,4000,0,2\n"
                "C7,INITIAL_FLUSH,FS-600-A,1,50,4000,1,10\n")
        sched = (self.SCHED_HDR +
                 "ACT-1,C1,INITIAL_FLUSH,,100,110,FS-600-B,CREW1,1000\n"
                 "ACT-3,C1,INITIAL_FLUSH,,200,215,FS-1200-A,CREW1,1000\n"
                 "ACT-2,C1,CHEM_CLEAN,,110,120,FS-600-B,CREW2,500\n"
                 "ACT-4,C7,HYDRO,,0,10,NONE,CREW1,0\n"
                 "ACT-5,C7,INITIAL_FLUSH,,0,15,FS-1200-A,CREW2,1000\n"
                 "ACT-6,C7,CHEM_CLEAN,,5,20,FS-1200-A,CREW1,500\n")
        chem = ("circuit_id,stage,product_id,target_ppm\n"
                "C1,CHEM_CLEAN,CHEM-01,100\nC7,CHEM_CLEAN,CHEM-01,100\n")
        res = json.dumps({"chemical_orders": [{"product_id": "CHEM-01", "packages": 2,
                                               "lead_days": 5, "order_by_day": -2}]})
        out, new_sched, _ = self._run_repair({
            "flush_plan.csv": plan, "schedule.csv": sched,
            "chemistry_plan.csv": chem, "resources.json": res})
        self.assertIn("__schedule_repair__ rows=5 merged=1", out)
        import csv
        import io
        rows = list(csv.DictReader(io.StringIO(new_sched)))
        self.assertEqual(len(rows), 5)
        by = {(r["circuit_id"], r["stage"]): r for r in rows}
        self.assertEqual(set(by), {("C1", "INITIAL_FLUSH"), ("C1", "CHEM_CLEAN"),
                                   ("C7", "HYDRO"), ("C7", "INITIAL_FLUSH"), ("C7", "CHEM_CLEAN")})
        # skid_id is the flush_plan unit (H15): not the model's FS-600-B / FS-1200-A
        self.assertEqual(by[("C1", "INITIAL_FLUSH")]["skid_id"], "FS-600-A")
        self.assertEqual(by[("C7", "INITIAL_FLUSH")]["skid_id"], "FS-600-A")
        self.assertEqual(by[("C7", "HYDRO")]["skid_id"], "NONE")
        spans = {k: (float(r["start_h"]), float(r["finish_h"])) for k, r in by.items()}
        # required minimum: (30000 gal)/(50 gpm x 60) = 10 h, with margin
        self.assertGreaterEqual(spans[("C1", "INITIAL_FLUSH")][1] - spans[("C1", "INITIAL_FLUSH")][0], 10.0)
        # precedence HYDRO -> INITIAL_FLUSH -> CHEM_CLEAN
        self.assertLessEqual(spans[("C7", "HYDRO")][1], spans[("C7", "INITIAL_FLUSH")][0] + 1e-6)
        self.assertLessEqual(spans[("C7", "INITIAL_FLUSH")][1], spans[("C7", "CHEM_CLEAN")][0] + 1e-6)
        self.assertLessEqual(spans[("C1", "INITIAL_FLUSH")][1], spans[("C1", "CHEM_CLEAN")][0] + 1e-6)
        # chemical lead time: order_by_day -2 + lead 5 d = day 3 = 72 h
        self.assertGreaterEqual(spans[("C1", "CHEM_CLEAN")][0], 72.0 - 1e-6)
        # one crew identity, no overlap of attended work
        crews = {r["crew_id"] for r in rows if r["stage"] != "HOLD"}
        self.assertEqual(len(crews), 1)
        attended = sorted(spans[k] for k, r in by.items() if r["crew_id"] not in ("NONE", ""))
        for (a0, a1), (b0, b1) in zip(attended, attended[1:]):
            self.assertLessEqual(a1, b0 + 1e-6)

    async def test_repair_schedule_wrapper_logs_marker_and_skips_other_problems(self):
        import harness

        class Tools:
            project_root = "/app"

            def __init__(self):
                self.commands = []

            async def run(self, name, arguments):
                self.commands.append((name, arguments))
                return {"ok": True, "output": "noise\n__schedule_repair__ rows=5 merged=1 "
                                               "makespan=42.5 crews=CREW-1 units=FS-600-A\n"}

        class Session:
            workdir = "/app"

            def __init__(self):
                self.logs = []

            async def log(self, text):
                self.logs.append(text)

        parsed = {"deliverables": ["/app/output/submission.zip"]}
        tools, session = Tools(), Session()
        ok = await harness._repair_schedule(tools, session, parsed,
                                             ["schedule.csv: stage order — C1/CHEM_CLEAN ..."])
        self.assertTrue(ok)
        self.assertEqual(len(tools.commands), 1)
        self.assertNotIn("__TASK_ROOT__", tools.commands[0][1]["command"])
        self.assertTrue(any("auto-repair schedule:" in lg for lg in session.logs))
        tools2 = Tools()
        self.assertFalse(await harness._repair_schedule(tools2, session, parsed,
                                                        ["resources.json has too little content"]))
        self.assertEqual(tools2.commands, [])


class P13PlanRepairTest(unittest.IsolatedAsyncioTestCase):
    """P0-13: deterministic flush_plan / chemistry completion — doc-driven, skips other tasks,
    wrapper logs the marker line."""

    def test_plan_repair_template_is_doc_driven_and_compiles(self):
        import harness
        tpl = harness._PLAN_REPAIR_TEMPLATE
        for ph in ("__ZIP_PATH__", "__TASK_ROOT__", "__CMK_FALLBACK__"):
            self.assertIn(ph, tpl)
        script = tpl.replace("__ZIP_PATH__", "'x.zip'").replace("__TASK_ROOT__", "'/none'")
        script = script.replace("__CMK_FALLBACK__", "500.0")
        compile(script, "plan_repair", "exec")
        # no circuit name, unit id, volume, floor flow or product code of one task is baked in
        for literal in ("4021", "C4", "FS-600", "FS-1200", "5957", "500000", "360.2",
                        "720.4", "CL-100", "ST-601", "HX-201"):
            self.assertNotIn(literal, tpl)

    def test_plan_repair_skips_a_task_without_the_schedules(self):
        import contextlib
        import io
        import os
        import tempfile
        import zipfile
        import harness
        plan = ("circuit_id,stage,skid_id,skids_parallel,flow_gpm,circuit_volume_gal,passes,duration_h\n"
                "C1,HYDRO,NONE,0,,30000,0,0\n"
                "C1,INITIAL_FLUSH,FS-600-A,1,50,30000,1,10\n")
        sched = ("activity_id,circuit_id,stage,predecessor_ids,start_h,finish_h,skid_id,crew_id,"
                 "water_draw_gal\nA1,C1,INITIAL_FLUSH,,0,10,FS-600-A,CREW-1,1000\n")
        chem = "circuit_id,stage,product_id,target_ppm\nC1,CHEM_CLEAN,CHEM-01,100\n"
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "specs"))
            with open(os.path.join(td, "specs", "unrelated.docx"), "wb") as fh:
                fh.write(b"not a docx")
            zp = os.path.join(td, "submission.zip")
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr("flush_plan.csv", plan)
                z.writestr("schedule.csv", sched)
                z.writestr("chemistry_plan.csv", chem)
            before = open(zp, "rb").read()
            script = (harness._PLAN_REPAIR_TEMPLATE.replace("__ZIP_PATH__", repr(zp))
                      .replace("__TASK_ROOT__", repr(td)).replace("__CMK_FALLBACK__", "500.0"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "plan_repair", "exec"), {})
            self.assertIn("skipped=no_schedules", out.getvalue())
            self.assertEqual(before, open(zp, "rb").read())

    async def test_plan_repair_wrapper_logs_marker_and_skips_cleanly(self):
        import harness

        class Tools:
            project_root = "/app"

            def __init__(self, output):
                self.commands = []
                self.output = output

            async def run(self, name, arguments):
                self.commands.append((name, arguments))
                return {"ok": True, "output": "noise\n" + self.output + "\n"}

        class Session:
            workdir = "/app"

            def __init__(self):
                self.logs = []

            async def log(self, text):
                self.logs.append(text)

        parsed = {"deliverables": ["/app/output/submission.zip"]}
        tools = Tools("__plan_repair__ rows=56 added=40 chem_rows=24 acts=59 makespan=766.0 "
                      "sewer=405649/500000 maxday=76961 cmk=500.0(fallback) window=1128")
        session = Session()
        ok = await harness._repair_plan(tools, session, parsed, ["flush_plan.csv: ..."])
        self.assertTrue(ok)
        self.assertEqual(len(tools.commands), 1)
        cmd = tools.commands[0][1]["command"]
        self.assertNotIn("__TASK_ROOT__", cmd)
        self.assertNotIn("__ZIP_PATH__", cmd)
        self.assertTrue(any("auto-repair plan:" in lg for lg in session.logs))
        # a skipped run (pre-flight gate or other task) leaves the zip untouched and returns False
        tools2 = Tools("__plan_repair__ skipped=preflight makespan=1300.0 sewer=600000/500000")
        self.assertFalse(await harness._repair_plan(tools2, session, parsed, ["flush_plan.csv: ..."]))


    async def test_ensure_runs_plan_repair_even_when_zip_check_is_clean(self):
        import harness

        class Tools:
            project_root = "/app"

            def __init__(self):
                self.cmds = []

            async def run(self, name, arguments):
                self.cmds.append((name, arguments))
                return {"ok": True, "output": "__plan_repair__ rows=56 added=40 chem_rows=24 acts=59 "
                                               "makespan=766.0 sewer=405649/500000 maxday=76961 "
                                               "cmk=500.0(fallback) window=1128\n"}

        class Session:
            workdir = "/app"

            def __init__(self):
                self.written = ["/app/output/submission.zip"]
                self._zip_state = {"checked": True, "problems": [], "report": {}}
                self.logs = []

            def time_left(self):
                return 1000.0

            async def log(self, text):
                self.logs.append(text)

        tools, session = Tools(), Session()
        parsed = {"deliverables": ["/app/output/submission.zip"], "instruction": ""}
        answer = await harness._ensure_deliverables(None, [], tools, session, parsed, "done", 40)
        self.assertEqual(answer, "done")
        self.assertGreaterEqual(len(tools.cmds), 1)
        first_cmd = tools.cmds[0][1]["command"]
        self.assertIn("__plan_repair__", first_cmd)
        self.assertNotIn("__TASK_ROOT__", first_cmd)
        self.assertTrue(any("auto-repair plan:" in lg for lg in session.logs))


if __name__ == "__main__":
    unittest.main()


class P14GoverningControlRangeTest(unittest.TestCase):
    """P0-14: maintenance control range at FINAL_FILL (H08) — programme band from the UFC text,
    copper-inhibitor azole row, softened top-up wording, SF-1 daily rule, flow raised to make the
    skid capability the governing margin — all doc-driven, no task literals."""

    def _script(self):
        import harness
        tpl = harness._PLAN_REPAIR_TEMPLATE
        script = (tpl.replace("__ZIP_PATH__", "'x.zip'").replace("__TASK_ROOT__", "'/none'")
                  .replace("__CMK_FALLBACK__", "500.0"))
        return tpl, script

    def test_h08_blocks_compile_and_carry_no_task_literals(self):
        tpl, script = self._script()
        compile(script, "plan_repair", "exec")
        for lit in ("TA-90", "SV-2", "SF-1", "88,000", "88000", "17.12", "676.5", "615"):
            self.assertNotIn(lit, tpl)
        for frag in ("maintenance control range", "copper inhibitor minimum",
                     "MAKEUP (softened, %s)",
                     "GOVERNING CONSTRAINT %s: skid capability (margin %.2f)",
                     "H03_TARGET = 0.02"):
            self.assertIn(frag, tpl)

    def test_governing_flow_refinement_and_softener_day_rule_exist(self):
        tpl, _ = self._script()
        self.assertIn("def _mg(qq, stage):", tpl)
        self.assertIn("qcap_fl", tpl)      # equipment maximum dP bounds the flush flow
        self.assertIn("soft_day", tpl)     # one softened turnover fill per calendar day
        self.assertIn("minimum of\\s*(\\d+)\\s*ppm\\s+of\\s+tolyltriazole", tpl)
        self.assertIn("SOFTENED WATER OUTLET", tpl)


class P15DeliverableIntegrityTest(unittest.TestCase):
    """P0-15: general deliverable integrity — an empty CAD drawing (DXF with no entity) is rejected,
    and a code a deliverable introduces that appears in no task document is returned as a
    non-blocking provenance advisory (no task names or values)."""

    EMPTY_DXF = "0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF"
    DRAWN_DXF = "0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\nZONE\n0\nENDSEC\n0\nEOF"
    NARRATIVE = "# Plan\n\n" + "\n".join(["Line of the design basis narrative."] * 5) + "\n"

    def _check(self, files, task_root=None):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, text in files.items():
                    z.writestr(name, text)
            script = harness._zip_check_script(path, list(files), task_root=task_root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    def test_empty_dxf_is_flagged_and_a_drawn_dxf_is_not(self):
        empty = self._check({"plan.md": self.NARRATIVE, "plan.dxf": self.EMPTY_DXF})
        self.assertTrue(any("DXF has no entities" in x for x in empty["invalid"]))
        drawn = self._check({"plan.md": self.NARRATIVE, "plan.dxf": self.DRAWN_DXF})
        self.assertFalse(any("DXF has no entities" in x for x in drawn["invalid"]))

    def test_code_absent_from_every_task_document_is_advisory_only(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "library"))
            with open(os.path.join(td, "task.md"), "w", encoding="utf-8") as fh:
                fh.write("Product plan: use pattern 24/6 and grade AX-7 from the catalogue.\n")
            with open(os.path.join(td, "library", "notes.txt"), "w", encoding="utf-8") as fh:
                fh.write("Connector types offered: ZIP-B, ZIP-C.\n")
            res = self._check({
                "plan.md": self.NARRATIVE,
                "design.csv": "item,grade,pattern,connector\nA1,AX-7,24/6,ZIP-Q\nA2,AX-7,24/6,ZIP-B\n",
            }, task_root=td)
        self.assertEqual(res.get("unverified"), ["ZIP-Q"])
        self.assertFalse(any("ZIP-Q" in x for x in res["invalid"]))

    def test_advisory_reaches_the_prompts(self):
        import harness

        self.assertNotIn("VALUE CHECK", harness._zip_passed_prompt(7))
        text = harness._zip_passed_prompt(7, None, ["design.xlsx: ZIP-Q"])
        self.assertIn("VALUE CHECK", text)
        self.assertIn("ZIP-Q", text)
        answer = harness._advisory_answer_prompt(["design.xlsx: ZIP-Q"], 20)
        self.assertIn("ZIP-Q", answer)

        class _S:
            pass

        s = _S()
        s._zip_state = {"advisories": ["design.xlsx: ZIP-Q"]}
        self.assertEqual(harness._zip_advisories(s), ["design.xlsx: ZIP-Q"])


class P16WorkbookRegisterTest(unittest.TestCase):
    """P0-16: a constraint register kept in a workbook (.xlsx) sheet is read by the same register
    checks as a CSV register — row count, document citations and the document-coverage guard — and
    the register guide shows example hard rows only for a task whose documents they cite."""

    NARRATIVE = "# Plan\n\n" + "\n".join(["Line of the design basis narrative."] * 5) + "\n"
    HEADER = ["document", "clause", "value", "applies_to"]

    @staticmethod
    def _book(sheets):
        import io

        from openpyxl import Workbook

        wb = Workbook()
        wb.remove(wb.active)
        for name, rows in sheets.items():
            ws = wb.create_sheet(name)
            for row in rows:
                ws.append(list(row))
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def _check(self, files, docs):
        import contextlib
        import io
        import json
        import os
        import tempfile
        import zipfile
        import harness

        with tempfile.TemporaryDirectory() as td:
            for name in docs:
                with open(os.path.join(td, name), "wb") as fh:
                    fh.write(b"doc")
            path = os.path.join(td, "sub.zip")
            with zipfile.ZipFile(path, "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)
            script = harness._zip_check_script(path, list(files), task_root=td)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(script, "zipcheck", "exec"), {})
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("PLE_ZIP_CHECK=")][0]
        return json.loads(line.split("=", 1)[1])

    DOCS = ("AA-01_Basis_of_Design.docx", "BB-02_Design_Criteria.pdf", "CC-03_Deck_Catalogue.pdf")

    def test_xlsx_register_rows_and_documents_are_reported(self):
        book = self._book({"Register": [
            self.HEADER,
            ["AA-01", "3", "63 psf", "snow"],
            ["BB-02", "5.1", "43.66 psf", "snow factor"],
            ["CC-03", "5.1", "480 plf", "shear"],
        ]})
        res = self._check({"register.xlsx": book, "plan.md": self.NARRATIVE}, self.DOCS)
        self.assertEqual(res["invalid"], [])
        self.assertEqual(res.get("register_info"),
                         {"file": "register.xlsx", "rows": 3, "documents": ["AA-01", "BB-02", "CC-03"]})

    def test_thin_xlsx_register_is_flagged_with_document_coverage(self):
        book = self._book({"Register": [
            self.HEADER,
            ["AA-01", "3", "63 psf", "snow"],
        ]})
        res = self._check({"constraint_register.xlsx": book, "plan.md": self.NARRATIVE}, self.DOCS)
        joined = " | ".join(res["invalid"])
        self.assertIn("constraint_register.xlsx[Register]", joined)
        self.assertIn("only 1 requirement row(s)", joined)
        self.assertIn("cites only 1 current task document(s)", joined)
        self.assertEqual((res.get("register_info") or {}).get("rows"), 1)

    def test_xlsx_register_citing_no_task_document_is_flagged(self):
        book = self._book({"Register": [
            self.HEADER,
            ["ZZ-99", "2", "1 psf", "x"],
            ["ZZ-99", "3", "2 psf", "y"],
            ["ZZ-99", "4", "3 psf", "z"],
        ]})
        res = self._check({"constraint_register.xlsx": book, "plan.md": self.NARRATIVE}, self.DOCS)
        joined = " | ".join(res["invalid"])
        self.assertIn("matches no task document file", joined)
        self.assertIn("cites only 0 current task document(s)", joined)

    def test_other_tasks_get_format_only_register_help(self):
        """The example hard rows cite documents of one task only; a task with other documents must
        never see those numbers in its zip-check message."""
        import harness

        book = self._book({"Register": [self.HEADER, ["AA-01", "3", "63 psf", "snow"]]})
        res = self._check({"constraint_register.xlsx": book, "plan.md": self.NARRATIVE}, self.DOCS)
        joined = " | ".join(res["invalid"])
        self.assertIn("document code (never SPEC)", joined)
        for foreign in ("UFC 3-230-13", "403.5(b)(2)", "62000 + 30000", "14-21 days"):
            self.assertNotIn(foreign, joined)
        # and the same zip check with the documents the hard rows cite still gets the table
        self.assertIn("UFC 3-230-13", harness._ZIP_CHECK_TEMPLATE)

    def test_register_sheet_is_the_one_checked_when_it_is_not_first(self):
        book = self._book({
            "Notes": [["note", "text"], ["a", "b"]],
            "Register": [self.HEADER, ["AA-01", "3", "63 psf", "snow"],
                         ["BB-02", "5.1", "43.66 psf", "x"], ["CC-03", "5.1", "480 plf", "y"]],
        })
        res = self._check({"constraint_register.xlsx": book, "plan.md": self.NARRATIVE}, self.DOCS)
        self.assertEqual(res["invalid"], [])
        info = res.get("register_info") or {}
        self.assertEqual(info.get("file"), "constraint_register.xlsx")
        self.assertEqual(info.get("rows"), 3)
        self.assertEqual(info.get("documents"), ["AA-01", "BB-02", "CC-03"])

    def test_prompts_name_the_workbook_register_file(self):
        import harness

        text = harness._zip_passed_prompt(5, {"file": "constraint_register.xlsx", "rows": 3,
                                              "documents": ["AA-01", "BB-02"]})
        self.assertIn("Your constraint_register.xlsx has only 3 row(s)", text)
        self.assertIn("openpyxl", text)
        fix = harness._zip_fix_prompt(["constraint_register.xlsx[Register]: x"], 20, None,
                                      "constraint_register.xlsx")
        self.assertIn("For constraint_register.xlsx add one row", fix)
        self.assertNotIn("add the hard rows listed above", fix)
        # the CSV register prompt is unchanged
        csv_fix = harness._zip_fix_prompt(["constraint_register.csv: x"], 20)
        self.assertIn("add the hard rows listed above", csv_fix)
