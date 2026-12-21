"""Binary and office files must not be loaded into the model prompt as text.

Regression: on the first dev smoke run (wind-diaphragm-shear, 2026-12-20) the
agent called read_file on `CDS-B36_Diaphragm_Design_Manual.xlsx`. The ZIP
container came back decoded as U+FFFD text, and the next model call failed with
a model server 500 before any deliverable was written (score 0.000).
read_file now refuses binary formats and points the agent to exec + python3.
"""

import json
import unittest

from harness import solve
from ple_agent.model import Reply, ToolCall
from ple_agent.tools import ToolRunner, binary_extension, looks_binary_text
from tests.test_loop import FakeSession, ScriptedModel


class BinaryDetectionTest(unittest.TestCase):
    def test_office_archive_and_media_extensions_are_binary(self):
        for path in (
            "CDS-B36_Diaphragm_Design_Manual.xlsx",
            "/app/70_procurement/table.XLS",
            "report.pdf",
            "inputs.zip",
            "memo.docx",
            "deck.pptx",
            "drawing.dwg",
            "photo.png",
            "archive.tar.gz",
            'quoted name.xlsx',
        ):
            self.assertTrue(binary_extension(path), path)

    def test_text_and_cad_text_extensions_are_not_binary(self):
        for path in ("task.md", "/app/data.csv", "notes.txt", "plan.dxf", "model.ifc",
                     "calc.json", "no_extension"):
            self.assertEqual(binary_extension(path), "", path)

    def test_zip_pdf_magic_and_nul_bytes_are_binary(self):
        self.assertTrue(looks_binary_text("PK\x03\x04\x14\x00\x00\x00binary"))
        self.assertTrue(looks_binary_text("%PDF-1.7\n%\xe2\xe3"))
        self.assertTrue(looks_binary_text("abc\x00def"))
        self.assertTrue(looks_binary_text("\ufffd" * 40))

    def test_plain_text_is_not_binary(self):
        self.assertFalse(looks_binary_text("# Diaphragm schedule\nshear = 28.8 kip\n"))
        self.assertFalse(looks_binary_text(""))
        self.assertFalse(looks_binary_text("A note with two replacement marks: \ufffd\ufffd only\n"))


class _FakeSession:
    def __init__(self, files):
        self.workdir = "/app"
        self.files = files
        self.read_text_calls = []

    async def read_text(self, path, max_bytes=2_000_000):
        self.read_text_calls.append(path)
        if path in self.files:
            return self.files[path]
        for key, value in self.files.items():
            if path.endswith("/" + key):
                return value
        raise KeyError(path)

    async def exec(self, command, timeout_sec=120):
        return {"exit_code": 0, "output": "", "truncated": False, "timed_out": False}


class ReadFileGuardTest(unittest.IsolatedAsyncioTestCase):
    async def test_read_file_refuses_xlsx_without_reading_it(self):
        session = _FakeSession({"manual.xlsx": "PK\x03\x04\x14\x00\x00\x00zip-data"})
        result = await ToolRunner(session).run("read_file", {"path": "/app/70_procurement/manual.xlsx"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "binary_file")
        self.assertIn("python3", result["message"])
        self.assertNotIn("PK", result["message"])
        self.assertNotIn("content", result)
        self.assertEqual(session.read_text_calls, [], "a binary extension is refused before any read")

    async def test_read_file_refuses_binary_content_behind_a_text_extension(self):
        session = _FakeSession({"manual.txt": "PK\x03\x04\x14\x00\x00\x00zip-data"})
        result = await ToolRunner(session).run("read_file", {"path": "manual.txt"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "binary_file")
        self.assertNotIn("content", result)

    async def test_read_file_still_reads_plain_text(self):
        session = _FakeSession({"task.md": "hello\n"})
        result = await ToolRunner(session).run("read_file", {"path": "task.md"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["content"], "hello\n")

    async def test_parse_input_with_a_binary_path_is_refused(self):
        session = _FakeSession({"manual.xlsx": "PK\x03\x04"})
        result = await ToolRunner(session).run("parse_input", {"path": "/app/manual.xlsx"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "binary_file")

    async def test_lookup_reference_skips_binary_files(self):
        session = _FakeSession({"manual.xlsx": "PK\x03\x04"})
        result = await ToolRunner(session).run(
            "lookup_reference", {"query": "diaphragm shear", "paths": ["/app/manual.xlsx"]}
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["searched_files"], [])


class BinaryLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_loop_gets_an_error_instead_of_zip_bytes(self):
        session = FakeSession("Read the manual and write the summary to /app/summary.md.")
        session.files["/app/manual.xlsx"] = "PK\x03\x04\x14\x00\x00\x00zip-data"
        model = ScriptedModel([
            Reply(tool_calls=[ToolCall(id="c1", name="read_file",
                                       arguments=json.dumps({"path": "/app/manual.xlsx"}))],
                  finish_reason="tool_calls"),
            Reply(tool_calls=[ToolCall(id="c2", name="write_file",
                                       arguments=json.dumps({"path": "/app/summary.md", "content": "ok"}))],
                  finish_reason="tool_calls"),
            Reply(content="Wrote /app/summary.md."),
        ])
        final = await solve(session, model)
        tool_message = [m for m in model.calls[1] if m.get("role") == "tool"][0]
        self.assertIn("binary_file", tool_message["content"])
        self.assertNotIn("zip-data", tool_message["content"])
        self.assertEqual(session.read_paths, [], "the .xlsx was refused before it was read")
        self.assertIn("Files written: /app/summary.md", final)


if __name__ == "__main__":
    unittest.main()
