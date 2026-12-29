"""The output contract is read from templates and compared with the archive, in a real shell."""

import io
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from ple_agent import contract
from tests.test_server_e2e import TASK, FakeEvaluator
from tests.test_strong_gateway import StrictGateway, StrongEntry

RECORD = {"_comment": "fill in", "system": "", "zones": [{"id": "Z1", "pattern": "", "shear_plf": 0}],
          "totals": {"cost_usd": 0, "weight_kip": 0}, "piers": {"P1": {"x_ft": 0}, "P2": {"x_ft": 0}}}


def workbook(sheets: dict) -> bytes:
    import openpyxl

    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def drawing(defined: list[str], used: list[str]) -> bytes:
    pairs = [("0", "SECTION"), ("2", "TABLES"), ("0", "TABLE"), ("2", "LAYER")]
    for name in ["0", *defined]:
        pairs += [("0", "LAYER"), ("2", name), ("70", "0")]
    pairs += [("0", "ENDTAB"), ("0", "ENDSEC"), ("0", "SECTION"), ("2", "ENTITIES")]
    for name in used:
        pairs += [("0", "LINE"), ("8", name), ("10", "0.0"), ("20", "0.0"), ("11", "1.0"), ("21", "1.0")]
    pairs += [("0", "ENDSEC"), ("0", "EOF")]
    return "".join(f"{code}\n{value}\n" for code, value in pairs).encode()


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.addCleanup(self.folder.cleanup)
        files = {
            "templates/record.json": json.dumps(RECORD).encode(),
            "templates/schedule_TEMPLATE.xlsx": workbook({
                "README": [["do", "not", "copy"]], "Zones": [["Project title"], ["zone_id", "Gage", "area (sf)"]],
                "Loads": [["case", "value"]]}),
            "templates/plan_template.dxf": drawing(["DECK", "WALL"], []),
            "templates/log.schema.json": json.dumps(
                {"$schema": "x", "items": {"properties": {"rev": {}, "date": {}, "by": {}}, "required": ["rev", "date"]}}).encode(),
            "archive/old_template.json": b'{"old": 1}',
            "project/data.json": b'{"not": "a template"}',
        }
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def run_script(self, archive: str = "", columns=None) -> list:
        done = subprocess.run(["bash", "-c", contract.script(str(self.root), archive, columns)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return contract.parse(done.stdout)

    def check(self, members: dict, columns=None) -> str:
        path = self.root / "submission.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        return "\n".join(self.run_script(str(path), columns))

    def test_templates_are_described_and_other_files_are_not(self):
        found = {t["file"]: t for t in self.run_script()}
        self.assertEqual(sorted(found), ["templates/log.schema.json", "templates/plan_template.dxf",
                                         "templates/record.json", "templates/schedule_TEMPLATE.xlsx"])
        self.assertEqual(found["templates/schedule_TEMPLATE.xlsx"]["sheets"],
                         {"Zones": ["zone_id", "Gage", "area (sf)"], "Loads": ["case", "value"]})
        self.assertEqual(found["templates/record.json"]["shape"]["piers"], {"<id>": {"x_ft": "int"}})
        text = contract.describe(list(found.values()), {}, 4000)
        self.assertIn("shear_plf", text)
        self.assertNotIn("_comment", text)
        self.assertIn("open it before", contract.describe(list(found.values()), {}, 220))

    def test_a_complete_archive_has_no_problem(self):
        self.assertEqual(self.check({
            "record.json": json.dumps({"system": "A", "zones": [{"id": "Z1", "pattern": "p", "shear_plf": 1}],
                                       "totals": {"cost_usd": 5, "weight_kip": 1}, "piers": {"P7": {"x_ft": 3}}, "more": 1}),
            "schedule.xlsx": workbook({"zones": [["Zone ID", "gage", "Area (SF)", "note"], [1, 2, 3, 4]],
                                       "Loads": [["case", "value"], ["D", 1]]}),
            "plan.dxf": drawing([], ["DECK", "WALL"]), "log.csv": "rev,date,by\n1,2,3\n",
        }), "")

    def test_each_missing_name_is_reported_with_its_template(self):
        said = self.check({
            "record.json": json.dumps({"system": "A", "totals": {"cost_usd": 5}, "zones": [{"id": "Z1"}]}),
            "schedule.xlsx": workbook({"Zones": [["zone_id", "area (sf)"], [1, 2]]}),
            "plan.dxf": drawing(["DECK", "WALL"], ["DECK"]), "log.csv": "rev,by\n1,2\n",
        })
        for line in ("record.json: missing key(s) piers — see templates/record.json",
                     "zones[] items lack pattern, shear_plf", "totals lacks weight_kip",
                     "schedule.xlsx: missing sheet(s) Loads", "sheet Zones lacks column(s) Gage",
                     "plan.dxf: nothing is drawn on layer(s) WALL", "log.csv: missing column(s) date"):
            self.assertIn(line, said)

    def test_columns_named_in_the_instruction_are_checked_without_a_template(self):
        text = ("Hand back `output/submission.zip` with\n- `takeoff.csv` -- one row per type: `type_mark, description,\n"
                "  quantity`\n- `basis.md` -- the method, see `a, b, c`\n### `list.csv`\n```\nid, from, to\n```\n")
        columns = contract.named_columns(text)
        self.assertEqual(columns, {"takeoff.csv": ["type_mark", "description", "quantity"], "list.csv": ["id", "from", "to"]})
        said = self.check({"takeoff.csv": "Type Mark,quantity\nA,1\n", "list.csv": "id,from,to\n1,a,b\n"}, columns)
        self.assertEqual(said, "takeoff.csv: missing column(s) description — named in the instruction")

    def test_a_damaged_file_is_a_problem_not_a_crash(self):
        self.assertIn("record.json: cannot be read", self.check({"record.json": "{"}))


class ShellEvaluator(FakeEvaluator):
    """The evaluator with a real shell and real paths."""

    def _path(self, path: str) -> Path:
        return Path(path)

    async def _handle_request(self, message: dict) -> dict:
        if message.get("type") != "exec":
            return await super()._handle_request(message)
        done = subprocess.run(["bash", "-c", message["command"]], cwd=self.root, capture_output=True, text=True)
        return {"type": "result", "id": message["id"], "ok": True, "exit_code": done.returncode,
                "output": done.stdout + done.stderr, "truncated": False, "timed_out": False}


def pack(root: Path, record: dict) -> dict:
    """The model's turn: write the archive with python3 in the task container."""
    code = (f"import json, zipfile\nwith zipfile.ZipFile({str(root / 'submission.zip')!r}, 'w') as z:\n"
            f"    z.writestr('record.json', json.dumps({record!r}))\n")
    return {"name": "exec", "arguments": {"command": f"python3 - <<'EOF'\n{code}EOF"}}


class ContractLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_input_named_in_the_instruction_is_not_asked_for_and_the_message_is_clean(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "readings.json").write_text('{"a": 1}')
            memo = str(root / "memo.md")
            task = {**TASK, "workdir": str(root),
                    "instruction": f"Read {root}/readings.json and write the memo to {memo}."}
            turns = [[{"name": "write_file", "arguments": {"path": memo, "content": "Reading a is 1.\n"}}]]
            with StrictGateway(turns) as fake:
                entry = StrongEntry(fake.port, "gemini-4-hydrogen")
                try:
                    entry.wait_until_listening()
                    evaluator = ShellEvaluator(root)
                    done = await evaluator.run(entry.port, task, timeout=60)
                finally:
                    entry.stop()
            self.assertEqual(done["final_message"], "done")
            self.assertIn(f"Named deliverables (write to these exact paths): {memo}\n",
                          fake.requests[0]["messages"][1]["content"])
            self.assertEqual((root / "readings.json").read_text(), '{"a": 1}')
            self.assertTrue(any("model calls: 2" in log for log in evaluator.logs))

    async def test_the_model_sees_the_contract_and_is_told_what_is_missing(self):
        for model in ("gemini-4-hydrogen", "gemma-4-26b"):
            with self.subTest(model), tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                (root / "templates").mkdir()
                (root / "templates" / "record.json").write_text(
                    json.dumps({"system": "", "wall_lines": [], "cost": 0}))
                task = {**TASK, "workdir": str(root), "instruction": (
                    f"You are working in `{root}`. Write `{root}/submission.zip` containing `record.json`. "
                    "Templates with the exact keys are in `templates/`.")}
                turns = [[pack(root, {"system": "walls", "cost": 12})],
                         [pack(root, {"system": "walls", "cost": 12, "wall_lines": ["A"]})]]
                with StrictGateway(turns) as fake:
                    if model.startswith("gemma"):
                        fake.reasoning = 0      # no hidden reasoning, no signatures
                    entry = StrongEntry(fake.port, model)
                    try:
                        entry.wait_until_listening()
                        done = await ShellEvaluator(root).run(entry.port, task, timeout=60)
                    finally:
                        entry.stop()
                first, last = fake.requests[0]["messages"], str(fake.requests[-1]["messages"])
                self.assertIn('{"system":"str","wall_lines":[],"cost":"int"}', first[1]["content"])
                self.assertIn("record.json: missing key(s) wall_lines", last)
                self.assertIn("FORMAT CHECK PASSED", last)
                self.assertEqual(done.get("type"), "done")


if __name__ == "__main__":
    unittest.main()
