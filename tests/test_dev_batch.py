"""local/run_dev_batch.py against a stand-in kit: no Docker, no model."""

import csv
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEV_SET = """tasks:
- id: task-a
  title: A
  domain: Civil engineering
  grading: checks
  deliverables: [/app/a.zip]
- id: task-b
  title: B
  domain: Electrical engineering
  grading: rubric
  deliverables: [/filesystem/, /app/tools/.apps_data/]
- id: task-c
  title: C
  domain: Mechanical engineering
  grading: checks-judge
  deliverables: [/app/c.zip]
"""
# stands in for `uv run python eval/run.py ...`: task-a scores, task-c leaves nothing
FAKE_UV = """#!{python}
import json, pathlib, sys
a = sys.argv
entry, task, out = pathlib.Path(a[4]), a[a.index("--tasks") + 1], pathlib.Path(a[a.index("--out") + 1])
manifest = (entry / "submission.yaml").read_text()
assert "model_api: google-cloud/local-test" in manifest and 'PLE_SUBMISSION_CHECK: "0"' in manifest
out.mkdir(parents=True)
score = {{"task-a": 0.25}}.get(task, 0.0)
if score:
    d = entry / "artifacts" / task / "files" / "app"; d.mkdir(parents=True, exist_ok=True)
    (d / "a.zip").write_text("x"); (d.parent.parent / "final_message.md").write_text("ok")
    log = out / "attempt1" / task / "agent"; log.mkdir(parents=True); (log / "h.txt").write_text("Verification: verified; model calls: 12.")
(out / "results.json").write_text(json.dumps({{"judge_model": "j", "tasks": [{{"id": task, "score": score, "measured": True, "trial": "attempt1/" + task,
    "status": "ok", "seconds": 60, "tokens": {{"input": 1000, "output": 50}}}}]}}))
"""


class DevBatchTest(unittest.TestCase):
    def test_a_night_is_recorded_and_can_be_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            entry, kit, fake = tmp / "repo", tmp / "kit", tmp / "bin"
            (kit / "eval").mkdir(parents=True)
            (kit / "eval" / "dev_set.yaml").write_text(DEV_SET)
            fake.mkdir()
            (fake / "uv").write_text(textwrap.dedent(FAKE_UV).format(python=sys.executable))
            for name in ("docker", "pgrep"):
                (fake / name).write_text("#!/bin/sh\nexit 0\n")
            for path in fake.iterdir():
                path.chmod(0o755)
            (entry / "local").mkdir(parents=True)
            (entry / "local" / "run_dev_batch.py").write_text((REPO / "local" / "run_dev_batch.py").read_text())
            (entry / "submission.yaml").write_text(
                'name: x\nmodel_api: google-cloud/gemini-4-hydrogen\nenv:\n  LOG_LEVEL: "info"\n')
            for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
                subprocess.run(["git", "-C", str(entry), *args], check=True)
            (tmp / "proxy.cfg").write_text("")

            def run():
                return subprocess.run(
                    [sys.executable, str(entry / "local" / "run_dev_batch.py"), "--kit", str(kit), "--env-file",
                     str(tmp / "proxy.cfg"), "--label", "t", "--model", "google-cloud/local-test", "--probe", "", "--set", "PLE_SUBMISSION_CHECK=0", "--min-free-gb", "0",
                     "--root", str(tmp / "batch")],
                    env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}, capture_output=True, text=True)

            first = run()
            self.assertEqual(first.returncode, 0, first.stderr)
            with (tmp / "batch" / "results.csv").open() as handle:
                rows = {r["task"]: r for r in csv.DictReader(handle)}
            self.assertEqual(sorted(rows), ["task-a", "task-c"])         # task-b needs the heavy image
            self.assertEqual((rows["task-a"]["score"], rows["task-a"]["calls"]), ("0.25", "12"))
            self.assertEqual(rows["task-c"]["outcome"], "no deliverable")
            self.assertIn("mean over 29 with the rest at 0: 0.0086", first.stdout)
            # the committed entry still names the Stage 2 model, and a second start repeats nothing
            self.assertIn("gemini-4-hydrogen", (entry / "submission.yaml").read_text())
            self.assertEqual(run().stdout.count("measured already"), 2)


if __name__ == "__main__":
    unittest.main()
