"""local/run_dev_batch.py against a stand-in kit: no Docker, no model."""

import csv
import http.server
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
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
mode = pathlib.Path(__file__).with_name("mode"); mode = mode.read_text() if mode.exists() else ""
if mode == "hang":
    import time; time.sleep(60)
if mode == "docker error" and len(list(out.parent.iterdir())) == 1:
    (out / "results.json").write_text(json.dumps({{"tasks": [{{"id": task, "measured": False, "score": 0.0, "kind": "evaluator",
        "status": "evaluator: RuntimeError"}}]}})); sys.exit(1)
if score:
    d = entry / "artifacts" / task / "files" / "app"; d.mkdir(parents=True, exist_ok=True)
    (d / "a.zip").write_text("x"); (d.parent.parent / "final_message.md").write_text("ok")
    log = out / "attempt1" / task / "agent"; log.mkdir(parents=True); (log / "h.txt").write_text("Verification: verified; model calls: 12.")
(out / "results.json").write_text(json.dumps({{"judge_model": "j", "tasks": [{{"id": task, "score": score, "measured": True, "trial": "attempt1/" + task,
    "status": "ok", "seconds": 60, "tokens": {{"input": 1000, "output": 50}}}}]}}))
"""


class DevBatchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = tmp = Path(folder.name)
        self.entry, kit, self.fake = tmp / "repo", tmp / "kit", tmp / "bin"
        (kit / "eval").mkdir(parents=True)
        (kit / "eval" / "dev_set.yaml").write_text(DEV_SET)
        self.fake.mkdir()
        (self.fake / "uv").write_text(textwrap.dedent(FAKE_UV).format(python=sys.executable))
        for name in ("docker", "pgrep"):
            (self.fake / name).write_text("#!/bin/sh\nexit 0\n")
        for path in self.fake.iterdir():
            path.chmod(0o755)
        (self.entry / "local").mkdir(parents=True)
        (self.entry / "local" / "run_dev_batch.py").write_text((REPO / "local" / "run_dev_batch.py").read_text())
        (self.entry / "submission.yaml").write_text(
            'name: x\nmodel_api: google-cloud/gemini-4-hydrogen\nenv:\n  LOG_LEVEL: "info"\n')
        for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
            subprocess.run(["git", "-C", str(self.entry), *args], check=True)
        (tmp / "proxy.cfg").write_text("")
        self.kit = kit

    def night(self, *more):
        return subprocess.run(
            [sys.executable, str(self.entry / "local" / "run_dev_batch.py"), "--kit", str(self.kit), "--env-file",
             str(self.tmp / "proxy.cfg"), "--label", "t", "--model", "google-cloud/local-test", "--probe", "", "--ollama", "",
             "--set", "PLE_SUBMISSION_CHECK=0", "--min-free-gb", "0", "--min-free-ram-gb", "0", "--wait-min", "0",
             "--root", str(self.tmp / "batch"), *more],
            env={**os.environ, "PATH": f"{self.fake}:{os.environ['PATH']}"}, capture_output=True, text=True)

    def ledger(self):
        with (self.tmp / "batch" / "results.csv").open() as handle:
            return {r["task"]: r for r in csv.DictReader(handle)}

    def test_a_night_is_recorded_and_can_be_resumed(self):
        first = self.night()
        self.assertEqual(first.returncode, 0, first.stderr)
        rows = self.ledger()
        self.assertEqual(sorted(rows), ["task-a", "task-c"])         # task-b needs the heavy image
        self.assertEqual((rows["task-a"]["score"], rows["task-a"]["calls"]), ("0.25", "12"))
        self.assertEqual(rows["task-c"]["outcome"], "no deliverable")
        self.assertIn("mean over 29 with the rest at 0: 0.0086", first.stdout)
        # the committed entry still names the Stage 2 model, and a second start repeats nothing
        self.assertIn("gemini-4-hydrogen", (self.entry / "submission.yaml").read_text())
        self.assertEqual(self.night().stdout.count("measured already"), 2)

    def test_an_evaluator_error_gets_one_second_run(self):
        (self.fake / "mode").write_text("docker error")
        done = self.night("--tasks", "task-a")
        self.assertIn("running it once more", done.stdout)
        self.assertEqual((self.ledger()["task-a"]["measured"], self.ledger()["task-a"]["score"]), ("1", "0.25"))

    def test_a_task_that_hangs_is_stopped_and_the_night_goes_on(self):
        (self.fake / "mode").write_text("hang")
        done = self.night("--limit-min", "0.02")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual({r["status"] for r in self.ledger().values()}, {"stopped at the 0.02-minute limit"})
        self.assertEqual({r["measured"] for r in self.ledger().values()}, {"0"})

    def test_no_task_starts_on_a_machine_that_cannot_grade_it(self):
        (self.fake / "docker").write_text("#!/bin/sh\n[ \"$1\" = info ] && exit 0\necho 'docker endpoint for \"default\" not found' >&2; exit 1\n")
        done = self.night()
        self.assertEqual(done.returncode, 1)
        self.assertIn('stopped before task-a: docker context inspect: docker endpoint for "default" not found', done.stdout)
        self.assertFalse((self.tmp / "batch" / "results.csv").exists())

    def test_a_local_judge_is_recorded_by_its_own_name(self):
        class Models(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "gemma-4-26b"}]}')

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Models)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        (self.tmp / "proxy.cfg").write_text(f"JUDGE_BASE_URL=http://host.docker.internal:{server.server_port}/v1\n")
        self.night()
        self.assertEqual(self.ledger()["task-c"]["judge"], "gemma-4-26b (local)")      # results.json says "j"
        self.assertEqual(self.ledger()["task-a"]["judge"], "")                         # graded by scripts


if __name__ == "__main__":
    unittest.main()
