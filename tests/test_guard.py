"""Fair-play guard tests: the harness may not reach its own tree or artifacts."""

import unittest
from pathlib import Path

from ple_agent import guard


class PathGuardTest(unittest.TestCase):
    def test_evaluation_harness_root_is_blocked(self):
        for path in ("/opt/harness", "/opt/harness/src/serve.py", "/opt/harness/artifacts/run.json"):
            with self.assertRaises(guard.GuardError):
                guard.check_path(path, "/app")

    def test_local_repository_root_is_blocked(self):
        root = str(guard.HARNESS_ROOT)
        for path in (root, f"{root}/artifacts/dev/results.json", f"{root}/.git/HEAD"):
            with self.assertRaises(guard.GuardError):
                guard.check_path(path, "/app")

    def test_relative_escape_from_workdir_is_blocked(self):
        # an absolute path that normalises into the harness tree
        with self.assertRaises(guard.GuardError):
            guard.check_path("/opt/harness/../harness/artifacts/x.json", "/app")

    def test_task_workdir_is_allowed_even_with_an_artifacts_folder(self):
        for path in ("/app/work/report.md", "/app/artifacts/beam.csv", "artifacts/beam.csv", "notes.md"):
            guard.check_path(path, "/app")

    def test_guard_error_serialises(self):
        try:
            guard.check_path("/opt/harness/x", "/app")
        except guard.GuardError as exc:
            payload = exc.as_dict()
        else:
            self.fail("the guard did not raise")
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "fair_play_blocked")


class CommandGuardTest(unittest.TestCase):
    def test_command_naming_the_harness_tree_is_blocked(self):
        for command in ("ls /opt/harness", "cat /opt/harness/artifacts/x.json", "find /opt/harness -name '*.py'"):
            with self.assertRaises(guard.GuardError):
                guard.check_command(command)

    def test_local_repository_path_is_blocked(self):
        with self.assertRaises(guard.GuardError):
            guard.check_command(f"grep -r answer {guard.HARNESS_ROOT}/artifacts")

    def test_ordinary_task_commands_are_allowed(self):
        for command in ("ls -la", "python3 calc.py", "cat artifacts/beam.csv", "git status"):
            guard.check_command(command)


if __name__ == "__main__":
    unittest.main()
