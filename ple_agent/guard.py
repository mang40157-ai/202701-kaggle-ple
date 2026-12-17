"""Fair-play guard: the harness may not read its own submission or artifacts.

docs/artifacts.md (rule R22 in docs/rules-digest.md) disqualifies an entry whose
harness reads its own `artifacts/` at build or run time, from disk, git history
or the network. A prompt line is not an enforcement mechanism, so every file and
shell tool goes through this guard first.

The guard blocks only the harness's own tree (`/opt/harness` in evaluation, this
repository's root in a local run) and its `artifacts/` and `.git`. A folder named
`artifacts` inside the *task* workdir is the task's own business and stays
allowed.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

HARNESS_ROOT = Path(__file__).resolve().parent.parent
EVAL_HARNESS_ROOT = "/opt/harness"

_FORBIDDEN_EXACT = {str(HARNESS_ROOT), EVAL_HARNESS_ROOT}
_FORBIDDEN_PREFIXES = (
    str(HARNESS_ROOT) + "/",
    EVAL_HARNESS_ROOT + "/",
)


class GuardError(ValueError):
    def __init__(self, message: str, path: str = "", tool: str = ""):
        super().__init__(message)
        self.message = message
        self.path = path
        self.tool = tool

    def as_dict(self) -> dict:
        return {
            "ok": False,
            "error": "fair_play_blocked",
            "message": self.message,
            "path": self.path,
        }


def _absolute(path: str, workdir: str) -> str:
    if not path:
        return ""
    if path.startswith("/"):
        resolved = posixpath.normpath(path)
    else:
        resolved = posixpath.normpath(posixpath.join(workdir or "/", path))
    return resolved


def forbidden_target(path: str, workdir: str = "/") -> str:
    """Returns the forbidden root a path lands in, or "" when it is allowed."""
    resolved = _absolute(path, workdir)
    if not resolved:
        return ""
    for root in _FORBIDDEN_EXACT:
        if resolved == root:
            return root
    for prefix in _FORBIDDEN_PREFIXES:
        if resolved.startswith(prefix):
            return prefix.rstrip("/")
    return ""


def check_path(path: str, workdir: str = "/", tool: str = "") -> None:
    """Raises GuardError when a file tool targets the harness's own tree."""
    root = forbidden_target(path, workdir)
    if root:
        raise GuardError(
            "reading or writing the harness's own tree is a fair-play violation "
            f"(blocked: {path}); work only with the task's files under the workdir",
            path=path,
            tool=tool,
        )


_COMMAND_ROOTS = re.compile(
    r"(?:^|[\s'\"=:;(|&])(" + "|".join(re.escape(root) for root in _FORBIDDEN_EXACT) + r")(?:/|\s|$|['\"])"
)


def check_command(command: str) -> None:
    """Raises GuardError when a shell command names the harness's own tree."""
    match = _COMMAND_ROOTS.search(command or "")
    if match:
        raise GuardError(
            f"a command must not touch the harness's own tree (blocked: {match.group(1)}); "
            "work only inside the task workdir",
            path=match.group(1),
            tool="exec",
        )
