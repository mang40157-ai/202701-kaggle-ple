"""Tool catalogue and dispatcher.

Nine tools with a fixed contract, plus the task's MCP tools when it has any:

* four work on the task container through the protocol - `exec`, `read_file`,
  `write_file`, `list_files`;
* five are deterministic and run inside the serve container - `parse_input`,
  `convert_units`, `calculate`, `check_constraints`, `lookup_reference`;
* the MCP tools come from the task's `mcp_servers` (ple_agent/mcp.py): a small
  catalog is offered directly (`mcp__<server>__<tool>`), and everything is
  reachable through `mcp_call`, with `mcp_list_tools` to search a large catalog.

A tool never returns a guess: an unknown unit, an unparsable expression, a
missing file, an unverifiable citation, a failed command and an MCP server that
cannot answer all come back as an explicit error or `unverified` so the loop can
react to it.
"""

from __future__ import annotations

import json
import os
import posixpath
from typing import Any

from . import calc as calculate_module
from . import constraints as constraints_module
from . import guard
from . import parse as parse_module
from . import reference as reference_module
from . import units as unit_table
from . import vision
from .mcp import McpClient, McpError
from .protocol import Cancelled, TaskError

# 2026-12-27 P0-4a: P0-3 smoke call 10 printed one large exec result and call 11 carried +5,130
# input tokens; with the proxy's NUM_CTX 32,768 the context was exhausted at call 20 (32,136 in,
# 629 out cut by length). Cap every tool result at 4,500 chars (head + tail kept) so the context
# lasts through the write-and-fix steps that follow the write gate.
# A profile with a larger window raises it (ple_agent/profile.py).
MAX_TOOL_RESULT_CHARS = max(2_500, int(os.environ.get("PLE_MAX_TOOL_RESULT_CHARS") or 4_500))
MAX_LOOKUP_FILES = 4
MAX_LOOKUP_BYTES = 1_000_000

# Binary and office container formats are never loaded into the prompt as text.
# On the first dev smoke run (wind-diaphragm-shear, 2026-12-20) read_file handed the
# agent the raw ZIP bytes of an .xlsx decoded as U+FFFD, and the next model call
# failed with a server 500. read_file now refuses these formats and points at
# `exec` + python3 (openpyxl / pandas / pypdf / zipfile) instead.
BINARY_EXTENSIONS = frozenset({
    # office documents and spreadsheets
    ".xlsx", ".xlsm", ".xlsb", ".xls", ".ods", ".docx", ".docm", ".doc", ".odt",
    ".pptx", ".pptm", ".ppt", ".odp", ".pdf",
    # archives
    ".zip", ".7z", ".rar", ".gz", ".tgz", ".bz2", ".xz", ".tar", ".zst",
    # images, audio, video
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico", ".heic",
    ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".mov", ".avi", ".mkv", ".webm",
    # executables and libraries
    ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".pyo", ".whl", ".jar",
    # binary data and CAD containers
    ".sqlite", ".sqlite3", ".db", ".parquet", ".feather", ".npy", ".npz",
    ".pkl", ".pickle", ".h5", ".hdf5", ".mat", ".dwg", ".rvt", ".skp", ".3dm",
})


def binary_extension(path: str) -> str:
    """Returns the lower-case extension when `path` names a binary/office format, else ""."""
    name = posixpath.basename(str(path or "").replace("\\", "/").strip().strip("\"'"))
    ext = posixpath.splitext(name)[1].lower()
    return ext if ext in BINARY_EXTENSIONS else ""


def looks_binary_text(text: str) -> bool:
    """True when text decoded from a file still shows binary: NUL bytes, ZIP/PDF magic,
    or a flood of U+FFFD replacement characters (>= 10% of the sample)."""
    if not text:
        return False
    sample = text[:4000]
    if "\x00" in sample or sample.startswith(("PK\x03\x04", "PK\x05\x06", "%PDF-")):
        return True
    replacement = sample.count("\ufffd")
    return replacement >= 16 and replacement * 10 >= len(sample)


def _binary_refusal(path: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": "binary_file",
        "path": path,
        "message": (
            f"{path} is a binary file, not text: read_file does not load binary content into the prompt. "
            "Use `exec` with python3 instead - openpyxl or pandas for .xlsx/.xls/.xlsm, pypdf for .pdf, "
            "zipfile or `unzip -p` for .zip/.docx/.pptx - and print only the rows or fields you need "
            "(or write a .csv/.txt and read that). Do not call read_file on it again."
        ),
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a bash command inside the task container, in the task workdir. "
                           "Each call is a fresh subshell: files persist, cd and exports do not.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the task container. Paths may be absolute or relative to the workdir. "
                           "Binary files (.xlsx, .xls, .pdf, .zip, .docx ...) are refused with an error: extract them "
                           "with `exec` and python3 (openpyxl, pandas, pypdf, zipfile) instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_bytes": {"type": "integer", "description": "Refuse files larger than this (default 2000000)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a deliverable file in the task container. Creates parent directories. "
                           "Content is written exactly as given.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean", "description": "Append instead of replacing (default false)."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory in the task container, with sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory (default the task workdir)."},
                    "depth": {"type": "integer", "description": "How deep to walk (default 2, max 4)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "parse_input",
            "description": "Deterministically extract quantities with units, constraint sentences, code citations "
                           "and deliverable paths from text. Use it before planning, and on provided documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to parse."},
                    "path": {"type": "string", "description": "Instead of text, a file in the task container to read and parse."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a value between engineering units with an exact, fixed factor table. "
                           "Unknown units, dimension mismatches and temperatures below absolute zero are errors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression safely and recompute it a second way. "
                           "Numbers may come from variables. Report a value only after this tool confirms it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "e.g. (12*4.4482216152605)/0.00064516"},
                    "variables": {"type": "object", "description": "Name to number, usable in the expression."},
                    "digits": {"type": "integer", "description": "Round the reported value to this many decimals."},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_constraints",
            "description": "Deterministically check an answer: unit/dimension consistency of every written equality, "
                           "cited clause values against the local reference table, and force/moment closure. "
                           "Returns violations and items it could not verify.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Answer text to scan."},
                    "checks": {
                        "type": "array",
                        "description": "Explicit comparisons.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "lhs": {"type": "object", "properties": {"value": {"type": "number"}, "unit": {"type": "string"}}},
                                "relation": {"type": "string", "enum": ["<=", ">=", "==", "<", ">"]},
                                "rhs": {"type": "object", "properties": {"value": {"type": "number"}, "unit": {"type": "string"}}},
                            },
                            "required": ["lhs", "relation", "rhs"],
                        },
                    },
                    "equilibrium": {
                        "type": "object",
                        "description": "Sum of forces/moments to check against zero.",
                        "properties": {
                            "fx": {"type": "number"}, "fy": {"type": "number"}, "fz": {"type": "number"},
                            "mx": {"type": "number"}, "my": {"type": "number"}, "mz": {"type": "number"},
                            "tolerance": {"type": "number"}, "unit": {"type": "string"},
                        },
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_reference",
            "description": "Find an exact passage in the provided task documents (with file and line numbers), and "
                           "compare it with the local code table. There is no web access: an item that cannot be found "
                           "comes back unverified, and must not be cited as confirmed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Files to search. Default: the files found at the task start.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


VIEW_IMAGE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": "Look at a picture: an image file or one page of a PDF (a drawing, a figure, a scanned "
                       "page with no text layer). Look at the whole sheet first, then pass a region to read "
                       "small text, dimensions and symbols.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "page": {"type": "integer", "description": "PDF page or image frame, from 1 (default 1)."},
                "region": {
                    "type": "array", "items": {"type": "number"},
                    "description": "[left, top, right, bottom] as fractions 0-1 of the sheet, from its top left.",
                },
            },
            "required": ["path"],
        },
    },
}


MCP_GENERIC_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Call a tool on one of the task's MCP servers. Use this for any MCP tool that is "
                           "not offered as its own tool, and for a tool you found with mcp_list_tools. "
                           "Returns the tool's text; when the task asks for a value a tool returns, "
                           "use exactly what comes back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "MCP server name from the task's list."},
                    "tool": {"type": "string", "description": "Tool name on that server."},
                    "arguments": {
                        "type": "object",
                        "description": "Arguments for the tool, matching its input schema.",
                    },
                },
                "required": ["server", "tool"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_tools",
            "description": "Search the task's MCP tool catalog by name or description. Use it when the tool "
                           "you need is not already offered as its own tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Words to match in a tool name or description."},
                    "server": {"type": "string", "description": "Limit to one MCP server."},
                    "limit": {"type": "integer", "description": "How many tools to return (default 20, max 60)."},
                },
                "required": [],
            },
        },
    },
]


class ToolRunner:
    """Executes tool calls and records what happened for the final message."""

    def __init__(self, session: Any, default_paths: list[str] | None = None,
                 mcp: McpClient | None = None, project_root: str | None = None):
        self.session = session
        self.default_paths = list(default_paths or [])
        self.mcp = mcp
        self.project_root = project_root or getattr(session, "workdir", "/") or "/"
        self.calls: list[str] = []
        self.errors: list[str] = []
        self.vision = env_int("PLE_VISION", 0) > 0

    def _resolve(self, path: str) -> str:
        """Relative paths resolve against the task root (the project directory the task names).

        2026-12-22: session workdir is /filesystem but the task says "You are working in
        /filesystem/<project>" and names output/submission.zip relative to it. Writing
        output/... to /filesystem/output/ never reached the grader's path.
        """
        if not path:
            return path
        if path.startswith("/"):
            return path
        return posixpath.normpath(posixpath.join(self.project_root or "/", path))

    def _in_root(self, command: str) -> str:
        """Runs a shell command from the task root so relative paths match the file tools."""
        root = self.project_root
        workdir = getattr(self.session, "workdir", None) or "/"
        if root and root != workdir:
            return "cd " + _shell_quote(root) + " && " + command
        return command

    def schemas(self) -> list[dict[str, Any]]:
        """The tool schemas for this task's model calls."""
        own = list(TOOL_SCHEMAS) + ([VIEW_IMAGE_SCHEMA] if self.vision else [])
        if self.mcp is None or not self.mcp.servers:
            return own
        return own + self.mcp.schemas() + MCP_GENERIC_SCHEMAS

    # ------------------------------------------------------------- dispatch
    async def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(name)
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None and self.mcp is not None and self.mcp.tool_by_native(name) is not None:
            handler = self._tool_mcp_native
        if handler is None:
            return {"ok": False, "error": "unknown_tool", "message": f"no such tool: {name}"}
        try:
            if handler == self._tool_mcp_native:
                return await handler(name, arguments or {})
            result = await handler(arguments or {})
        except Cancelled:
            raise
        except (TaskError, unit_table.UnitError, calculate_module.CalcError, guard.GuardError,
                McpError) as exc:
            message = getattr(exc, "message", str(exc))
            self.errors.append(f"{name}: {message}")
            payload = exc.as_dict() if hasattr(exc, "as_dict") else {"ok": False, "error": type(exc).__name__}
            payload.setdefault("message", message)
            return payload
        except Exception as exc:  # a tool must never kill the loop
            self.errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return {"ok": False, "error": "tool_failed", "message": f"{type(exc).__name__}: {exc}"}
        return result

    # ---------------------------------------------------------------- tools
    async def _tool_exec(self, args: dict[str, Any]) -> dict[str, Any]:
        command = str(args.get("command") or "").strip()
        if not command:
            return {"ok": False, "error": "empty_command", "message": "command is required"}
        guard.check_command(command)
        timeout = int(args.get("timeout_sec") or 120)
        result = await self.session.exec(self._in_root(command), timeout_sec=timeout)
        output = result["output"]
        clipped = len(output) > MAX_TOOL_RESULT_CHARS
        if clipped:
            output = _clip(output, MAX_TOOL_RESULT_CHARS - 1000)
        payload = {"ok": result["exit_code"] == 0, **{**result, "output": output}}
        if clipped or result["truncated"]:
            payload["output_truncated"] = True
            payload["note"] = (
                "output was cut for length; do not re-run the same command. Print only the rows/columns "
                "you need (grep, head, the csv module, a cell range) — or write the full output to a file "
                "and print only a short summary of it."
            )
        return payload

    async def _tool_read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(str(args.get("path") or "").strip())
        if not path:
            return {"ok": False, "error": "missing_path", "message": "path is required"}
        guard.check_path(path, self.session.workdir, tool="read_file")
        if binary_extension(path):
            return _binary_refusal(path)
        max_bytes = int(args.get("max_bytes") or 2_000_000)
        text = await self.session.read_text(path, max_bytes=max_bytes)
        if looks_binary_text(text):
            return _binary_refusal(path)
        payload = {"ok": True, "path": path, "bytes": len(text.encode())}
        if len(text) > MAX_TOOL_RESULT_CHARS:
            payload["output_truncated"] = True
            payload["note"] = (
                "file is longer than one tool result (head and tail kept, middle cut): do not ask for it "
                "whole again. Print only the lines/columns you need with exec (grep -n, sed -n 'START,ENDp'), "
                "or parse it with python3 and save the full output to a file and print a short summary."
            )
        payload["content"] = _clip(text, MAX_TOOL_RESULT_CHARS - 1000)
        return payload

    async def _tool_view_image(self, args: dict[str, Any]) -> dict[str, Any]:
        """The picture travels under `image`; the loop takes it out of the JSON result."""
        if not self.vision:
            return {"ok": False, "error": "no_pictures",
                    "message": "this model endpoint takes no pictures: read the file with code instead"}
        path = self._resolve(str(args.get("path") or "").strip())
        if not path:
            return {"ok": False, "error": "missing_path", "message": "path is required"}
        guard.check_path(path, self.session.workdir, tool="view_image")
        data = await self._read_whole(path)
        try:
            seen = vision.render(data, args.get("page") or 1, args.get("region"))
        except vision.VisionError as exc:
            return {"ok": False, "error": "cannot_render", "message": str(exc)}
        return {"ok": True, "path": path, "page": int(args.get("page") or 1), "pages": seen["pages"],
                "width": seen["width"], "height": seen["height"], "image": seen["data_uri"],
                "note": "the picture is in the next message"}

    async def _read_whole(self, path: str) -> bytes:
        """One read returns at most 10 MB (docs/protocol.md), so a larger file comes in parts."""
        first = await self.session.read_bytes(path)
        if not first["truncated"]:
            return first["data"]
        folder = "/tmp/.ple_view"
        await self.session.exec(
            f"rm -rf {folder} && mkdir -p {folder} && split -b 8000000 -d -a 3 {_shell_quote(path)} {folder}/p",
            timeout_sec=120)
        parts = []
        for index in range(int(first["size"]) // 8_000_000 + 1):
            parts.append((await self.session.read_bytes(f"{folder}/p{index:03d}"))["data"])
        await self.session.exec(f"rm -rf {folder}", timeout_sec=30)
        return b"".join(parts)

    async def _tool_write_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(str(args.get("path") or "").strip())
        if not path:
            return {"ok": False, "error": "missing_path", "message": "path is required"}
        content = args.get("content")
        if content is None:
            return {"ok": False, "error": "missing_content", "message": "content is required (send an empty string for an empty file)"}
        guard.check_path(path, self.session.workdir, tool="write_file")
        size = await self.session.write_text(path, str(content), append=bool(args.get("append")))
        return {"ok": True, "path": path, "bytes": size}

    async def _tool_list_files(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(str(args.get("path") or "").strip() or ".")
        guard.check_path(path, self.session.workdir, tool="list_files")
        depth = max(1, min(int(args.get("depth") or 2), 4))
        command = (
            f"find {_shell_quote(path)} -maxdepth {depth} \\( -type f -o -type l \\) "
            "-printf '%s\\t%s\\n' 2>/dev/null | head -300"
        )
        result = await self.session.exec(command, timeout_sec=60)
        return {"ok": result["exit_code"] == 0, "path": path, "files": result["output"]}

    async def _tool_parse_input(self, args: dict[str, Any]) -> dict[str, Any]:
        text = args.get("text")
        path = self._resolve(str(args.get("path") or "").strip())
        if not text and path:
            guard.check_path(path, self.session.workdir, tool="parse_input")
            if binary_extension(path):
                return _binary_refusal(path)
            text = await self.session.read_text(path)
            if looks_binary_text(text):
                return _binary_refusal(path)
        if not text:
            text = self.session.instruction
        return parse_module.parse_input(str(text))

    async def _tool_convert_units(self, args: dict[str, Any]) -> dict[str, Any]:
        return unit_table.convert(args.get("value"), args.get("from_unit"), args.get("to_unit"))

    async def _tool_calculate(self, args: dict[str, Any]) -> dict[str, Any]:
        variables = args.get("variables") or {}
        if not isinstance(variables, dict):
            return {"ok": False, "error": "bad_variables", "message": "variables must be an object of name to number"}
        digits = args.get("digits")
        return calculate_module.calculate(str(args.get("expression") or ""), variables, digits)

    async def _tool_check_constraints(self, args: dict[str, Any]) -> dict[str, Any]:
        checks = args.get("checks")
        if checks is not None and not isinstance(checks, list):
            return {"ok": False, "error": "bad_checks", "message": "checks must be an array"}
        equilibrium = args.get("equilibrium")
        if equilibrium is not None and not isinstance(equilibrium, dict):
            return {"ok": False, "error": "bad_equilibrium", "message": "equilibrium must be an object"}
        return constraints_module.check_constraints(
            text=str(args.get("text") or ""),
            checks=checks,
            equilibrium=equilibrium,
        )

    async def _tool_lookup_reference(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "missing_query", "message": "query is required"}
        paths = args.get("paths")
        if not isinstance(paths, list) or not paths:
            paths = self.default_paths
        hits: list[dict[str, Any]] = []
        searched: list[str] = []
        for path in list(paths)[:MAX_LOOKUP_FILES]:
            path = self._resolve(str(path))
            try:
                guard.check_path(str(path), self.session.workdir, tool="lookup_reference")
                if binary_extension(str(path)):
                    continue
                text = await self.session.read_text(str(path), max_bytes=MAX_LOOKUP_BYTES)
                if looks_binary_text(text):
                    continue
            except (TaskError, Cancelled, guard.GuardError):
                continue
            searched.append(str(path))
            hits.extend(reference_module.search_text(text, query, path=str(path), limit=3))
        table_hits = reference_module.search(query, limit=3)
        status = "found" if hits else ("table_only" if table_hits else "unverified")
        return {
            "ok": True,
            "status": status,
            "query": query,
            "document_hits": hits[:6],
            "searched_files": searched,
            "table_hits": table_hits,
            "note": "" if hits else (
                "no matching passage in the provided material; use the table only as a cross-check, "
                "and state that the value is unconfirmed" if table_hits else
                "nothing found: do not present this as verified"
            ),
        }

    # ------------------------------------------------------------ MCP tools
    async def _tool_mcp_native(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        tool = self.mcp.tool_by_native(name) if self.mcp is not None else None
        if tool is None:
            return {"ok": False, "error": "unknown_tool", "message": f"no such MCP tool: {name}"}
        return self._mcp_payload(await self.mcp.call(tool.server, tool.name, args))

    async def _tool_mcp_call(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.mcp is None or not self.mcp.servers:
            return {"ok": False, "error": "no_mcp_servers",
                    "message": "this task was given no MCP servers"}
        server = str(args.get("server") or "").strip()
        if not server and len(self.mcp.servers) == 1:
            server = self.mcp.servers[0].name
        tool = str(args.get("tool") or "").strip()
        if not server or not tool:
            return {"ok": False, "error": "missing_argument",
                    "message": "server and tool are both required"}
        arguments = args.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError as exc:
                return {"ok": False, "error": "bad_arguments",
                        "message": f"arguments must be a JSON object: {exc}"}
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "bad_arguments", "message": "arguments must be a JSON object"}
        return self._mcp_payload(await self.mcp.call(server, tool, arguments))

    async def _tool_mcp_list_tools(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.mcp is None or not self.mcp.servers:
            return {"ok": False, "error": "no_mcp_servers",
                    "message": "this task was given no MCP servers"}
        query = str(args.get("query") or "").strip().lower()
        server = str(args.get("server") or "").strip()
        limit = max(1, min(int(args.get("limit") or 20), 60))
        matched: list[dict[str, Any]] = []
        for tool in self.mcp.tools:
            if server and tool.server.lower() != server.lower():
                continue
            haystack = f"{tool.name} {tool.description}".lower()
            if query and not all(word in haystack for word in query.split()):
                continue
            matched.append({"server": tool.server, "name": tool.name,
                            "description": tool.description[:200],
                            "parameters": list((tool.input_schema.get("properties") or {}).keys())[:20]})
        if len(matched) <= 8 and MAX_TOOL_RESULT_CHARS >= 20_000:
            # a narrow search is the model asking how to call the tool: show the whole schema
            for entry in matched:
                entry["input_schema"] = next(t.input_schema for t in self.mcp.tools
                                             if (t.server, t.name) == (entry["server"], entry["name"]))
        payload: dict[str, Any] = {
            "ok": True,
            "total": len(matched),
            "tools": matched[:limit],
            "servers": [s.name for s in self.mcp.servers],
        }
        if len(matched) > limit:
            payload["note"] = f"showing {limit} of {len(matched)}; narrow the query to see the rest"
        if not matched and self.mcp.errors:
            payload["mcp_issues"] = self.mcp.errors[:5]
        return payload

    def _mcp_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Adds the one instruction an MCP result needs to be used correctly."""
        if payload.get("ok") and payload.get("text"):
            payload["note"] = (
                "If the task asks for this value (or a file holding it), write exactly the text "
                "returned, with write_file, at the path the task names."
            )
        return payload

    # -------------------------------------------------------------- helpers
    async def survey(self) -> dict[str, Any]:
        """A cheap look at what the task put in the container before the first model call."""
        listing = ""
        try:
            result = await self.session.exec(
                self._in_root("pwd; echo ---; ls -la; echo ---; find . -maxdepth 3 -type f -printf '%s\\t%p\\n' 2>/dev/null | head -200"),
                timeout_sec=60,
            )
            listing = result["output"]
        except TaskError as exc:
            listing = f"(listing failed: {exc})"
        files = []
        for line in listing.splitlines():
            if "\t" in line and line.split("\t", 1)[0].isdigit():
                files.append(line.split("\t", 1)[1])
        return {"listing": _clip(listing, 6000), "files": files[:60]}


def _clip(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + "\n... [truncated] ...\n" + text[-head:]


def _shell_quote(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


def to_json(value: dict[str, Any]) -> str:
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    # keep both ends: the newest numbers usually sit at the start, the flags at the end
    head = MAX_TOOL_RESULT_CHARS - 2000
    return text[:head] + " ... [json truncated] ... " + text[-2000:]


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
