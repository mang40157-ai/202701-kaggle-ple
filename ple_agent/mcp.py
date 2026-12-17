"""MCP client over the serve protocol's `http` request.

The task message may list MCP servers (`mcp_servers`, docs/protocol.md §1). They
are Streamable HTTP JSON-RPC 2.0 endpoints reachable only through the `http`
request: the harness sends `initialize`, `notifications/initialized`,
`tools/list` and `tools/call` as POSTs to the server's own URL and reuses the
`Mcp-Session-Id` and `MCP-Protocol-Version` the server returns (§2, `http`).

Two behaviours matter for a long-horizon task:

* a server may answer in JSON or in server-sent events, and a JSON-RPC batch
  comes back as a batch, so replies are matched by `id` in either shape;
* a task's tool catalog can hold hundreds of tools (~500 KB), so the catalog is
  read in pages, kept out of the prompt, and only a small catalog is offered to
  the model as native tools. Everything else stays reachable through the
  `mcp_call` tool, which names the server and the tool explicitly.

No MCP server is required: an empty `mcp_servers` list builds an empty client
that adds no tools.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .protocol import Cancelled, TaskError

PROTOCOL_VERSION = "2025-06-18"
DEFAULT_TIMEOUT_SEC = 120
MAX_PAGES = 8
MAX_CATALOG_TOOLS = 600
MAX_DESCRIPTION_CHARS = 400
MAX_NATIVE_TOOLS = 16
MAX_NATIVE_SCHEMA_CHARS = 6000
NATIVE_TOOL_PREFIX = "mcp__"
TOOL_NAME_CHARS = 64


class McpError(Exception):
    """A server could not be reached, or answered with a JSON-RPC error."""

    def __init__(self, message: str, status: int | None = None, code: int | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code

    def as_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": "mcp_error", "message": self.message}


@dataclass
class McpTool:
    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    native: str = ""


def _header(headers: Any, name: str, default: str = "") -> str:
    for key, value in (headers or {}).items():
        if str(key).lower() == name.lower():
            return str(value)
    return default


def _parse_json(text: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(text)
    except ValueError:
        return []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return [value] if isinstance(value, dict) else []


def iter_messages(body: bytes, content_type: str = "") -> list[dict[str, Any]]:
    """Returns the JSON-RPC messages in a JSON or server-sent-events body."""
    text = (body or b"").decode("utf-8", errors="replace").strip()
    if not text:
        return []
    looks_sse = "text/event-stream" in (content_type or "").lower() or text.startswith(
        ("event:", "data:", "id:", ":")
    )
    if not looks_sse:
        return _parse_json(text)
    messages: list[dict[str, Any]] = []
    for event in re.split(r"\r?\n\r?\n", text):
        data = [line[5:].lstrip() for line in event.splitlines() if line.startswith("data:")]
        if data:
            messages.extend(_parse_json("\n".join(data)))
    return messages


def _reply_for(messages: list[dict[str, Any]], request_id: str, server: str) -> dict[str, Any]:
    if not messages:
        raise McpError(f"{server}: the reply carried no JSON-RPC message")
    for message in messages:
        if str(message.get("id")) == request_id:
            return message
    # a server that answers a single request may omit or alter the id; one
    # answer alone is that answer, a batch with no match is an error
    answers = [m for m in messages if "result" in m or "error" in m]
    if len(answers) == 1:
        return answers[0]
    raise McpError(f"{server}: no JSON-RPC answer for request {request_id}")


def _result_text(result: Any) -> dict[str, Any]:
    """Flattens an MCP `tools/call` result into text plus a short structure note."""
    if not isinstance(result, dict):
        return {"text": json.dumps(result, ensure_ascii=False)[:20000]}
    is_error = bool(result.get("isError"))
    parts: list[str] = []
    others: list[str] = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "")
        if kind == "text":
            parts.append(str(item.get("text") or ""))
        elif kind in {"image", "audio"}:
            others.append(f"[{kind} content omitted: {item.get('mimeType') or 'binary'}]")
        elif kind == "resource":
            resource = item.get("resource") if isinstance(item.get("resource"), dict) else {}
            text = resource.get("text")
            parts.append(str(text) if text is not None else f"[resource {resource.get('uri') or ''}]")
        else:
            others.append(f"[{kind or 'unknown'} content]")
    structured = result.get("structuredContent")
    payload: dict[str, Any] = {"text": "\n".join(p for p in parts if p).strip()}
    if structured is not None:
        payload["structured"] = structured
    if others:
        payload["other"] = " ".join(others)
    if is_error:
        payload["is_error"] = True
    return payload


class McpServer:
    """One task MCP server: initialize once, then list and call tools."""

    def __init__(self, session: Any, name: str, url: str, transport: str = "streamable-http"):
        self.session = session
        self.name = name or "mcp"
        self.url = url
        self.transport = transport or "streamable-http"
        self.session_id = ""
        self.protocol_version = ""
        self.initialized = False
        self.server_info: dict[str, Any] = {}
        self.requests = 0
        self._ids = itertools.count(1)

    # ---------------------------------------------------------------- transport
    def _timeout(self, requested: int = DEFAULT_TIMEOUT_SEC) -> int:
        try:
            left = self.session.time_left()
        except Exception:
            left = None
        if left is None:
            return requested
        return max(1, min(requested, int(left) - 5))

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    async def _post(self, payload: dict[str, Any], want_reply: bool,
                    timeout_sec: int | None = None) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            result = await self.session.http(
                "POST", self.url, headers=self._headers(), body=body,
                timeout_sec=self._timeout(timeout_sec or DEFAULT_TIMEOUT_SEC),
            )
        except Cancelled:
            raise
        except (TaskError, McpError) as exc:
            raise McpError(f"{self.name}: {getattr(exc, 'message', exc)}") from None
        self.requests += 1
        session_id = _header(result.get("headers"), "Mcp-Session-Id")
        if session_id:
            self.session_id = session_id
        status = int(result.get("status") or 0)
        if not want_reply:
            if status >= 400:
                raise McpError(f"{self.name}: HTTP {status} for a notification", status=status)
            return {}
        if result.get("truncated"):
            raise McpError(f"{self.name}: the reply was truncated by the 10 MB http cap")
        if status >= 400:
            raise McpError(f"{self.name}: HTTP {status} from {self.url}", status=status)
        content_type = _header(result.get("headers"), "Content-Type")
        messages = iter_messages(result.get("body") or b"", content_type)
        if not messages and status in (202, 204):
            messages = []
        reply = _reply_for(messages, str(payload.get("id")), self.name)
        if "error" in reply:
            error = reply.get("error") if isinstance(reply.get("error"), dict) else {}
            raise McpError(
                f"{self.name}: JSON-RPC error {error.get('code')}: {str(error.get('message') or '')[:300]}",
                code=error.get("code") if isinstance(error.get("code"), int) else None,
            )
        return reply.get("result") if isinstance(reply.get("result"), dict) else {}

    # ------------------------------------------------------------------- calls
    async def initialize(self) -> dict[str, Any]:
        request_id = str(next(self._ids))
        result = await self._post({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "ple-verified-harness", "version": "1"},
            },
        }, want_reply=True)
        self.protocol_version = str(result.get("protocolVersion") or PROTOCOL_VERSION)
        if isinstance(result.get("serverInfo"), dict):
            self.server_info = result["serverInfo"]
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                         want_reply=False)
        self.initialized = True
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(MAX_PAGES):
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            request_id = str(next(self._ids))
            result = await self._post({
                "jsonrpc": "2.0", "id": request_id, "method": "tools/list", "params": params,
            }, want_reply=True)
            page = result.get("tools") if isinstance(result.get("tools"), list) else []
            tools.extend(item for item in page if isinstance(item, dict))
            cursor = str(result.get("nextCursor") or "")
            if not cursor or len(tools) >= MAX_CATALOG_TOOLS:
                break
        return tools[:MAX_CATALOG_TOOLS]

    async def call_tool(self, tool: str, arguments: dict[str, Any] | None,
                        timeout_sec: int | None = None) -> dict[str, Any]:
        request_id = str(next(self._ids))
        result = await self._post({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments or {}},
        }, want_reply=True, timeout_sec=timeout_sec)
        payload = _result_text(result)
        payload["server"] = self.name
        payload["tool"] = tool
        return payload


def _native_name(server: str, tool: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{server}__{tool}").strip("_") or "tool"
    name = NATIVE_TOOL_PREFIX + base
    if len(name) > TOOL_NAME_CHARS:
        name = name[:TOOL_NAME_CHARS]
    candidate = name
    index = 2
    while candidate in taken:
        suffix = f"_{index}"
        candidate = name[: TOOL_NAME_CHARS - len(suffix)] + suffix
        index += 1
    taken.add(candidate)
    return candidate


class McpClient:
    """The task's MCP servers, their catalogs, and the tools the model may call."""

    def __init__(self, session: Any, servers: list[dict[str, Any]] | None = None):
        self.session = session
        self.servers: list[McpServer] = []
        self.tools: list[McpTool] = []
        self.errors: list[str] = []
        self.notes: list[str] = []
        for entry in servers or []:
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if not url:
                continue
            transport = str(entry.get("transport") or "streamable-http")
            name = str(entry.get("name") or f"mcp-{len(self.servers) + 1}")
            if transport != "streamable-http":
                self.notes.append(f"{name}: transport {transport} is not streamable-http; skipped")
                continue
            self.servers.append(McpServer(session, name, url, transport))

    # ------------------------------------------------------------------ start
    async def start(self) -> "McpClient":
        """Initializes every server and reads its catalog, never raising."""
        for server in self.servers:
            try:
                await server.initialize()
                catalog = await server.list_tools()
            except Cancelled:
                raise
            except McpError as exc:
                self.errors.append(exc.message)
                continue
            except Exception as exc:  # a broken server must not end the task
                self.errors.append(f"{server.name}: {type(exc).__name__}: {exc}")
                continue
            for item in catalog:
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                schema = item.get("inputSchema")
                self.tools.append(McpTool(
                    server=server.name,
                    name=name,
                    description=str(item.get("description") or "")[:MAX_DESCRIPTION_CHARS],
                    input_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
                ))
        self._assign_native_names()
        return self

    def _assign_native_names(self) -> None:
        """Small catalogs get native tools; large ones stay behind `mcp_call`."""
        if not self.tools:
            return
        size = sum(len(json.dumps(tool.input_schema, ensure_ascii=False)) for tool in self.tools)
        small_schemas = all(
            len(json.dumps(tool.input_schema, ensure_ascii=False)) <= MAX_NATIVE_SCHEMA_CHARS
            for tool in self.tools
        )
        if len(self.tools) > MAX_NATIVE_TOOLS or size > MAX_NATIVE_SCHEMA_CHARS * MAX_NATIVE_TOOLS or not small_schemas:
            self.notes.append(
                f"{len(self.tools)} MCP tools: offered through mcp_call only (too many for direct tools)"
            )
            return
        taken: set[str] = set()
        for tool in self.tools:
            tool.native = _native_name(tool.server, tool.name, taken)

    # ------------------------------------------------------------------- calls
    def server(self, name: str) -> McpServer | None:
        for server in self.servers:
            if server.name == name:
                return server
        lowered = (name or "").strip().lower()
        for server in self.servers:
            if server.name.lower() == lowered:
                return server
        return None

    def tool(self, name: str) -> McpTool | None:
        for tool in self.tools:
            if tool.name == name:
                return tool
        lowered = (name or "").strip().lower()
        for tool in self.tools:
            if tool.name.lower() == lowered:
                return tool
        return None

    def tool_by_native(self, native: str) -> McpTool | None:
        for tool in self.tools:
            if tool.native and tool.native == native:
                return tool
        return None

    async def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None,
                   timeout_sec: int | None = None) -> dict[str, Any]:
        target = self.server(server)
        if target is None:
            known = ", ".join(s.name for s in self.servers) or "none"
            return {"ok": False, "error": "unknown_mcp_server",
                    "message": f"no MCP server named {server!r} (known: {known})"}
        entry = self.tool(tool)
        if entry is not None and entry.server != target.name:
            return {"ok": False, "error": "tool_on_other_server",
                    "message": f"{tool!r} belongs to the MCP server {entry.server!r}, not {target.name!r}"}
        try:
            payload = await target.call_tool(tool, arguments, timeout_sec=timeout_sec)
        except Cancelled:
            raise
        except McpError as exc:
            return {"ok": False, "error": "mcp_error", "message": exc.message,
                    "server": target.name, "tool": tool}
        out: dict[str, Any] = {"ok": not payload.get("is_error"), "server": payload["server"],
                               "tool": payload["tool"]}
        for key in ("text", "structured", "other", "is_error"):
            if key in payload:
                out[key] = payload[key]
        if payload.get("is_error"):
            out["error"] = "tool_reported_error"
            out["message"] = payload.get("text") or "the tool reported an error"
        return out

    # ----------------------------------------------------------------- schemas
    def schemas(self) -> list[dict[str, Any]]:
        """Native tool schemas for the small-catalog case (never the generic pair)."""
        schemas = []
        for tool in self.tools:
            if not tool.native:
                continue
            description = f"[MCP {tool.server}] {tool.description or tool.name}"
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.native,
                    "description": description[:1024],
                    "parameters": _clean_schema(tool.input_schema),
                },
            })
        return schemas

    # ------------------------------------------------------------------- text
    def catalog_text(self, limit: int = 2400) -> str:
        """A compact catalog for the first user message."""
        if not self.servers:
            return "none"
        lines: list[str] = []
        for server in self.servers:
            tools = [tool for tool in self.tools if tool.server == server.name]
            head = f"- {server.name} ({server.url}): {len(tools)} tool(s)"
            if server.protocol_version:
                head += f", MCP {server.protocol_version}"
            lines.append(head)
            for tool in tools[:40]:
                description = re.sub(r"\s+", " ", tool.description).strip()
                lines.append(f"  · {tool.name}" + (f" — {description[:120]}" if description else ""))
            if len(tools) > 40:
                lines.append(f"  · … {len(tools) - 40} more (use mcp_list_tools with a query)")
        if not self.tools:
            lines.append("- (no tools were listed; see the MCP issues below)")
        for error in self.errors:
            lines.append(f"- MCP issue: {error}")
        text = "\n".join(lines)
        return text if len(text) <= limit else text[: limit - 40] + "\n… (catalog truncated)"


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A JSON Schema a model accepts: an object with named properties."""
    if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict):
        return {"type": "object", "properties": {}}
    cleaned = dict(schema)
    cleaned["type"] = "object"
    cleaned.setdefault("properties", {})
    return cleaned
