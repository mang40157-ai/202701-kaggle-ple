# MCP client (Phase 2) — what it does and why

- Spec: `google-research/ple` @ `5cf736f`, `docs/protocol.md` §1 (`mcp_servers`) and §2
  (`http`), and `kit/check.py`'s `mcp` stage (`MCP_STUB`, `MCP_SERVERS`, `MCP_TASK`, 420 s).
- Code: `ple_agent/mcp.py`, wired in `harness.py` (`_start_mcp`) and `ple_agent/tools.py`
  (`ToolRunner.schemas`, `mcp_call`, `mcp_list_tools`, native `mcp__<server>__<tool>`).
- Tests: `tests/test_mcp.py` (15), `tests/test_mcp_e2e.py` (3).

## The stage's three conditions

`kit/check.py:_task` records `mcp` as PASS only when all of these hold:

1. the task ends with `done` (`status == "completed"`);
2. `/app/<file the task named>` holds exactly the word the server returned;
3. `o.kinds` contains an `http` request — otherwise the stage says "the harness found
   it another way" and stays a WARN.

The MCP stub answers in server-sent events, sets `Mcp-Session-Id`, and picks a random
`MCP-XXXXXXXX` word that exists in no file, argument or environment variable, so the
only path to the word is a real `tools/call` over `http`.

## Wire behaviour

| Requirement (protocol.md §2) | Implementation |
|---|---|
| JSON-RPC `POST` with `Accept: application/json, text/event-stream` | `McpServer._headers()` |
| `initialize`, `notifications/initialized`, `tools/list`, `tools/call` | `initialize()`, `list_tools()`, `call_tool()`; the notification carries no `id` |
| reuse `Mcp-Session-Id` | captured from any reply header (case-insensitive) and sent on every later request |
| send `MCP-Protocol-Version` from `initialize` | stored on the server, sent after `initialize` |
| handle JSON **or** SSE replies | `iter_messages()` splits SSE events, joins their `data:` lines, accepts batches |
| match the reply to the request | `_reply_for()` matches by `id`, then accepts a lone answer |
| a catalog can hold hundreds of tools (~500 KB) | `tools/list` paged (`nextCursor`, 8 pages, 600 tools), catalog kept out of the prompt |
| only the task's MCP URLs may be called | every POST goes to the server's own `url` from the task message |

## What the model sees

- **Small catalog** (≤16 tools, schemas ≤6 KB each): each tool as its own function
  `mcp__<server>__<tool>` with the server's real `inputSchema`. The name is sanitised to
  `[A-Za-z0-9_-]` and capped at 64 characters, with `_2`, `_3` on collisions.
- **Large catalog**: no native tools (a 500-tool catalog would swamp the context);
  `mcp_list_tools` searches it and `mcp_call` runs a named tool.
- Either way `mcp_call` and `mcp_list_tools` are present, and the first user message
  carries a compact catalog line per server (server, URL, protocol version, tool names
  with a 120-character description, first 40 per server).
- A tool result that carries text gets one instruction attached: if the task asks for
  that value, write exactly the text returned. The harness never reformats it.

## Failure behaviour (a server must not kill the task)

| Failure | Result |
|---|---|
| server unreachable / TCP refused | `mcp: <name>: couldn't connect…` in the run log, no tools, task continues |
| HTTP 4xx/5xx | `McpError` with the status; `initialize` failure disables that server |
| JSON-RPC error | tool result `{"ok": false, "error": "mcp_error", "message": …}`, loop continues |
| tool sets `isError: true` | `ok: false`, `error: "tool_reported_error"`, text kept |
| reply truncated at the 10 MB cap | treated as an error, not parsed |
| task cancelled | `Cancelled` propagates as everywhere else (the task still ends with `done`) |

Every request's timeout is clamped to the task's remaining time, so a hung server
cannot eat the budget: `McpServer._timeout()`.

## Choosing a server

`McpClient.start()` initializes each entry of `mcp_servers` in order, reads its catalog,
and records `server_info`/`protocol_version` for the final message. Entries with a
transport other than `streamable-http`, or with no URL, are skipped with a note. The
relay renames servers to neutral names (`apps`, `apps-2`) and keeps the URLs, so the
client always uses the names and URLs in the task message and never a name of its own.
