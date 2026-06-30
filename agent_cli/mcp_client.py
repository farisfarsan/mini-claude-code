"""Connect the agent to MCP servers and expose their tools as normal tools.

MCP (Model Context Protocol) is an open standard that lets an agent pull in
tools from external server processes at runtime instead of hard-coding them.
At startup we read .mcp.json, ask each configured server what tools it offers,
and register those tools into the same TOOL_SCHEMAS / TOOL_MAP the model already
uses — so an MCP tool is indistinguishable from a built-in one to the loop.

The MCP SDK is async but the agent loop is plain synchronous code. Rather than
keep a persistent async session alive from a sync loop (which invites
event-loop and task-scoping headaches), we open a short-lived stdio session per
operation via asyncio.run(). The git_helper / filesystem style servers are
stateless per call, so a fresh connection each time is simple and correct.
"""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_cli import tools as tools_module

DEFAULT_CONFIG_PATH = ".mcp.json"


def _read_config(path: str) -> dict:
    """Return the {server_name: spec} map from an .mcp.json file (Claude's
    format: a top-level "mcpServers" object). Missing file = no servers."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    return data.get("mcpServers", {})


@asynccontextmanager
async def _open(params: StdioServerParameters):
    """Open an initialized MCP session over stdio. Both the transport and the
    session are entered and exited within the same task, which keeps the SDK's
    async cancellation scopes happy."""
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def _alist(params: StdioServerParameters):
    async with _open(params) as session:
        return (await session.list_tools()).tools


async def _acall(params: StdioServerParameters, tool_name: str, arguments: dict):
    async with _open(params) as session:
        return await session.call_tool(tool_name, arguments)


def _content_to_text(result) -> str:
    """Flatten an MCP tool result's content blocks into a single string for the
    model. MCP marks failures with isError instead of raising, so surface that."""
    parts = []
    for block in result.content:
        text = getattr(block, "text", None)
        parts.append(text if text is not None else str(block))
    out = "\n".join(parts).strip()
    if getattr(result, "isError", False):
        return f"ERROR (from MCP tool): {out}"
    return out or "(no output)"


def _make_caller(params: StdioServerParameters, tool_name: str):
    """Build the sync function the agent loop calls. It re-opens a session,
    invokes the remote tool, and returns plain text — same contract as a
    built-in tool."""
    def call(**kwargs) -> str:
        result = asyncio.run(_acall(params, tool_name, kwargs))
        return _content_to_text(result)
    return call


def _to_openai_schema(server: str, tool) -> dict:
    """Translate one MCP tool definition into an OpenAI function schema.
    The registered name is namespaced so two servers can't collide and so a
    tool's origin is obvious in the trace."""
    parameters = dict(tool.inputSchema or {"type": "object", "properties": {}})
    parameters.pop("$schema", None)  # OpenAI doesn't want the meta-schema key
    return {
        "type": "function",
        "function": {
            "name": f"mcp__{server}__{tool.name}",
            "description": tool.description or f"{tool.name} (via MCP server '{server}')",
            "parameters": parameters,
        },
    }


def load_mcp_tools(config_path: str = DEFAULT_CONFIG_PATH, console=None) -> int:
    """Read .mcp.json, connect to each server, and register its tools in place
    on the shared TOOL_SCHEMAS / TOOL_MAP. Returns how many tools were added.

    A server that fails to start is reported and skipped — one bad server must
    not stop the agent from launching."""
    servers = _read_config(config_path)
    added = 0
    for name, spec in servers.items():
        # A "python" server in the config means a local script that needs our
        # dependencies (the mcp SDK). Launch it with the very interpreter the
        # agent runs under so it inherits the same virtualenv, instead of
        # whatever bare `python` happens to be first on PATH.
        command = spec["command"]
        if command in ("python", "python3"):
            command = sys.executable
        params = StdioServerParameters(
            command=command,
            args=spec.get("args", []),
            env=spec.get("env"),
        )
        try:
            mcp_tools = asyncio.run(_alist(params))
        except Exception as e:  # noqa: BLE001 — a broken server shouldn't crash startup
            if console:
                console.print(f"[red]MCP: server '{name}' failed to start: {e}[/red]")
            continue
        for tool in mcp_tools:
            schema = _to_openai_schema(name, tool)
            tools_module.TOOL_SCHEMAS.append(schema)
            tools_module.TOOL_MAP[schema["function"]["name"]] = _make_caller(params, tool.name)
            added += 1
        if console:
            names = ", ".join(t.name for t in mcp_tools)
            console.print(f"[green]MCP: '{name}' → {len(mcp_tools)} tool(s): {names}[/green]")
    return added
