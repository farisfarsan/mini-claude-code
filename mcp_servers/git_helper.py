"""A small MCP server exposing read-only git inspection tools over stdio.

Run directly (`python mcp_servers/git_helper.py`) and it speaks the Model
Context Protocol on stdin/stdout. The agent points at it via .mcp.json and
picks up these tools dynamically at startup — no agent code changes needed to
add a new capability. That decoupling is the whole point of MCP.

Everything here is read-only (status/log/diff/blame); the server never mutates
a repository, so it is safe to expose.
"""

import subprocess

from mcp.server.fastmcp import FastMCP

# Quiet the per-request INFO logging so it doesn't bleed into the agent's
# console (the server's stderr is inherited by the parent).
mcp = FastMCP("git_helper", log_level="WARNING")


def _git(repo: str, *args: str) -> str:
    """Run one git command in `repo` and return its combined output.

    Errors are returned as text (not raised) so the model sees git's own
    message — e.g. 'not a git repository' — and can correct itself."""
    try:
        result = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return "ERROR: git command timed out after 15 seconds."
    except FileNotFoundError:
        return "ERROR: git is not installed or not on PATH."
    out = (result.stdout + result.stderr).strip()
    return out or "(no output)"


@mcp.tool()
def git_status(repo: str = ".") -> str:
    """Show the working-tree status (branch + changed files) of a git repo."""
    return _git(repo, "status", "--short", "--branch")


@mcp.tool()
def git_log(repo: str = ".", count: int = 10) -> str:
    """Show the most recent commits as a compact one-line-per-commit history."""
    return _git(repo, "log", f"-{max(1, count)}", "--oneline")


@mcp.tool()
def git_diff(repo: str = ".", path: str = "") -> str:
    """Show unstaged changes in the repo, optionally limited to one path."""
    args = ["diff"]
    if path:
        args += ["--", path]
    return _git(repo, *args)


@mcp.tool()
def git_blame(repo: str = ".", path: str = "") -> str:
    """Show line-by-line authorship for a single file (requires `path`)."""
    if not path:
        return "ERROR: git_blame requires a 'path' to a file."
    return _git(repo, "blame", "--", path)


if __name__ == "__main__":
    mcp.run()  # defaults to the stdio transport
