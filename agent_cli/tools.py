import atexit
import os
import re
import shutil
import signal
import subprocess
import sys
import uuid

from agent_cli.config import WORKSPACE, MAX_TOOL_RESULT_CHARS

os.makedirs(WORKSPACE, exist_ok=True)

# --- bash sandbox timeout & container cleanup ----------------------------------
# subprocess.run's timeout only kills the *docker client* process; the container
# keeps running on the daemon, so a naive timeout leaks a container every time.
# The fix: name each container, and when the timeout fires `docker kill` it by
# name (and clean any survivors on exit via the hooks below). The subprocess
# timeout is therefore the real limit.
DOCKER_TIMEOUT = 30

# Names of containers we've launched and not yet seen finish. If the agent is
# killed mid-command, the atexit/SIGTERM hooks below `docker kill` whatever is
# still in here so we don't leak orphaned containers.
_running_containers: set[str] = set()


def _kill_container(name: str) -> None:
    """Best-effort force-removal of one container; never raises."""
    try:
        subprocess.run(
            ["docker", "kill", name],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:  # noqa: BLE001 — cleanup must not crash on its own failure
        pass


def _cleanup_containers(*_args) -> None:
    for name in list(_running_containers):
        _kill_container(name)
        _running_containers.discard(name)


def _install_cleanup_hooks() -> None:
    """Run cleanup on normal exit (atexit) and on SIGTERM (e.g. `kill <pid>`),
    so neither a clean quit nor an external kill leaves a container running.
    SIGINT/Ctrl-C is left to Python's default so the interactive prompt still
    behaves; atexit still fires on the way out."""
    atexit.register(_cleanup_containers)

    def _on_sigterm(signum, frame):
        _cleanup_containers()
        sys.exit(128 + signum)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        # Not in the main thread (e.g. some test runners) — atexit still covers us.
        pass


_install_cleanup_hooks()

# Directories we never want to list or search through — noise for the agent.
_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
}


def truncate_result(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    half = MAX_TOOL_RESULT_CHARS // 2
    dropped = len(text) - MAX_TOOL_RESULT_CHARS
    marker = f"\n\n[... truncated {dropped} characters from the middle ...]\n\n"
    return text[:half] + marker + text[-half:]


def _workspace_path(path: str) -> str:
    if path in ("", "."):
        path = ""
    if path.startswith("workspace/") or path.startswith("workspace\\"):
        path = path[len("workspace/"):]
    # realpath resolves symlinks BEFORE we check containment, so a symlink
    # inside the workspace that points outside it can no longer be used to escape.
    full = os.path.realpath(os.path.join(WORKSPACE, path))
    ws = os.path.realpath(WORKSPACE)
    if not (full == ws or full.startswith(ws + os.sep)):
        raise ValueError(f"Path '{path}' escapes the workspace directory.")
    return full


def write_file(path: str, content: str) -> str:
    full = _workspace_path(path)
    parent = os.path.dirname(full)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(full, "w") as f:
        f.write(content)
    return f"Wrote {len(content)} bytes to {full}"


def read_file(path: str) -> str:
    full = _workspace_path(path)
    try:
        with open(full, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"ERROR: file not found: {full}"
    except OSError as e:
        return f"ERROR: could not read {full}: {e}"


def run_bash(command: str) -> str:
    # Unique name so the cleanup hooks can target this exact container.
    name = f"agentcli-{uuid.uuid4().hex[:12]}"
    docker_cmd = [
        "docker", "run", "--rm",
        "--name", name,
        "--network=none",            # no network egress
        "--read-only",               # root filesystem is immutable...
        "--tmpfs=/tmp",              # ...except a throwaway /tmp
        "--memory=256m",             # cap RAM
        "--pids-limit=128",          # cap processes (fork-bomb guard)
        "--cpus=1",                  # cap CPU
        "-v", f"{WORKSPACE}:/work",  # only the workspace is writable
        "-w", "/work",
        "python:3.11-alpine",
        "sh", "-c", command,
    ]
    _running_containers.add(name)
    try:
        result = subprocess.run(
            docker_cmd, capture_output=True, text=True, timeout=DOCKER_TIMEOUT,
        )
        output = result.stdout + result.stderr
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        # The client was killed but the container is still running on the
        # daemon — force-kill it by name so it doesn't outlive the command.
        _kill_container(name)
        return f"ERROR: command timed out after {DOCKER_TIMEOUT} seconds."
    except FileNotFoundError:
        return "ERROR: Docker is not installed or not found in PATH."
    finally:
        _running_containers.discard(name)


def _apply_edit(content: str, old_str: str, new_str: str, replace_all: bool, idx: int) -> str:
    """Apply one find/replace to a string. Raises ValueError with a clear,
    recoverable message if the edit can't be applied safely."""
    count = content.count(old_str)
    if count == 0:
        return _raise_edit(idx, f"text not found: {old_str!r}")
    if count > 1 and not replace_all:
        return _raise_edit(
            idx,
            f"text appears {count} times — add more surrounding context to make it "
            "unique, or set replace_all=true to change every occurrence.",
        )
    return content.replace(old_str, new_str) if replace_all else content.replace(old_str, new_str, 1)


def _raise_edit(idx: int, msg: str) -> str:
    raise ValueError(f"edit #{idx}: {msg}")


def str_replace(path: str, old_str: str, new_str: str) -> str:
    full = _workspace_path(path)
    try:
        with open(full, "r") as f:
            content = f.read()
    except FileNotFoundError:
        return f"ERROR: file not found: {full}"
    except OSError as e:
        return f"ERROR: could not read {full}: {e}"

    try:
        content = _apply_edit(content, old_str, new_str, replace_all=False, idx=1)
    except ValueError as e:
        return f"ERROR: {e}. Nothing was changed."
    with open(full, "w") as f:
        f.write(content)
    return f"Successfully replaced text in {full}."


def multi_edit(path: str, edits: list) -> str:
    """Apply several edits to one file, in order, all-or-nothing.
    If any edit fails, the file is left completely untouched."""
    full = _workspace_path(path)
    try:
        with open(full, "r") as f:
            content = f.read()
    except FileNotFoundError:
        return f"ERROR: file not found: {full}"
    except OSError as e:
        return f"ERROR: could not read {full}: {e}"

    if not edits:
        return "ERROR: no edits provided."

    original = content
    try:
        for i, edit in enumerate(edits, 1):
            if "old_str" not in edit or "new_str" not in edit:
                return f"ERROR: edit #{i} is missing 'old_str' or 'new_str'. Nothing was changed."
            content = _apply_edit(
                content, edit["old_str"], edit["new_str"], edit.get("replace_all", False), i
            )
    except ValueError as e:
        # atomic: a failure anywhere means we write nothing
        return f"ERROR: {e}. No changes were written — fix this edit and resend all edits."

    if content == original:
        return "No changes — the result is identical to the original."
    with open(full, "w") as f:
        f.write(content)
    return f"Applied {len(edits)} edit(s) to {_rel(full)}."


def _rel(full: str) -> str:
    """Path relative to the workspace, for clean agent-facing output."""
    ws = os.path.realpath(WORKSPACE)
    return os.path.relpath(full, ws)


def list_files(path: str = ".", recursive: bool = True, max_entries: int = 200) -> str:
    root = _workspace_path(path)
    if not os.path.exists(root):
        return f"ERROR: path not found: {path}"
    if os.path.isfile(root):
        return _rel(root)

    lines: list[str] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            # prune ignored dirs in place so os.walk doesn't descend into them
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
            for fn in sorted(filenames):
                lines.append(_rel(os.path.join(dirpath, fn)))
                if len(lines) >= max_entries:
                    lines.append(f"... (stopped at {max_entries} entries — narrow the path)")
                    return "\n".join(lines)
    else:
        for entry in sorted(os.listdir(root)):
            if entry in _IGNORE_DIRS:
                continue
            full = os.path.join(root, entry)
            lines.append(entry + ("/" if os.path.isdir(full) else ""))
    return "\n".join(lines) if lines else "(empty directory)"


def search_files(
    pattern: str,
    path: str = ".",
    glob: str | None = None,
    ignore_case: bool = False,
    max_results: int = 100,
) -> str:
    root = _workspace_path(path)
    if not os.path.exists(root):
        return f"ERROR: path not found: {path}"

    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "--line-number", "--no-heading", "--color", "never", "--max-count", "50"]
        if ignore_case:
            cmd.append("--ignore-case")
        if glob:
            cmd += ["--glob", glob]
        cmd += ["--", pattern, root]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return "ERROR: search timed out after 20 seconds."
        if res.returncode not in (0, 1):  # rg returns 1 for "no matches", which is fine
            return f"ERROR: search failed: {res.stderr.strip()}"
        out = res.stdout.replace(root + os.sep, "").replace(os.path.realpath(WORKSPACE) + os.sep, "")
        lines = out.splitlines()
        if not lines:
            return f"No matches for '{pattern}'."
        if len(lines) > max_results:
            extra = len(lines) - max_results
            lines = lines[:max_results] + [f"... ({extra} more matches — refine your pattern)"]
        return "\n".join(lines)

    # Pure-Python fallback when ripgrep isn't installed.
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as e:
        return f"ERROR: invalid regex: {e}"
    results: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIRS]
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            try:
                with open(full, "r", errors="ignore") as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line):
                            results.append(f"{_rel(full)}:{i}:{line.rstrip()}")
                            if len(results) >= max_results:
                                results.append("... (more matches — refine your pattern)")
                                return "\n".join(results)
            except OSError:
                continue
    return "\n".join(results) if results else f"No matches for '{pattern}'."

def spawn_subagent(task: str, tools: list | None = None) -> str:
    """Delegate one self-contained task to a fresh subagent and return only its
    final answer. The subagent runs its own loop with a separate context window,
    so its noisy intermediate tool calls never land in the parent's history.
    Imported lazily to avoid a tools <-> subagent import cycle at startup."""
    from agent_cli.subagent import run_subagent
    return run_subagent(task, tools)


def present_plan(plan: str) -> str:
    """Surface a plan to the user. This is a no-op on the filesystem —
    the actual approval gate is handled in the agent loop, which intercepts
    this tool call before it runs. The return value here is only a fallback."""
    return "Plan presented to user."


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "Text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and return the text contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command inside a sandboxed Docker container and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": (
                "Replace an exact string in a file with new text. "
                "old_str must appear EXACTLY once — add surrounding context to make it unique. "
                "Prefer this over write_file when editing existing files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit"},
                    "old_str": {"type": "string", "description": "Exact text to find (must be unique)"},
                    "new_str": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": (
                "Make several edits to ONE file in a single call, applied in order, all-or-nothing. "
                "Prefer this over str_replace when you need multiple changes, or when the same text "
                "appears more than once. If any edit fails, the file is left unchanged."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit"},
                    "edits": {
                        "type": "array",
                        "description": "Edits applied in order. Later edits can target text created by earlier ones.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {"type": "string", "description": "Exact text to find"},
                                "new_str": {"type": "string", "description": "Replacement text"},
                                "replace_all": {
                                    "type": "boolean",
                                    "description": "Replace every occurrence of old_str (default false).",
                                },
                            },
                            "required": ["old_str", "new_str"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files in the workspace so you can see what exists before reading or editing. "
                "Use this first when exploring an unfamiliar project. Skips noise like .git and __pycache__."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Folder to list. Defaults to the workspace root."},
                    "recursive": {"type": "boolean", "description": "List all nested files (default true)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search file contents across the workspace for a regex pattern (like grep/ripgrep). "
                "Use this to find where something is defined or used — e.g. a function, a config key, "
                "a database connection. Returns matching lines as 'path:line:text'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or plain text to search for"},
                    "path": {"type": "string", "description": "Folder to search in. Defaults to the workspace root."},
                    "glob": {"type": "string", "description": "Optional file filter, e.g. '*.py'"},
                    "ignore_case": {"type": "boolean", "description": "Case-insensitive search (default false)."},
                },
                "required": ["pattern"],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": (
                "Delegate a self-contained subtask to a fresh subagent that has its OWN "
                "separate context window. Use this for noisy, exploratory work — e.g. "
                "'summarize each .py file in src/' or 'find everywhere the database URL is "
                "configured' — so the verbose intermediate steps don't clutter your own "
                "context. The subagent runs autonomously and returns ONLY a final summary "
                "string; you never see its intermediate tool calls, and it cannot spawn "
                "further subagents. Give it one clear, complete task with all the context "
                "it needs, since it cannot see this conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": (
                            "The complete, self-contained task for the subagent. It cannot "
                            "see this conversation, so include every detail it needs."
                        ),
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional tool names the subagent may use, e.g. "
                            "['read_file','list_files','search_files']. Defaults to read-only "
                            "exploration tools."
                        ),
                    },
                },
                "required": ["task"],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "present_plan",
            "description": (
                "Present a step-by-step plan to the user for approval BEFORE making any "
                "changes. Use this when plan mode is on, or whenever a task is non-trivial. "
                "Describe what you intend to do — files you'll create or edit, commands "
                "you'll run, and the order. Do NOT make any changes in the same turn; wait "
                "for the user to approve."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "string",
                        "description": "The full plan as numbered steps, in markdown.",
                    },
                },
                "required": ["plan"],
            },
        },
    },

]

TOOL_MAP = {
    "write_file": write_file,
    "read_file": read_file,
    "run_bash": run_bash,
    "str_replace": str_replace,
    "multi_edit": multi_edit,
    "list_files": list_files,
    "search_files": search_files,
    "spawn_subagent": spawn_subagent,
    "present_plan": present_plan,
}