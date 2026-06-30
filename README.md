# mini-claude-code

A command-line AI agent built from scratch in Python — no LangChain, no frameworks, just the raw tool-use loop. It runs bash, reads and edits files, sandboxes every command in Docker, manages its own context window, and resumes work across sessions.

The point of this project wasn't the LLM. It was understanding how agentic systems actually work underneath the abstractions: the tool-call loop, context management, sandboxing, and the failure modes you only discover by building one.

![demo](docs/demo.gif)

*One session on Groq (`--provider` selects the backend): **plan mode** proposes a plan and waits for approval before writing files, a **subagent** summarizes the project in its own context window, and a tool from a custom **MCP server** reports git status.*

## What it does

- **Tool-use loop** — the agent calls the model, which requests tools; the host executes them and feeds results back, looping until the task is done.
- **Seven core tools** — `run_bash`, `read_file`, `write_file`, `str_replace` (surgical single-match editing), `multi_edit` (several edits to one file, applied in order, all-or-nothing), `list_files` (explore the workspace, skipping noise like `.git`/`__pycache__`), and `search_files` (grep-style content search returning `path:line:text`) — plus `spawn_subagent`, `present_plan`, and any tools pulled in from MCP servers.
- **Permission prompts (human-in-the-loop)** — destructive tools (`run_bash`, `write_file`, `str_replace`, `multi_edit`) ask before they run: `[Y]es / [n]o / [a]lways this session`. Read-only tools pass through, and an "always" choice is remembered for the rest of the session.
- **Docker sandboxing** — every bash command runs in a disposable `python:3.11-alpine` container with no network, a read-only root filesystem, memory/CPU/PID caps, and only the workspace bind-mounted as writable. The agent cannot touch the host filesystem.
- **Tool-result truncation** — large outputs are trimmed head-and-tail (not just the first N chars) so the important parts at both ends survive.
- **Token counting + cost** — running token and cost estimate per turn via tiktoken.
- **Context compaction** — at 80% of the context limit, the conversation is summarized and restarted from the summary, enabling arbitrarily long sessions.
- **Loop cap** — a hard bound on inner-loop iterations prevents runaway execution.
- **Resilient to failures** — transient API errors (rate limits, timeouts, 5xx) are retried with exponential backoff; a hung bash command is killed at the timeout and its container force-removed; `atexit`/SIGTERM hooks clean up so a killed agent never leaves an orphan container.
- **Session persistence** — every turn is saved to disk; `--resume` continues an earlier session, `--list-sessions` shows saved ones.
- **Plan mode** — toggle `/plan` and the agent proposes a numbered plan and waits for approval before touching anything.
- **Subagent dispatch** — `spawn_subagent` delegates a subtask to a fresh agent with its own context window; only its final summary returns, keeping the parent's context clean.
- **MCP integration** — connects to external [Model Context Protocol](#mcp-model-context-protocol) servers listed in `.mcp.json` and registers their tools dynamically, including a bundled `git_helper` server.
- **Provider-agnostic** — one `LLMClient` abstraction, swappable with `--provider openai|groq`; the agent loop is identical across backends.

## Quickstart

### Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) — or plain `pip`
- **Docker**, installed and running — every `run_bash` command executes inside a container
- An API key for **OpenAI** *or* **Groq**

### 1. Clone and install

```bash
git clone https://github.com/farisfarsan/mini-claude-code.git
cd mini-claude-code
uv sync                  # creates .venv and installs dependencies
# no uv? → pip install openai rich python-dotenv tiktoken mcp
```

### 2. Add an API key

```bash
cp .env.example .env
```

Open `.env` and set **one** of these:

```bash
OPENAI_API_KEY=sk-...    # OpenAI  (default provider)
GROQ_API_KEY=gsk_...     # Groq    (run with --provider groq)
```

### 3. Run it

```bash
uv run main.py                   # uses whichever provider has a key
uv run main.py --provider groq   # force Groq
```

At the `you >` prompt, type a request and press Enter. Try:

```
create a fizzbuzz.py and a test for it
```

Type `/plan` to toggle **plan mode** (propose → approve → execute), and `exit` to quit.

### Other commands

```bash
uv run main.py --list-sessions       # list saved sessions
uv run main.py --resume <session-id> # resume an earlier session
```

## Providers

The agent is **provider-agnostic**. A single `LLMClient` base class
([`agent_cli/llm.py`](agent_cli/llm.py)) defines one method the loop calls —
`create()` — and a subclass per provider configures the endpoint, model, and
pricing. Switching is a flag:

```bash
uv run main.py                  # OpenAI (default), needs OPENAI_API_KEY
uv run main.py --provider groq  # Groq, needs GROQ_API_KEY
```

Both providers speak the OpenAI chat-completions format (Groq exposes an
OpenAI-compatible endpoint), so the same tool schemas work unchanged — only the
base URL, key, and model differ. If `--provider` is omitted, the agent picks
whichever provider has a key configured. Add a provider with a different API
(e.g. Anthropic) by writing one more subclass that translates inside `create()`;
the loop never changes.

## Example sessions

**Multi-step file task**

```
you > list the files in the workspace, then create notes.txt with a todo list
→ calling run_bash({'command': 'ls'})
→ calling write_file({'path': 'workspace/notes.txt', ...})
ai  > Done — I listed the workspace and created notes.txt with your todo list.
```

**Surgical edit with self-correction**

```
you > in sample.py, replace "return" with "yield"
→ calling str_replace(old_str="return", ...)
  result: ERROR: old_str appears 2 times. It must be unique.
→ calling read_file(...)
→ calling str_replace(old_str='return "hi there"', ...)   # now unique
ai  > Replaced both occurrences with precise, unique edits.
```

**Permission prompt before a destructive action**

```
you > delete every .log file in the workspace
→ calling run_bash({'command': 'rm *.log'})
  Allow? [Y]es / [n]o / [a]lways this session: n
  ✗ denied by user
ai  > Okay, I won't delete anything. Let me know if you change your mind.
```

**Resume across a restart**

```
$ uv run main.py --resume 20260608-092331
Resumed session: 20260608-092331
you > what's my favorite color?
ai  > Your favorite color is teal.
```

**Delegating to a subagent (separate context)**

```
you > summarize what each .py file in the workspace does
→ calling spawn_subagent({'task': 'Summarize each .py file...'})
  ↳ subagent started: Summarize each .py file...
    subagent → list_files
    subagent → read_file        # the noisy reads stay in the subagent
  ↳ subagent finished
ai  > calc.py adds/subtracts · fizzbuzz.py runs FizzBuzz · primes.py prints primes
```

**Using a tool from an MCP server**

```
you > use git_helper to show the last 2 commits and the branch status
→ calling mcp__git_helper__git_log({'count': 2})
→ calling mcp__git_helper__git_status({})
ai  > Last 2 commits: … · Branch: main, 3 files modified.
```

## MCP (Model Context Protocol)

The agent can pull in tools from external **MCP servers** at startup, on top of
its built-ins. Servers are listed in `.mcp.json` (the same format Claude uses):

```json
{
  "mcpServers": {
    "git_helper": { "command": "python", "args": ["mcp_servers/git_helper.py"] }
  }
}
```

On launch the agent connects to each server over stdio, asks what tools it
offers, and registers them as `mcp__<server>__<tool>` — indistinguishable from a
built-in to the loop. A server that fails to start is reported and skipped.

This repo ships its own server, [`mcp_servers/git_helper.py`](mcp_servers/git_helper.py),
exposing read-only `git_status` / `git_log` / `git_diff` / `git_blame`. Point the
agent at **any** MCP server by adding an entry — e.g. the official filesystem
server:

```json
"filesystem": { "command": "npx",
  "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"] }
```

## Architecture

The core is a tool-agnostic loop. Adding a capability is three steps — write a function, describe it in the tool schema, register it — and the loop never changes.

```
user input
   │
   ▼
┌─────────────────────────────────────────────┐
│  agent loop                                  │
│   call model ──▶ tool calls? ──yes──▶ ask?   │
│        ▲                              │ run   │
│        │                              │ tool  │
│        └────── feed result back ◀─────┘      │
│   no tool calls ──▶ final answer ──▶ exit    │
└─────────────────────────────────────────────┘
   │
   ▼
truncate result · count tokens · compact if >80% · save session
```

Bash execution is isolated:

```
agent's bash command
   │
   ▼
docker run --rm --network=none --read-only --memory=256m --pids-limit=128 --cpus=1 \
       --tmpfs=/tmp -v workspace:/work -w /work python:3.11-alpine sh -c "<command>"
   │
   ▼
output (host filesystem untouched)
```

## The hardest engineering problem

Context compaction was the trickiest part, because it rewrites the conversation history *while the agent loop is actively reading it*. I hit three failure modes in sequence:

1. **Mid-task compaction** — an early version compacted in the middle of a task, and the agent lost track of what it had been asked to do.
2. **Role confusion** — storing the summary under the wrong message role made the model treat its own summary as the new instruction and spiral into talking to itself.
3. **The real culprit** — a stray, duplicated compaction check at the top of the inner loop fired on every iteration, compacting constantly and eating the user's request.

The fix was to compact only at a resting point (after a final answer, between turns), preserve the user's goal explicitly in the summary, and add a hard loop cap so the agent can never run away again regardless of what compaction does.

The lesson generalizes: **when state is mutated mid-loop, *when* you mutate it matters as much as *how*.**

## Why I built this

I wanted to understand how agentic coding tools work without the abstraction layers in the way. So I built one from scratch — the loop, the sandbox, the context management, the persistence — and hit the real problems firsthand: tool-result truncation blowing up the context, compaction interacting badly with loop control, Docker isolation. Reading about these is one thing; debugging them in your own code is another.

## Stack

Python 3.11 · OpenAI & Groq · Docker · MCP · rich · tiktoken
