import os
import sys
from datetime import datetime

from dotenv import load_dotenv

# must run before agent_cli imports so provider keys are available
load_dotenv()

from rich.console import Console
from rich.panel import Panel

from agent_cli import __version__, llm
from agent_cli.agent import SYSTEM_PROMPT, run_turn
from agent_cli.mcp_client import load_mcp_tools
from agent_cli.session import list_sessions, load_session

console = Console()


def _arg_value(flag: str, default: str) -> str:
    """Read the value following a CLI flag, or the default if absent."""
    if flag in sys.argv:
        idx = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default


def _default_provider() -> str:
    """When --provider isn't given, pick whichever provider actually has a key
    configured, so the agent starts instead of erroring on a missing default."""
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "openai"  # fall through to the standard 'missing key' error


def main() -> None:
    if "--list-sessions" in sys.argv:
        list_sessions()
        return

    # Choose the model backend up front so a missing key fails fast and clearly.
    provider = _arg_value("--provider", _default_provider())
    try:
        backend = llm.configure(provider)
    except (ValueError, RuntimeError) as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    if "--resume" in sys.argv:
        idx = sys.argv.index("--resume")
        if idx + 1 >= len(sys.argv):
            console.print("[red]--resume requires a session id argument.[/red]")
            sys.exit(1)
        session_id = sys.argv[idx + 1]
        messages = load_session(session_id)
        console.print(f"[green]Resumed session: {session_id}[/green]")
    else:
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        console.print(f"[dim]New session: {session_id}[/dim]")

    usage = {"input": 0, "output": 0}

    # Pull in any tools exposed by MCP servers listed in .mcp.json. Done before
    # the loop so they're part of the tool set on the very first turn.
    load_mcp_tools(console=console)

    console.print(Panel(f"Mini Claude Code — v{__version__}  (type 'exit' to quit)", style="bold green"))
    console.print(f"[dim]Provider: {backend.describe()}[/dim]")

    plan_mode = False

    while True:
        try:
            user_input = console.input("[bold cyan]you > [/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D / Ctrl-C at the prompt should quit cleanly, not traceback.
            console.print("\n[dim]bye[/dim]")
            break
        if user_input.strip().lower() in ("exit", "quit"):
            console.print("[dim]bye[/dim]")
            break
        if not user_input.strip():
            console.print()  # drop to a fresh line so the next prompt isn't glued on
            continue  # ignore blank lines instead of sending an empty turn to the model

        if user_input.strip().lower() == "/plan":
            plan_mode = not plan_mode
            state = "ON" if plan_mode else "OFF"
            console.print(f"[bold cyan]Plan mode {state}[/bold cyan]")
            continue

        content = user_input
        if plan_mode:
            content = (
                "[PLAN MODE ON] Before doing anything, call present_plan with a "
                "step-by-step plan and wait for approval. Do not edit files or run "
                "commands until the plan is approved.\n\n" + user_input
            )
        messages.append({"role": "user", "content": content})
        messages = run_turn(session_id, messages, usage)


if __name__ == "__main__":
    main()
