import json

from openai import OpenAI
from rich.console import Console

from agent_cli.config import MODEL
from agent_cli.retry import call_with_retries
from agent_cli.tools import TOOL_MAP, TOOL_SCHEMAS, truncate_result

console = Console()
_client = OpenAI()

# Subagents get a tighter leash than the parent: fewer steps, because they
# exist to finish ONE focused task, not to hold a long conversation.
SUBAGENT_MAX_ITERATIONS = 10

SUBAGENT_SYSTEM_PROMPT = (
    "You are a focused subagent spawned by a parent agent to complete ONE "
    "specific task. You have your own fresh context and cannot see the parent's "
    "conversation, so the task description is all you know. Work autonomously "
    "with the tools you have, then reply with a single clear, self-contained "
    "summary of what you found or did. Be concise — the parent only ever sees "
    "your final message, never your intermediate steps."
)

# What a subagent may use if the parent doesn't say. Read-only by default so a
# delegated 'go explore' task can't quietly change files without the human ever
# being asked (subagent tool calls skip the parent's approval prompt).
_DEFAULT_SUBAGENT_TOOLS = ["read_file", "list_files", "search_files"]

# A subagent never gets these: spawn_subagent would let it recurse forever, and
# planning is the parent's job, not a delegate's.
_FORBIDDEN_SUBAGENT_TOOLS = {"spawn_subagent", "present_plan"}


def run_subagent(task: str, tools: list | None = None) -> str:
    """Run one delegated task in a fresh agent loop and return only its final
    text. Its message history is entirely separate from the parent's, so the
    verbose tool calls it makes never pollute the parent's context."""
    allowed = tools if tools else _DEFAULT_SUBAGENT_TOOLS
    allowed = [t for t in allowed if t in TOOL_MAP and t not in _FORBIDDEN_SUBAGENT_TOOLS]
    schemas = [s for s in TOOL_SCHEMAS if s["function"]["name"] in allowed]

    messages = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    console.print(f"[blue]  ↳ subagent started:[/blue] [dim]{task[:80]}[/dim]")

    for _ in range(SUBAGENT_MAX_ITERATIONS):
        kwargs = {"model": MODEL, "messages": messages}
        if schemas:
            kwargs["tools"] = schemas
            kwargs["tool_choice"] = "auto"
        response = call_with_retries(lambda: _client.chat.completions.create(**kwargs))
        msg = response.choices[0].message

        # No tool calls means the model is done — this text is the report home.
        if not msg.tool_calls:
            console.print("[blue]  ↳ subagent finished[/blue]")
            return msg.content or "(subagent returned no output)"

        # Rebuild the assistant message by hand (same shape the parent uses) so
        # we don't push provider-specific null fields back into the next call.
        assistant_entry: dict = {"role": "assistant", "content": msg.content}
        assistant_entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
        messages.append(assistant_entry)

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments)
                result = TOOL_MAP[fn_name](**fn_args)
            except Exception as e:  # noqa: BLE001 — surface any tool error to the model
                result = f"ERROR: {fn_name} failed: {e}"
            console.print(f"[dim blue]    subagent → {fn_name}[/dim blue]")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": truncate_result(result),
            })

    return (
        f"Subagent stopped after its {SUBAGENT_MAX_ITERATIONS}-step limit without "
        "finishing. Consider giving it a smaller, more specific task."
    )
