import json
import os

from openai import APIError
from rich.console import Console

from agent_cli import llm
from agent_cli.context import compact_history, count_tokens, should_compact
from agent_cli.retry import call_with_retries
from agent_cli.session import save_session
from agent_cli.tools import TOOL_MAP, TOOL_SCHEMAS, truncate_result

console = Console()

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "system.md")
with open(_PROMPT_PATH) as _f:
    SYSTEM_PROMPT = _f.read().strip()

MAX_LOOP_ITERATIONS = 15

# How many times to re-request a turn if the provider errors mid-stream
# (e.g. a malformed tool call) — these are usually transient.
STREAM_RETRIES = 3

# Tools that can change the system — these prompt the user before running.
# Read-only tools (read_file, list_files, search_files) are never gated.
REQUIRES_APPROVAL = {"run_bash", "write_file", "str_replace", "multi_edit"}

# Tools the user has chosen to "always" allow, remembered for this session only.
_approved_tools: set[str] = set()


def check_permission(fn_name: str, approvals: set, ask) -> bool:
    """Decide whether a tool call may run.

    Read-only (or already 'always'-approved) tools pass straight through.
    Destructive tools ask the user. `ask` is a callable returning the user's
    raw answer string — it's injected so this logic can be tested without a
    real terminal prompt.
    """
    if fn_name not in REQUIRES_APPROVAL or fn_name in approvals:
        return True
    answer = ask().strip().lower()
    if answer in ("a", "always"):
        approvals.add(fn_name)
        return True
    if answer in ("n", "no"):
        return False
    return True  # default (y / yes / Enter) = allow once


class _PlanStreamer:
    """Streams the `plan` value out of a present_plan tool call's arguments as
    the JSON fragments arrive, so the plan appears token-by-token like normal
    assistant text instead of all at once after the call completes.

    It's fed the *full* accumulated arguments string each time and tracks how
    far it has already consumed, walking a tiny state machine: skip past the
    opening `{... "plan":`, then emit the quoted string value (unescaping JSON
    escapes) until the closing quote.
    """

    _ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/"}

    def __init__(self, console: Console):
        self.console = console
        self.pos = 0            # chars of `arguments` already processed
        self.seen_colon = False  # passed the `"plan":` colon yet?
        self.in_value = False    # inside the opening/closing quotes?
        self.in_escape = False   # previous char was a backslash?
        self.done = False        # hit the closing quote?
        self.header_printed = False

    def feed(self, arguments: str) -> None:
        i, n, out = self.pos, len(arguments), []
        while i < n and not self.done:
            c = arguments[i]
            i += 1
            if not self.in_value:
                if not self.seen_colon:
                    self.seen_colon = c == ":"
                elif c == '"':
                    self.in_value = True
                continue
            if self.in_escape:
                out.append(self._ESCAPES.get(c, c))
                self.in_escape = False
            elif c == "\\":
                self.in_escape = True
            elif c == '"':
                self.done = True
            else:
                out.append(c)
        self.pos = i
        if out:
            if not self.header_printed:
                self.console.print("\n[bold cyan]Proposed Plan[/bold cyan]")
                self.header_printed = True
            self.console.print("".join(out), end="", markup=False, highlight=False)


def stream_response(messages: list):
    """Call the model with streaming on.

    Prints assistant text token-by-token as it arrives, while reassembling
    tool calls (whose name/arguments are delivered in fragments) and the usage
    block (sent in a final chunk thanks to ``include_usage``). Returns the
    reconstructed assistant message as a dict plus the usage object, so the
    caller works the same whether or not the turn produced tool calls.
    """
    # Retry the request itself (rate limits, timeouts) before we start reading
    # the stream — once tokens are flowing it's too late to transparently retry.
    stream = call_with_retries(
        lambda: llm.get().create(
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            stream=True,
            stream_options={"include_usage": True},
        ),
        console=console,
    )

    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}  # index -> {id, name, arguments}
    response_usage = None
    printed_prefix = False
    plan_streamer: _PlanStreamer | None = None

    for chunk in stream:
        if chunk.usage is not None:
            response_usage = chunk.usage
        if not chunk.choices:  # the usage-only chunk carries no choices
            continue
        delta = chunk.choices[0].delta

        if delta.content:
            if not printed_prefix:
                console.print("[bold magenta]ai  > [/bold magenta]", end="")
                printed_prefix = True
            console.print(delta.content, end="", markup=False, highlight=False)
            content_parts.append(delta.content)

        for tc in delta.tool_calls or []:
            slot = tool_calls.setdefault(
                tc.index, {"id": None, "name": "", "arguments": ""}
            )
            if tc.id:
                slot["id"] = tc.id
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
            if slot["name"] == "present_plan":
                if plan_streamer is None:
                    plan_streamer = _PlanStreamer(console)
                plan_streamer.feed(slot["arguments"])

    if printed_prefix:
        console.print()  # close the streamed line with a newline
    if plan_streamer and plan_streamer.header_printed:
        console.print()  # close the streamed plan with a newline

    assistant_msg: dict = {"role": "assistant", "content": "".join(content_parts) or None}
    if tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"]},
            }
            for _, slot in sorted(tool_calls.items())
        ]
    return assistant_msg, response_usage


def run_turn(session_id: str, messages: list, usage: dict) -> list:
    turn_input = 0
    turn_output = 0
    for _ in range(MAX_LOOP_ITERATIONS):
        # Errors raised while *reading* the stream (e.g. a provider emitting a
        # malformed tool call) land past the retry that guards the initial
        # request. These are usually transient model-output noise, so re-request
        # a few times before giving up; only surface the error if it persists,
        # ending the turn cleanly instead of crashing.
        msg = response_usage = None
        for attempt in range(STREAM_RETRIES):
            try:
                msg, response_usage = stream_response(messages)
                break
            except APIError as e:
                if attempt < STREAM_RETRIES - 1:
                    console.print("[dim yellow]  …model hiccup, retrying[/dim yellow]")
                    continue
                console.print(f"\n[red]  ✗ model error: {getattr(e, 'message', e)}[/red]")
                save_session(session_id, messages)
                return messages

        # Count every model call, including tool-calling rounds — otherwise a
        # multi-step turn reports only the tokens of its final reply.
        if response_usage is not None:
            turn_input += response_usage.prompt_tokens
            turn_output += response_usage.completion_tokens
            usage["input"] += response_usage.prompt_tokens
            usage["output"] += response_usage.completion_tokens

        if msg.get("tool_calls"):
            messages.append(msg)
            for tool_call in msg["tool_calls"]:
                fn_name = tool_call["function"]["name"]
                fn_args = json.loads(tool_call["function"]["arguments"])
                if fn_name == "present_plan":
                    # The plan was already streamed live in stream_response.
                    answer = console.input(
                        "  Approve plan? [Y]es / [n]o (give feedback to revise): ",
                        markup=False,
                    ).strip()
                    lowered = answer.lower()
                    if lowered in ("", "y", "yes"):
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": "Plan APPROVED by user. Proceed with execution now.",
                        })
                    elif lowered in ("n", "no"):
                        # A bare "no" is a decline, not feedback — stop here and hand
                        # control back to the user instead of re-planning blindly.
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": (
                                "Plan DECLINED by user. Do not proceed and do not "
                                "present another plan; wait for new instructions."
                            ),
                        })
                        console.print(
                            "[dim]  plan declined — tell me what to change.[/dim]"
                        )
                        save_session(session_id, messages)
                        return messages
                    else:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": (
                                f"Plan REJECTED. User feedback: {answer}. "
                                "Revise the plan and call present_plan again."
                            ),
                        })
                    continue
                console.print(f"[yellow]→ calling {fn_name}({fn_args})[/yellow]")

                allowed = check_permission(
                    fn_name,
                    _approved_tools,
                    ask=lambda: console.input(
                        "  Allow? [Y]es / [n]o / [a]lways this session: ", markup=False
                    ),
                )
                if not allowed:
                    console.print("[red]  ✗ denied by user[/red]")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": (
                            "DENIED by the user. Do not retry this exact action; "
                            "ask how to proceed or try a different approach."
                        ),
                    })
                    continue

                try:
                    result = TOOL_MAP[fn_name](**fn_args)
                except Exception as e:  # noqa: BLE001 — surface any tool error to the model
                    result = f"ERROR: {fn_name} failed: {e}"
                console.print(
                    f"[dim]  result: {result[:200]}...[/dim]"
                    if len(result) > 200
                    else f"[dim]  result: {result}[/dim]"
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": truncate_result(result),
                })
            continue

        # The final answer was already streamed to the screen above.
        messages.append({"role": "assistant", "content": msg["content"]})

        backend = llm.get()
        cost = (
            usage["input"] / 1_000_000 * backend.price_input_per_1m
            + usage["output"] / 1_000_000 * backend.price_output_per_1m
        )
        console.print(
            f"[dim]  tokens this turn: ~{turn_input} in / {turn_output} out | "
            f"session cost: ~${cost:.4f}[/dim]"
        )

        if should_compact(messages):
            before = count_tokens(messages)
            messages = compact_history(messages, usage, console)
            after = count_tokens(messages)
            console.print(f"[green]  compacted: {before} → {after} tokens[/green]")

        save_session(session_id, messages)
        return messages

    console.print(
        f"[bold red]⚠ loop cap reached ({MAX_LOOP_ITERATIONS} iterations) — "
        "stopping to prevent runaway execution.[/bold red]"
    )
    return messages