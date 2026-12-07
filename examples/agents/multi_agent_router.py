"""Multi-Agent Router Example.

Demonstrates how to create a router that delegates tasks to specialized agents.

The Strands router agent acts as an orchestrator that:
1. Receives user requests
2. Decides whether to answer directly or delegate
3. Routes to the appropriate specialized agent
4. Returns the agent's response with attribution

Shows:
- Creating specialized agents with focused tool sets
- Building a router that orchestrates multiple agents
- Agent selection based on capabilities
- Response attribution (which agent handled the request)

Available Agents:
    - time_assistant: Time queries (uses get_time tool)
    - math_assistant: Calculations (uses calculator tool)
    - file_assistant: File listing (uses list_files tool)

Available Tools (by agent):
    time_assistant:
        - get_time: Get current time in any IANA timezone

    math_assistant:
        - calculator: Math expressions, percentages, scientific functions

    file_assistant:
        - list_files: List files with glob patterns

Usage Examples:
    # Time queries -> routed to time_assistant
    python multi_agent_router.py --task "What time is it?"
    python multi_agent_router.py --task "What time is it in Tokyo?"
    python multi_agent_router.py --task "What day of the week is it?"
    python multi_agent_router.py --task "Current time in America/New_York?"

    # Math queries -> routed to math_assistant
    python multi_agent_router.py --task "Calculate 25 * 4"
    python multi_agent_router.py --task "What is 15% of 200?"
    python multi_agent_router.py --task "Calculate 15% tip on $85"
    python multi_agent_router.py --task "What is sqrt(144)?"

    # File queries -> routed to file_assistant
    python multi_agent_router.py --task "List files in current directory"
    python multi_agent_router.py --task "Show me the Python files here"
    python multi_agent_router.py --task "What files are in this folder?"

    # General questions -> answered directly by router
    python multi_agent_router.py --task "Hello, how are you?"
    python multi_agent_router.py --task "What can you help me with?"

    # Interactive mode
    python multi_agent_router.py --tui

    # With an explicit model
    python multi_agent_router.py --model gpt-4o-mini --task "What is 25 * 4?"

    # Debug mode
    python multi_agent_router.py --task "What time is it?" --debug
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from strands import Agent, tool

if __package__:
    from .utils import create_model, print_turn
else:
    from utils import create_model, print_turn


@tool
def get_time(timezone_name: str = "UTC") -> str:
    """Get current date and time in a specified timezone.

    Args:
        timezone_name: IANA timezone name (e.g., "America/New_York", "UTC")

    Returns:
        JSON string with current time information.
    """
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone_name)
        now = datetime.now(tz)

        return json.dumps(
            {
                "timezone": timezone_name,
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "day": now.strftime("%A"),
                "iso_format": now.isoformat(),
            }
        )
    except Exception as e:
        return json.dumps(
            {
                "error": f"Invalid timezone: {timezone_name}",
                "message": str(e),
                "hint": "Use IANA timezone names like 'America/New_York', 'UTC', 'Asia/Tokyo'",
            }
        )


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Supports: +, -, *, /, **, %, sqrt, sin, cos, tan, log, abs, round, min, max

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        JSON string with calculation result.
    """
    import math
    import re

    # Handle percentage expressions like "15% of 85"
    percent_match = re.match(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", expression, re.IGNORECASE
    )
    if percent_match:
        percent = float(percent_match.group(1))
        value = float(percent_match.group(2))
        result = (percent / 100) * value
        return json.dumps(
            {
                "expression": expression,
                "result": result,
                "formatted": f"{percent}% of {value} = {result}",
            }
        )

    # Safe evaluation with limited operations
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "pi": math.pi,
        "e": math.e,
    }

    try:
        # Remove any dangerous characters
        sanitized = re.sub(r'[^0-9+\-*/().,%\s\w]', '', expression)
        result = eval(sanitized, {"__builtins__": {}}, allowed_names)

        return json.dumps(
            {
                "expression": expression,
                "result": result,
                "type": type(result).__name__,
            }
        )
    except Exception as e:
        return json.dumps(
            {
                "error": "Calculation failed",
                "expression": expression,
                "message": str(e),
            }
        )


@tool
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files in a directory.

    Args:
        directory: Directory path to list (default: current directory)
        pattern: Glob pattern to filter files (default: all files)

    Returns:
        JSON string with file listing.
    """
    try:
        path = Path(directory).resolve()
        if not path.exists():
            return json.dumps(
                {
                    "error": f"Directory not found: {directory}",
                }
            )

        if not path.is_dir():
            return json.dumps(
                {
                    "error": f"Not a directory: {directory}",
                }
            )

        files = []
        for f in path.glob(pattern):
            try:
                stat = f.stat()
                files.append(
                    {
                        "name": f.name,
                        "type": "directory" if f.is_dir() else "file",
                        "size": stat.st_size if f.is_file() else None,
                    }
                )
            except (OSError, PermissionError):
                files.append(
                    {
                        "name": f.name,
                        "type": "unknown",
                        "error": "permission denied",
                    }
                )

        # Sort: directories first, then files, both alphabetically
        files.sort(key=lambda x: (x["type"] != "directory", x["name"].lower()))

        return json.dumps(
            {
                "directory": str(path),
                "pattern": pattern,
                "count": len(files),
                "files": files[:50],  # Limit to 50 entries
                "truncated": len(files) > 50,
            }
        )
    except Exception as e:
        return json.dumps(
            {
                "error": "Failed to list files",
                "directory": directory,
                "message": str(e),
            }
        )


# =============================================================================
# Agent Setup
# =============================================================================


def create_router(model: Optional[str] = None) -> Agent:
    """Create a multi-agent router with specialized sub-agents.

    Args:
        model: Model name to use

    Returns:
        A Strands agent with specialist agents as tools.
    """
    llm = create_model(model)

    specialists = [
        Agent(
            model=llm,
            tools=[get_time],
            name="time_assistant",
            description="Get the current date and time in a timezone.",
            callback_handler=None,
        ),
        Agent(
            model=llm,
            tools=[calculator],
            name="math_assistant",
            description="Calculate arithmetic, percentages, and scientific functions.",
            callback_handler=None,
        ),
        Agent(
            model=llm,
            tools=[list_files],
            name="file_assistant",
            description="List files and explore local directories.",
            callback_handler=None,
        ),
    ]
    return Agent(
        model=llm,
        tools=specialists,
        name="Router",
        system_prompt="Delegate time, math, and file requests to the corresponding specialist. "
        "Identify the specialist when reporting its answer. Answer general questions yourself.",
        callback_handler=None,
    )


# =============================================================================
# Running Modes
# =============================================================================


def run_task(task: str, model: Optional[str] = None, debug: bool = False) -> None:
    """Run a single task through the router.

    Args:
        task: The task/query to process
        model: Model name
        debug: Show raw LLM responses
    """
    print(f"Task: {task}")
    if debug:
        print("Debug: ON")
    print("-" * 60)

    router = create_router(model=model)
    print_turn(router, task, debug=debug, turns=10)


def run_interactive(model: Optional[str] = None, debug: bool = False) -> None:
    """Run in interactive mode.

    Args:
        model: Model name
        debug: Show raw LLM responses
    """
    print("=" * 60)
    print("Multi-Agent Router - Interactive Mode")
    print("=" * 60)
    if debug:
        print("Debug: ON")
    print()
    print("Available agents:")
    print("  - time_assistant: Gets date/time in any timezone")
    print("  - math_assistant: Performs calculations")
    print("  - file_assistant: Lists files and directories")
    print()
    print("Commands: 'quit', 'exit', 'clear'")
    print()

    router = create_router(model=model)

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            router = create_router(model=model)
            print("Conversation cleared.")
            continue

        print_turn(router, user_input, debug=debug, turns=10)


def show_help():
    """Display usage information."""
    print("Multi-Agent Router - Task Delegation")
    print("=" * 60)
    print()
    print("AVAILABLE AGENTS:")
    print("  time_assistant  - Time queries (get_time tool)")
    print("  math_assistant  - Calculations (calculator tool)")
    print("  file_assistant  - File listing (list_files tool)")
    print()
    print("HOW IT WORKS:")
    print("  The router analyzes requests and delegates to specialists:")
    print("  - Time questions -> time_assistant")
    print("  - Math questions -> math_assistant")
    print("  - File questions -> file_assistant")
    print("  - General questions -> answered directly")
    print()
    print("USAGE EXAMPLES:")
    print()
    print("  # Time queries")
    print("  python multi_agent_router.py --task 'What time is it?'")
    print("  python multi_agent_router.py --task 'Time in Tokyo?'")
    print()
    print("  # Math queries")
    print("  python multi_agent_router.py --task 'Calculate 25 * 4'")
    print("  python multi_agent_router.py --task 'What is 15% of 200?'")
    print()
    print("  # File queries")
    print("  python multi_agent_router.py --task 'List Python files'")
    print("  python multi_agent_router.py --task 'Show files here'")
    print()
    print("  # Interactive / OpenAI / Debug")
    print("  python multi_agent_router.py --tui")
    print("  python multi_agent_router.py --model gpt-4o-mini --task '...'")
    print("  python multi_agent_router.py --task '...' --debug")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent Router Example")
    parser.add_argument("--task", "-t", type=str, help="Single task to run")
    parser.add_argument("--tui", action="store_true", help="Interactive mode")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument(
        "--debug", "-d", action="store_true", help="Show raw LLM responses"
    )

    args = parser.parse_args()

    if args.tui:
        run_interactive(model=args.model, debug=args.debug)
    elif args.task:
        run_task(args.task, model=args.model, debug=args.debug)
    else:
        show_help()
