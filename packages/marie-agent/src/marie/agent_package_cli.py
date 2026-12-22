"""Run a downloaded Studio agent with the local Python interpreter."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Translate a local task into the existing single-turn runtime protocol."""
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Run a trusted Studio export locally using its saved model.",
    )
    parser.add_argument("task", nargs="?", help="Task text (default: prompt or stdin)")
    parser.add_argument(
        "--system-message",
        default="Follow the saved agent instructions.",
        help="Additional system instructions for this local run",
    )
    args = parser.parse_args()
    try:
        manifest = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parser.error("Run from an extracted Studio package containing manifest.json.")
    if not isinstance(manifest, dict) or not re.fullmatch(
        r"studio_agent_[a-f0-9]{64}", str(manifest.get("entryPoint"))
    ):
        parser.error("Expected a Studio agent entry point in manifest.json.")
    version = manifest.get("schemaVersion", 1)
    if type(version) is not int or version not in (1, 2):
        parser.error("Unsupported Studio agent package format.")
    launcher = "marie.agent.runtime" if version == 2 else manifest["entryPoint"]
    tools = manifest.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or not isinstance(tool.get("enabled"), bool)
        for tool in tools
    ):
        parser.error("Invalid tool assignments in manifest.json.")
    if (
        manifest.get("composition")
        or manifest.get("members")
        or any(tool["enabled"] for tool in tools)
    ):
        parser.error(
            "This agent needs managed tools or members. "
            "Use Start session in Studio to run it with AgentExecutor."
        )

    url = os.getenv("MODEL_URL") or os.getenv("OPENAI_BASE_URL")
    if not url or not os.getenv("OPENAI_API_KEY"):
        parser.error(
            f"Set MODEL_URL and OPENAI_API_KEY for the gateway serving "
            f"the saved model {manifest.get('modelId')!r}."
        )
    task = args.task
    if task is None:
        if sys.stdin.isatty():
            print("Task: ", end="", flush=True, file=sys.stderr)
            task = sys.stdin.readline()
        else:
            if isinstance(sys.stdin, io.TextIOWrapper):
                sys.stdin.reconfigure(encoding="utf-8")
            task = sys.stdin.read()
    if not task.strip() or not args.system_message.strip():
        parser.error("Provide a nonempty task and system message.")

    request = {"task": task, "system_message": args.system_message}
    result = subprocess.run(
        [sys.executable, "-m", launcher],
        input=json.dumps(request) + "\n",
        encoding="utf-8",
        env={**os.environ, "MODEL_URL": url, "PYTHONIOENCODING": "utf-8"},
    )
    if result.returncode == 0 and sys.stdout.isatty():
        print()
    return result.returncode
