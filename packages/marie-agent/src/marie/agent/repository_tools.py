"""Strands tools for the authenticated tool channel of a saved package."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Lock
from typing import Any, TextIO
from uuid import NAMESPACE_URL, uuid5

from strands.hooks import (
    AfterInvocationEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)
from strands.tools.executors.sequential import SequentialToolExecutor
from strands.types import Snapshot
from strands.types.tools import ToolResult, ToolUse

from marie.agent.tools import AgentTool, ToolMetadata, ToolOutput


def _exchange(request: dict, *, output: TextIO | None = None) -> dict:
    print(
        json.dumps(request, ensure_ascii=False, allow_nan=False),
        file=output,
        flush=True,
    )
    reply = json.loads(sys.stdin.readline(65537))
    if not isinstance(reply, dict):
        raise ValueError("Invalid dispatch reply")
    return reply


class _SpecialistTool(AgentTool):
    """Expose only the result returned for this occurrence's suspended call."""

    def __init__(self, member: dict) -> None:
        self._metadata = ToolMetadata(
            name="ask_" + member["id"].replace("-", ""),
            description=member["name"] + ". " + member["description"],
            parameters={
                "type": "object",
                "properties": {"task": {"type": "string", "minLength": 1}},
                "required": ["task"],
                "additionalProperties": False,
            },
        )
        self.evidence: str | None = None

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def call(self, task: str) -> ToolOutput:
        evidence, self.evidence = self.evidence, None
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Missing specialist result")
        return ToolOutput(tool_name=self.name, content=evidence)


class RepositoryHooks(HookProvider):
    """Pause before a reviewed call and report usage for this turn."""

    def __init__(self, descriptors: list[dict]) -> None:
        self.swarm = any(d["name"] == "handoff_to_agent" for d in descriptors)
        self.reviewed = {d["name"] for d in descriptors if d.get("requireApproval")}
        self.usage: dict[str, int] = {}
        self.delegates: dict[str, _SpecialistTool] = {}

    def specialists(self, members: list[dict]) -> list[AgentTool]:
        """Build one model-facing tool for each direct, saved occurrence."""
        tools = [_SpecialistTool(member) for member in members]
        self.delegates = {tool.name: tool for tool in tools}
        return list(self.delegates.values())

    def register_hooks(self, registry: HookRegistry) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool)
        registry.add_callback(AfterInvocationEvent, self.after_turn)

    def before_tool(self, event: BeforeToolCallEvent) -> None:
        delegate = self.delegates.get(event.tool_use["name"])
        if self.swarm and event.tool_use["name"] == "handoff_to_agent":
            event.interrupt("marie:handoff")
        elif delegate:
            delegate.evidence = event.interrupt("marie:specialist")
        elif event.tool_use["name"] in self.reviewed:
            if event.interrupt("marie:tool-review") is not True:
                event.cancel_tool = "The reviewer rejected this tool call."

    def after_turn(self, event: AfterInvocationEvent) -> None:
        metrics = getattr(event.result, "metrics", None)
        usage = getattr(metrics, "accumulated_usage", {}) or {}
        self.usage = _counters(usage)


def _counters(usage: dict) -> dict[str, int]:
    return {
        k: usage[k]
        for k in ("inputTokens", "outputTokens", "totalTokens")
        if type(usage.get(k)) is int and 0 <= usage[k] < 2**63
    }


def report_usage(usage: dict) -> None:
    """Report completed token counts and wait for the executor acknowledgment."""
    if counters := _counters(usage):
        _exchange({"usage": counters})


def repository_options(observer: RepositoryHooks) -> dict:
    """Keep one pending decision at a time for reviewed agents."""
    options = {"hooks": [observer]}
    if observer.reviewed or observer.delegates or observer.swarm:
        options["tool_executor"] = SequentialToolExecutor()
    return options


def report_turn(observer: RepositoryHooks, agent: Any, result: Any) -> None:
    """Return only counters on completion and the pending snapshot on interruption."""
    if result.stop_reason == "interrupt":
        if len(result.interrupts) != 1:
            raise ValueError("Expected one pending review")
        _exchange(
            {
                "usage": observer.usage,
                "checkpoint": agent.take_snapshot(preset="session").to_dict(),
            }
        )
    elif observer.usage:
        _exchange({"usage": observer.usage})


def resume_agent(agent: Any, continuation: dict) -> Any:
    """Resume the interrupted model turn from the scheduler checkpoint."""
    agent.load_snapshot(Snapshot.from_dict(continuation["snapshot"]))
    return agent(
        [
            {
                "interruptResponse": {
                    "interruptId": continuation["interruptId"],
                    "response": continuation["evidence"]
                    if "evidence" in continuation
                    else continuation["approved"],
                }
            }
        ]
    )


def _workspace_tool(name: str) -> AgentTool:
    from marie.agent.tools.filesystem.file_edit import FileEditTool
    from marie.agent.tools.filesystem.file_read import FileReadTool
    from marie.agent.tools.filesystem.file_write import FileWriteTool
    from marie.agent.tools.filesystem.shell import WorkspaceShellTool

    return {
        "file_read": FileReadTool,
        "file_write": FileWriteTool,
        "file_edit": FileEditTool,
        "shell": WorkspaceShellTool,
    }[name]()


def _call_workspace_tool(name: str, arguments: dict) -> ToolOutput:
    try:
        tool = _workspace_tool(name)
        if name != "shell":
            path = Path(arguments["path"])
            if (
                path.is_absolute()
                or str(path).startswith("~")
                or not path.resolve().is_relative_to(Path.cwd())
            ):
                raise ValueError("Use a relative path inside the workspace")
        return tool.call(**arguments)
    except (OSError, RuntimeError, ValueError) as exc:
        return ToolOutput(tool_name=name, content=str(exc), is_error=True)


class _RepositoryTool(AgentTool):
    def __init__(self, descriptor: dict, channel: Lock) -> None:
        self.tool_id = descriptor["toolId"]
        self._metadata = ToolMetadata(
            name=descriptor["name"],
            description=descriptor["description"],
            parameters=descriptor["inputSchema"],
        )
        self.channel = channel
        # Keep the protocol pipe when authored Python redirects stdout to stderr.
        self.output = sys.stdout

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def call(self, **arguments: Any) -> ToolOutput:
        raise RuntimeError("Repository tools require a Strands call identity")

    def _dispatch(self, call_id: str, arguments: dict) -> ToolOutput:
        # Hold the pipe through the receipt, including when Strands schedules parallel calls.
        with self.channel:
            reply = _exchange(
                {"callId": call_id, "toolId": self.tool_id, "arguments": arguments},
                output=self.output,
            )
            if reply == {"result": {"executeInBox": self.name}}:
                result = _call_workspace_tool(self.name, arguments)
                _exchange(
                    {
                        "receipt": call_id,
                        "status": "error" if result.is_error else "success",
                    },
                    output=self.output,
                )
                return result
        if reply.keys() == {"error"} and isinstance(reply["error"], str):
            return ToolOutput(
                tool_name=self.name, content=reply["error"], is_error=True
            )
        if reply.keys() != {"result"}:
            raise ValueError("Invalid tool dispatch reply")
        value = reply["result"]
        failed = isinstance(value, dict) and "error" in value
        text = (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )
        return ToolOutput(content=text, tool_name=self.name, is_error=failed)

    async def stream(
        self, tool_use: ToolUse, invocation_state: dict[str, Any], **kwargs: Any
    ) -> AsyncIterator[ToolResult]:
        call_id = tool_use["toolUseId"]
        result = await asyncio.to_thread(self._dispatch, call_id, tool_use["input"])
        yield {
            "toolUseId": call_id,
            "status": "error" if result.is_error else "success",
            "content": [{"text": result.content}],
        }


def repository_tools(
    assignments: list[dict], allow_step_tools: bool, descriptors: list[dict]
) -> list[AgentTool]:
    """Build callable proxies from the host grant and the saved agent's tool policy."""
    policy = {entry["toolId"]: entry["enabled"] for entry in assignments}
    ids = {entry["toolId"] for entry in descriptors}
    if (
        len(ids) != len(descriptors)
        or len({entry["name"] for entry in descriptors}) != len(descriptors)
        or not all(
            policy.get(d["toolId"], allow_step_tools)
            or (
                d["name"] in ("board_read", "board_publish", "board_note")
                and d["toolId"] not in policy
                and d["toolId"] == str(uuid5(NAMESPACE_URL, "marie:board:" + d["name"]))
            )
            or (d["name"] == "handoff_to_agent" and d["toolId"] not in policy)
            for d in descriptors
        )
        or any(enabled and ident not in ids for ident, enabled in policy.items())
    ):
        raise ValueError("Tool grant differs from the saved agent policy")
    channel = Lock()
    return [_RepositoryTool(entry, channel) for entry in descriptors]


def session_tool_snapshot(snapshot: dict, limit: int) -> str:
    """Keep the final answer and call receipts when tool payloads exceed the turn budget."""

    def encode() -> str:
        return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))

    text = encode()
    if len(text.encode()) <= limit:
        return text
    for message in snapshot["data"]["messages"][1:-1]:
        if message["role"] == "assistant":
            calls = []
            for block in message["content"]:
                if "toolUse" in block:
                    call = block["toolUse"]
                    calls.append(
                        {
                            "toolUse": {
                                "toolUseId": call["toolUseId"],
                                "name": call["name"],
                                "input": {},
                            }
                        }
                    )
            message["content"] = calls
        else:
            for block in message["content"]:
                result = block["toolResult"]
                block["toolResult"] = {
                    "toolUseId": result["toolUseId"],
                    "status": result["status"],
                    "content": [{"text": "[Tool result omitted from session history]"}],
                }
    return encode()
