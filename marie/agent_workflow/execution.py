"""Invoke a Strands agent for a checkpointed Marie workflow step."""

import asyncio
import time
from collections.abc import Callable
from typing import Any

from strands import Agent
from strands.types.content import Messages

from marie.agent_workflow.results import WorkflowStepResult


async def execute_agent_with_timeout(
    agent_name: str,
    create_agent: Callable[[], Agent],
    messages: Messages,
    timeout: float,
    **kwargs: Any,
) -> WorkflowStepResult:
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            agent = create_agent()
            result = await agent.invoke_async(messages, invocation_state=kwargs)
        structured_tool_result = (
            result.stop_reason == "tool_use" and result.structured_output is not None
        )
        if (
            result.stop_reason not in {"end_turn", "stop_sequence"}
            and not structured_tool_result
        ):
            raise RuntimeError(f"Agent stopped with {result.stop_reason}")
        output = (
            result.structured_output.model_dump()
            if result.structured_output is not None
            else "".join(block.get("text", "") for block in result.message["content"])
        )
        return WorkflowStepResult(
            agent_name,
            output,
            messages=[result.message],
            duration_ms=(time.perf_counter() - start) * 1000,
        )
    except Exception as exc:
        timed_out = isinstance(exc, TimeoutError)
        return WorkflowStepResult(
            agent_name,
            None,
            status="timeout" if timed_out else "failed",
            error=f"Timeout after {timeout}s" if timed_out else str(exc),
            duration_ms=(time.perf_counter() - start) * 1000,
        )
