"""Run one Studio-owned chat turn per Strands invocation over private pipes."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Callable
from typing import Any

from strands import Agent, tool
from strands.models import Model
from strands.tools.executors import SequentialToolExecutor
from strands.types.content import Messages
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolSpec

Exchange = Callable[[dict[str, Any]], dict[str, Any]]


class StudioModel(Model):
    """Delegate inference and evidence projection to the current Studio turn."""

    def __init__(self, exchange: Exchange, tool_name: str) -> None:
        self.exchange = exchange
        self.tool_name = tool_name

    def get_config(self) -> dict[str, str]:
        return {"model_id": "studio"}

    def update_config(self, **kwargs: Any) -> None:
        raise NotImplementedError

    def structured_output(self, *args: Any, **kwargs: Any) -> AsyncIterator:
        raise NotImplementedError

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        # Studio owns the conversation and binds each handle to a validated request.
        # Neither the prompt nor the passages need to cross the pipe.
        for block in messages[-1]["content"]:
            if "toolResult" in block and block["toolResult"]["status"] != "success":
                raise RuntimeError(f"Studio {self.tool_name} failed")
        calls = self.exchange({"op": "model"})["calls"]
        yield {"messageStart": {"role": "assistant"}}
        for handle in calls:
            use = {"name": self.tool_name, "toolUseId": handle}
            yield {"contentBlockStart": {"start": {"toolUse": use}}}
            args = json.dumps({"handle": handle})
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": args}}}}
            yield {"contentBlockStop": {}}
        if not calls:
            # This receipt releases Studio's buffered answer for its final check.
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "complete"}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if calls else "end_turn"}}


def create_agent(exchange: Exchange, *, batch: bool = False) -> Agent:
    """Build an isolated agent with only the current turn's dispatch tool."""

    @tool
    async def kb_search_selected(handle: str) -> str:
        """Execute the authorized search bound to this model call."""
        if exchange({"op": "search", "handle": handle}) != {"accepted": True}:
            raise RuntimeError("Search request rejected")
        return "accepted"

    @tool
    async def studio_batch(handle: str) -> str:
        """Dispatch an authorized batch through Studio's permission and concurrency checks."""
        if exchange({"op": "batch", "handle": handle}) != {"accepted": True}:
            raise RuntimeError("Studio batch rejected")
        return "accepted"

    return Agent(
        model=StudioModel(exchange, "studio_batch" if batch else "kb_search_selected"),
        tools=[studio_batch if batch else kb_search_selected],
        tool_executor=SequentialToolExecutor(),
        callback_handler=None,
        retry_strategy=None,
    )


async def run_turn(agent: Agent) -> None:
    """Require a terminal model response before Studio releases the answer."""
    result = await agent.invoke_async("Run the Studio turn", limits={"turns": 5})
    if result.stop_reason != "end_turn":
        raise RuntimeError("Incomplete Studio turn")


def _exchange(request: dict[str, Any]) -> dict[str, Any]:
    print(json.dumps(request), flush=True)
    return json.loads(input())


async def _serve(*, batch: bool) -> None:
    while True:
        # Prepare the next agent while idle, without reusing the last conversation.
        with create_agent(_exchange, batch=batch) as agent:
            line = sys.stdin.readline()
            if not line:
                return
            if json.loads(line) != {"op": "start"}:
                raise ValueError("Expected a new Studio turn")
            await run_turn(agent)
        print('{"op":"done"}', flush=True)


if __name__ == "__main__":
    asyncio.run(_serve(batch=sys.argv[1:] == ["--batch"]))
