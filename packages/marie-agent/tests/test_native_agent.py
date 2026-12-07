"""Verify the public API uses the SDK's own conversation and tool lifecycle."""

from collections.abc import AsyncIterator
from typing import Any

import marie.agent
from strands import Agent, tool
from strands.models import Model
from strands.types.content import Message


class RecordingModel(Model):
    def __init__(self) -> None:
        self.history = []
        self.tool_names = []

    def get_config(self) -> dict:
        return {"model_id": "recording"}

    def update_config(self, **kwargs: Any) -> None:
        pass

    def structured_output(self, *args: Any, **kwargs: Any) -> AsyncIterator:
        raise NotImplementedError

    async def stream(
        self, messages, tool_specs=None, system_prompt=None, **kwargs: Any
    ) -> AsyncIterator[dict]:
        self.history.append(list(messages))
        self.tool_names = [spec["name"] for spec in tool_specs or []]
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "done"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


async def test_public_agent_keeps_native_history_and_blocks() -> None:
    @tool
    def document_id() -> str:
        """Return the current document ID."""
        return "example"

    model = RecordingModel()
    first: Message = {"role": "user", "content": [{"text": "Review this."}]}
    agent = Agent(
        model=model,
        callback_handler=None,
        tools=[document_id],
        messages=[first],
    )
    assert type(agent) is marie.agent.Agent is Agent
    assert marie.agent.Message is Message
    response = await agent.invoke_async(
        [
            {"text": "Page one"},
            {"image": {"format": "png", "source": {"bytes": b"page"}}},
        ]
    )
    assert model.tool_names == ["document_id"]
    assert model.history[0][0]["content"] == first["content"]
    assert model.history[0][-1]["content"][-1]["image"]["source"] == {"bytes": b"page"}
    assert response.message == agent.messages[-1]
    assert str(response).strip() == "done"
