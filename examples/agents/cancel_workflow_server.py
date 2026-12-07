"""Serve the workflow cancellation example on localhost with an offline specialist.

python -m uvicorn examples.agents.cancel_workflow_server:app --port 8000
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI
from marie.agent import Agent
from strands.models import Model

from marie.agent_workflow import InMemoryCheckpointStore
from marie.api.routes.workflow import create_agent_workflow_router


class SlowReviewModel(Model):
    """Simulate a slow model response so an HTTP client can cancel mid-review."""

    def get_config(self) -> dict:
        return {"model_id": "offline-review"}

    def update_config(self, **kwargs: Any) -> None:
        raise NotImplementedError

    def structured_output(self, **kwargs: Any) -> AsyncIterator[dict]:
        raise NotImplementedError

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict]:
        yield {"messageStart": {"role": "assistant"}}
        await asyncio.sleep(120)
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "Review complete."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def create_reviewer() -> Agent:
    return Agent(name="reviewer", model=SlowReviewModel(), callback_handler=None)


app = FastAPI()
app.include_router(
    create_agent_workflow_router(
        agent_registry={"reviewer": create_reviewer},
        checkpoint_store=InMemoryCheckpointStore(),
        prefix="/api/agent-workflows",
    )
)
