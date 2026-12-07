"""Verify the subscriber receives the tool's finding before the agent finishes."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from examples.agents.publish_agent_events import (
    SAMPLE_TASK,
    TOTAL_CHECKED,
    review_invoice,
)
from marie.job.event_publisher import EventPublisher
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
@pytest.mark.parametrize("stated", [2000, 2100])
async def test_event_arrives_while_agent_is_running(stated: int) -> None:
    allow_reply = asyncio.Event()

    class PausedModel(ReplyModel):
        async def stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict]:
            if self.requests:
                await allow_reply.wait()
            async for event in super().stream(*args, **kwargs):
                yield event

    model = PausedModel(
        {
            "name": "check_invoice_total",
            "input": {
                "invoice_id": "INV-1042",
                "line_totals_cents": [1250, 750],
                "stated_total_cents": stated,
            },
        },
        "Done",
    )
    received = asyncio.Queue()

    async def receive(name: str, payload: dict) -> None:
        await received.put((name, payload))

    publisher = EventPublisher(publish_blocking=True)
    publisher.subscribe(TOTAL_CHECKED, receive)
    try:
        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            run = tasks.create_task(
                review_invoice(model, publisher, "job-42", SAMPLE_TASK)
            )
            name, payload = await received.get()
            assert not run.done()
            assert name == "invoice.total_checked"
            assert payload == {
                "job_id": "job-42",
                "invoice_id": "INV-1042",
                "computed_total_cents": 2000,
                "stated_total_cents": stated,
                "matches": stated == 2000,
            }
            allow_reply.set()
        assert run.result().strip() == "Done"
        assert len(model.requests) == 2
    finally:
        await publisher.stop()
