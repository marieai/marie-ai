import asyncio

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from strands import Agent
from strands.models.openai import OpenAIModel

from marie.agent_workflow import (
    AgentWorkflowState,
    AgentWorkflowStatus,
    AuditEvent,
    InMemoryAuditLogger,
    InMemoryCheckpointStore,
)
from marie.api.routes.workflow import (
    AgentWorkflowRouter,
    StartAgentWorkflowRequest,
    create_agent_workflow_router,
)
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selection", "expected_error"),
    [
        ({}, "agent"),
        ({"agents": ["missing"]}, "missing"),
        ({"agents": ["worker", "missing"]}, "missing"),
        ({"agents": ["worker"], "initial_agent": "other"}, "other"),
        ({"agents": ["worker"], "metadata": {"workflow_id": "conflict"}}, "workflow_id"),
        ({"agents": ["worker"], "metadata": {"messages": []}}, "messages"),
        ({"agents": ["worker"], "metadata": {"step": 1}}, "step"),
    ],
)
async def test_start_rejects_invalid_workflow_request(
    selection: dict, expected_error: str
) -> None:
    model = ReplyModel("unused")
    app = FastAPI()
    app.include_router(
        create_agent_workflow_router(
            agent_registry={"worker": lambda: Agent(model=model)}
        ),
        prefix="/workflows",
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/workflows", json={"goal": "review", **selection})
    assert response.status_code == 422
    assert expected_error in response.json()["detail"].lower()
    assert not model.requests


@pytest.mark.asyncio
async def test_coordinator_exception_persists_and_publishes_failed_state() -> None:
    class BrokenFinalCheckpoint(InMemoryCheckpointStore):
        async def save(self, workflow_id: str, state: AgentWorkflowState) -> None:
            if state.status == AgentWorkflowStatus.COMPLETED:
                raise RuntimeError("final checkpoint unavailable")
            await super().save(workflow_id, state)

    store = BrokenFinalCheckpoint()
    model = ReplyModel("reviewed")
    router = AgentWorkflowRouter(
        checkpoint_store=store,
        agent_registry={"worker": lambda: Agent(model=model, callback_handler=None)},
    )
    events = await router.subscribe("test")
    run = await router.start_workflow(
        StartAgentWorkflowRequest(goal="review", agents=["worker"]), user_id="test-user"
    )
    async with asyncio.timeout(5):
        assert (await events.get()).event_type == "workflow_started"
        event = await events.get()

    detail = await router.get_workflow(run.workflow_id, "test-user")
    assert detail.status == AgentWorkflowStatus.FAILED
    assert event.event_type == "workflow_failed"
    assert event.data["status"] == "failed"
    assert event.data["error"] == detail.errors[-1] == "final checkpoint unavailable"
    assert event.data["total_steps"] == 1
    assert event.data["duration_ms"] >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize("immediate", [False, True])
async def test_cancel_stops_the_task_and_persists_one_terminal_event(
    immediate: bool,
) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    class BlockingAudit(InMemoryAuditLogger):
        async def log(self, event: AuditEvent) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    model = ReplyModel("unused")
    router = AgentWorkflowRouter(
        checkpoint_store=InMemoryCheckpointStore(),
        audit_logger=BlockingAudit(),
        agent_registry={"worker": lambda: Agent(model=model)},
    )
    events = await router.subscribe("test")
    run = await router.start_workflow(
        StartAgentWorkflowRequest(goal="review", agents=["worker"]), user_id="test-user"
    )
    if not immediate:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert (await events.get()).event_type == "workflow_started"
    response = await router.cancel_workflow(run.workflow_id, "test-user")
    assert response.status == AgentWorkflowStatus.CANCELLED
    assert stopped.is_set() == (not immediate)
    detail = await router.get_workflow(run.workflow_id, "test-user")
    assert detail.status == AgentWorkflowStatus.CANCELLED
    assert detail.goal == "review"
    assert detail.current_agent is None
    terminal = events.get_nowait()
    assert terminal.event_type == "workflow_cancelled"
    assert terminal.data == {"status": "cancelled", "cancelled_by": "test-user"}
    assert events.empty()
    assert not model.requests


@pytest.mark.asyncio
async def test_exhausted_retries_publish_failed_workflow_event() -> None:
    model = ReplyModel(RuntimeError("document unavailable"))
    store = InMemoryCheckpointStore()
    router = AgentWorkflowRouter(
        checkpoint_store=store,
        agent_registry={"worker": lambda: Agent(model=model, callback_handler=None)},
    )
    events = await router.subscribe("test")
    run = await router.start_workflow(
        StartAgentWorkflowRequest(
            goal="Review the document", agents=["worker"], config={"max_retries": 2}
        ),
        user_id="test-user",
    )
    async with asyncio.timeout(5):
        assert (await events.get()).event_type == "workflow_started"
        event = await events.get()

    state = await store.load(run.workflow_id)
    assert state.status == AgentWorkflowStatus.FAILED
    assert event.workflow_id == run.workflow_id
    assert event.event_type == "workflow_failed"
    assert event.data["status"] == "failed"
    assert event.data["error"] == state.errors[-1]
    assert "document unavailable" in event.data["error"]


@pytest.mark.asyncio
async def test_concurrent_workflows_keep_separate_strands_histories(monkeypatch):
    model = OpenAIModel(model_id="offline", client_args={"api_key": "local-test"})

    attempts = set()

    async def stream(messages, *args, **kwargs):
        text = ", ".join(
            block["text"]
            for message in messages
            for block in message["content"]
            if "text" in block
        )
        if text not in attempts:
            attempts.add(text)
            raise RuntimeError("Retry this step")
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": text}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    monkeypatch.setattr(model, "stream", stream)
    store = InMemoryCheckpointStore()
    router = AgentWorkflowRouter(
        checkpoint_store=store,
        agent_registry={
            "worker": lambda: Agent(model=model, name="worker", callback_handler=None)
        },
    )
    events = await router.subscribe("test")
    inputs = [("first-user", "first document"), ("second-user", "second document")]
    runs = await asyncio.gather(
        *(
            router.start_workflow(
                StartAgentWorkflowRequest(
                    goal=text,
                    messages=[{"role": "user", "content": text}],
                    agents=["worker"],
                ),
                user_id=owner,
            )
            for owner, text in inputs
        )
    )
    async with asyncio.timeout(5):
        completed = set()
        while len(completed) < len(inputs):
            event = await events.get()
            assert event.event_type != "workflow_failed", event.data
            if event.event_type == "workflow_completed":
                assert set(event.data) == {"status", "total_steps", "duration_ms"}
                assert event.data["status"] == "completed"
                assert event.data["total_steps"] == 1
                completed.add(event.workflow_id)

    assert completed == {run.workflow_id for run in runs}
    for (_, text), run in zip(inputs, runs):
        state = await store.load(run.workflow_id)
        assert state.status == AgentWorkflowStatus.COMPLETED
        assert len(state.errors) == 1
        assert state.accumulated_messages == [
            {"role": "assistant", "content": [{"text": text}]}
        ]
