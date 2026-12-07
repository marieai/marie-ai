"""Exercise the official A2A client against a live Strands HTTP server."""

import asyncio
import socket

import httpx
import pytest
import pytest_asyncio
import uvicorn
from a2a.client import (
    A2ACardResolver,
    ClientConfig,
    ClientFactory,
    create_text_message_object,
)
from a2a.types import (
    TaskArtifactUpdateEvent,
    TaskIdParams,
    TaskQueryParams,
    TaskState,
)
from a2a.utils import get_artifact_text
from strands import Agent
from strands.models.openai import OpenAIModel
from strands.multiagent.a2a import A2AServer


@pytest_asyncio.fixture
async def live_agent(monkeypatch):
    model = OpenAIModel(model_id="offline", client_args={"api_key": "test"})
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def stream(messages, *args, **kwargs):
        questions = [m["content"][0]["text"] for m in messages if m["role"] == "user"]
        if questions[-1] == "wait":
            waiting.set()
            await release.wait()
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        for text in ("Questions: ", ", ".join(questions)):
            yield {"contentBlockDelta": {"delta": {"text": text}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    def make_agent(context_id: str) -> Agent:
        return Agent(
            model=model,
            name="Live Echo",
            description="Recall this conversation",
            callback_handler=None,
        )

    monkeypatch.setattr(model, "stream", stream)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        app = A2AServer(
            agent_factory=make_agent,
            http_url=url,
            enable_a2a_compliant_streaming=True,
        ).to_starlette_app()
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        await serving
                    await asyncio.sleep(0.01)
            yield url, waiting
        finally:
            release.set()
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=5)


@pytest.mark.asyncio
async def test_discovery_streaming_and_task_history(live_agent):
    url, _ = live_agent
    async with httpx.AsyncClient() as http:
        card = await A2ACardResolver(http, url).get_agent_card()
        assert card.name == "Live Echo"
        assert card.capabilities.streaming
        client = ClientFactory(ClientConfig(httpx_client=http)).create(card)
        for context, question, expected in [
            ("a", "first", "Questions: first"),
            ("b", "second", "Questions: second"),
            ("a", "third", "Questions: first, third"),
        ]:
            message = create_text_message_object(content=question)
            message.context_id = context
            deltas = []
            async for task, update in client.send_message(message):
                assert task.context_id == context
                if isinstance(update, TaskArtifactUpdateEvent):
                    deltas.append(get_artifact_text(update.artifact, delimiter=""))
            assert "".join(deltas) == expected
            assert task.status.state == TaskState.completed
            stored = await client.get_task(TaskQueryParams(id=task.id))
            assert stored.context_id == context
            assert get_artifact_text(stored.artifacts[0], delimiter="") == expected


@pytest.mark.asyncio
async def test_cancel_running_task(live_agent):
    url, waiting = live_agent
    async with httpx.AsyncClient() as http:
        config = ClientConfig(httpx_client=http, polling=True, streaming=False)
        client = await ClientFactory.connect(url, client_config=config)
        events = [
            event
            async for event in client.send_message(
                create_text_message_object(content="wait")
            )
        ]
        task, _ = events[0]
        await asyncio.wait_for(waiting.wait(), timeout=5)
        assert task.status.state in {TaskState.submitted, TaskState.working}
        canceled = await client.cancel_task(TaskIdParams(id=task.id))
        assert canceled.id == task.id
        assert canceled.status.state == TaskState.canceled
