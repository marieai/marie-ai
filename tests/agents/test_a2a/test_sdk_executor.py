"""Exercise the Marie gateway with Strands' native, context-isolated A2A server."""

import json
import sys

import httpx
import pytest
from a2a.client import ClientConfig, ClientFactory, create_text_message_object
from a2a.types import Message, TaskState
from a2a.utils import get_artifact_text, get_message_text
from docarray import DocList
from docarray.documents import TextDoc
from strands import Agent
from strands.models.openai import OpenAIModel

from marie.executor.a2a_executor import A2AMarieExecutor


def gateway_http(gateway: A2AMarieExecutor) -> httpx.AsyncClient:
    async def forward(request: httpx.Request) -> httpx.Response:
        if request.url.path not in gateway.requests:
            return httpx.Response(404)
        docs = DocList[TextDoc]([TextDoc(text=request.content.decode())])
        response = await gateway.__acall__(
            request.url.path, docs=docs, tracing_context=None
        )
        return httpx.Response(200, text=response[0].text)

    return httpx.AsyncClient(transport=httpx.MockTransport(forward))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("use_class", [True, False])
async def test_context_isolation_and_gateway_result(
    streaming: bool, use_class: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = OpenAIModel(model_id="local-test", client_args={"api_key": "local-test"})

    async def stream(messages, *args, **kwargs):
        text = ",".join(
            item["content"][0]["text"] for item in messages if item["role"] == "user"
        )
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        for token in (text[:1], text[1:]):
            yield {"contentBlockDelta": {"delta": {"text": token}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    monkeypatch.setattr(model, "stream", stream)

    contexts = []

    class EchoAgent(Agent):
        def __init__(self, context_id: str):
            contexts.append(context_id)
            super().__init__(
                model=model,
                callback_handler=None,
                name="Echo",
                description="Recall this context's messages.",
            )

    if use_class:
        monkeypatch.setattr(
            sys.modules[__name__], "EchoAgent", EchoAgent, raising=False
        )
        settings = {"agent_class": f"{__name__}.EchoAgent"}
        base_url = "http://localhost:8000"
        options = {}
    else:
        settings = {"agent_factory": EchoAgent}
        base_url = "http://gateway"
        options = {"url": f"{base_url}/a2a"}
    gateway = A2AMarieExecutor(
        **settings, a2a_config={**options, "streaming": streaming}
    )

    async with gateway_http(gateway) as http:
        client = await ClientFactory.connect(
            base_url, ClientConfig(httpx_client=http)
        )
        card = await client.get_card()
        assert card.name == "Echo"
        assert card.capabilities.streaming is False
        assert card.url == f"{base_url}/a2a"
        legacy = await http.get(f"{base_url}/.well-known/agent.json")
        legacy.raise_for_status()
        assert legacy.json() == card.model_dump(by_alias=True, exclude_none=True)
        for question, context_id, expected in [
            ("First", "one", "First"),
            ("Second", "two", "Second"),
            ("Third", "one", "First,Third"),
        ]:
            message = create_text_message_object(content=question)
            message.context_id = context_id
            replies = [reply async for reply in client.send_message(message)]
            assert len(replies) == 1
            if streaming:
                task, update = replies[0]
                assert update is None
                assert task.context_id == context_id
                assert task.status.state == TaskState.completed
                assert get_artifact_text(task.artifacts[0], delimiter="") == expected
            else:
                reply = replies[0]
                assert isinstance(reply, Message)
                assert reply.context_id == context_id
                assert len(reply.parts) == 1
                assert get_message_text(reply) == expected
    assert contexts[-2:] == ["one", "two"]


@pytest.mark.asyncio
async def test_completed_message_preserves_mixed_artifact_parts() -> None:
    model = OpenAIModel(model_id="local-test", client_args={"api_key": "local-test"})
    gateway = A2AMarieExecutor(
        agent_factory=lambda _: Agent(model=model, name="Reports", description="Return a report."),
        a2a_config={"streaming": False},
    )
    parts = [
        {"kind": "text", "text": "Report", "metadata": {"language": "en"}},
        {"kind": "file", "file": {"name": "report.txt", "bytes": "T0s="}},
        {"kind": "data", "data": {"pages": 2}, "metadata": {"schema": "v1"}},
        {"kind": "file", "file": {"uri": "https://example.org/report"}},
        {"kind": "text", "text": "Done"},
    ]

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": json.loads(request.content)["id"],
                "result": {
                    "kind": "task",
                    "id": "report-task",
                    "contextId": "report-context",
                    "status": {"state": "completed"},
                    "artifacts": [
                        {"artifactId": "intro", "parts": parts[:2]},
                        {"artifactId": "results", "parts": parts[2:]},
                    ],
                },
            },
        )

    gateway._rpc_transport = httpx.MockTransport(upstream)
    async with gateway_http(gateway) as http:
        client = await ClientFactory.connect(
            "http://localhost:8000", ClientConfig(httpx_client=http)
        )
        message = create_text_message_object(content="Report")
        replies = [reply async for reply in client.send_message(message)]

    (reply,) = replies
    assert isinstance(reply, Message)
    assert reply.task_id == "report-task"
    assert reply.context_id == "report-context"
    assert [
        part.model_dump(by_alias=True, exclude_none=True) for part in reply.parts
    ] == parts
