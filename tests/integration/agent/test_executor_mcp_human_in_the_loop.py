"""Exercise the executor's human review boundary against the running AIMock fixture."""

import json
import os
from typing import Any

import httpx
import pytest

from examples.agents.executor_mcp_human_in_the_loop import classify_document


@pytest.mark.skipif(
    not os.getenv("MARIE_AGENT_AIMOCK_URL"),
    reason="Requires the agent MCP AIMock fixture",
)
@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.asyncio
async def test_remote_call_follows_review(
    approved: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    send = httpx.AsyncClient.send

    async def observe(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/mcp":
            rpc = json.loads(await request.aread())
            if rpc["method"] == "tools/list":
                events.append("discovered")
            elif rpc["method"] == "tools/call":
                assert rpc["params"]["name"] == "classify_document"
                assert rpc["params"]["arguments"] == {"document_id": "doc_12345"}
                events.append("called")
        return await send(client, request, **kwargs)

    async def review(proposal: str) -> bool:
        assert "classify_document" in proposal and "doc_12345" in proposal
        events.append("reviewed")
        return approved

    monkeypatch.setattr(httpx.AsyncClient, "send", observe)
    reply = await classify_document(os.environ["MARIE_AGENT_AIMOCK_URL"], review)
    if approved:
        assert events == ["discovered", "reviewed", "called"]
        classification = json.loads(reply)
        assert classification["primary_category"] == "invoice"
        assert classification["document_id"] == "doc_12345"
    else:
        assert events == ["discovered", "reviewed"]
        assert "denied" in reply.lower()
