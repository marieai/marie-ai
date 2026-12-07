"""Check which agent owns the MCP tool and who answers after delegation."""

import json
import os
from typing import Any

import httpx
import pytest
from marie.agent import openai_model

from examples.agents.agent_with_subagent import review_document


@pytest.mark.skipif(
    not os.getenv("MARIE_AGENT_AIMOCK_URL"),
    reason="Requires the agent MCP AIMock fixture",
)
@pytest.mark.parametrize("handoff", [False, True])
def test_document_subagent_strategy(
    handoff: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = os.environ["MARIE_AGENT_AIMOCK_URL"].rstrip("/")
    steps = []
    send = httpx.AsyncClient.send

    async def observe(
        client: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(await request.aread())
            if request.url.path == "/v1/chat/completions":
                names = [tool["function"]["name"] for tool in body["tools"]]
                assert len(names) == 1
                steps.append((names[0], body["messages"][-1]["role"]))
            elif request.url.path == "/mcp" and body["method"] == "tools/call":
                assert body["params"]["arguments"] == {"document_id": "doc_12345"}
                steps.append((body["params"]["name"], "MCP"))
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", observe)
    model = openai_model("aimock", base_url=f"{root}/v1", api_key="unused")
    result = review_document(
        model, f"{root}/mcp", "Review document doc_12345.", handoff=handoff
    )
    expected = [
        ("document_classifier", "user"),  # Lead can call the specialist.
        ("classify_document", "user"),  # Only the specialist can call MCP.
        ("classify_document", "MCP"),
        ("classify_document", "tool"),
    ]
    if handoff:
        assert json.loads(result)["primary_category"] == "invoice"
    else:
        expected.append(("document_classifier", "tool"))
        assert result.strip() == "doc_12345 is an invoice (97% confidence)."
    assert steps == expected
