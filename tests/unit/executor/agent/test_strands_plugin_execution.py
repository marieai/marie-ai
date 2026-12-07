"""Verify tenant binding across the executor, Strands loop, and plugin tool."""

import json
from unittest.mock import patch

import httpx
import pytest
from docarray import DocList
from docarray.documents import TextDoc
from openai import AsyncOpenAI
from strands.models.openai import OpenAIModel

from marie.executor.agent import AgentExecutor
from marie.plugins.agent_tool import PluginTool, PluginToolSpec
from marie.plugins.daemon_client import PluginDaemonClient


@pytest.mark.asyncio
async def test_plugin_context_survives_model_loop_and_schema_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARIE_PLUGIN_DAEMON_URL", "http://example.invalid")
    responses = iter(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "lookup-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "assistant", "content": "{}"},
            {"role": "assistant", "content": '{"decision":"approve"}'},
        ]
    )

    def completion(request: httpx.Request) -> httpx.Response:
        message = next(responses)
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 1,
                "model": "smoke",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls"
                        if "tool_calls" in message
                        else "stop",
                    }
                ],
            },
        )

    tool = PluginTool(
        PluginToolSpec(tool_name="lookup", tool_ref="lookup", install_id="install")
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(completion)) as client:
        model = OpenAIModel(
            model_id="smoke",
            stream=False,
            client=AsyncOpenAI(
                api_key="local-test",
                base_url="http://example.invalid/v1",
                http_client=client,
            ),
        )
        executor = AgentExecutor(model=model, tools=[tool])
        with patch.object(
            PluginDaemonClient, "invoke", autospec=True, return_value=[]
        ) as invoke:
            docs = await executor.execute_endpoint(
                DocList[TextDoc]([TextDoc(text="Review")]),
                parameters={
                    "execution_id": "run",
                    "organization_id": "org-1",
                    "workspace_id": "ws-2",
                    "output_schema": {"type": "object", "required": ["decision"]},
                },
            )
    invoke.assert_called_once()
    daemon_client = invoke.call_args.args[0]
    assert (daemon_client.organization_id, daemon_client.workspace_id) == (
        "org-1",
        "ws-2",
    )
    assert json.loads(docs[0].text) == {"decision": "approve"}
    assert docs[0].tags["status"] == "completed"
    assert docs[0].tags["tool_calls"] == 1
    assert docs[0].tags["structured_output_attempts"] == 2
