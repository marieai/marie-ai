"""Run AgentExecutor in process with an offline model and a simulated reviewer."""

from __future__ import annotations

import argparse
import asyncio
import json

import httpx
from docarray import DocList
from docarray.documents import TextDoc
from openai import AsyncOpenAI
from strands.models.openai import OpenAIModel

from marie.executor.agent import AgentExecutor


def mock_completion(request: httpx.Request) -> httpx.Response:
    """Request one file write, then echo its actual tool result back to the caller."""
    last = json.loads(request.content)["messages"][-1]
    if last["role"] == "tool":
        content = last["content"]
        if isinstance(content, list):
            content = "".join(block["text"] for block in content)
        message = {"role": "assistant", "content": content}
        reason = "stop"
    else:
        arguments = {
            "path": "review-summary.txt",
            "content": "Reviewed invoice INV-1042.\n",
            "append": True,
        }
        call = {
            "id": "review-write",
            "type": "function",
            "function": {"name": "file_write", "arguments": json.dumps(arguments)},
        }
        message = {"role": "assistant", "tool_calls": [call]}
        reason = "tool_calls"
    return httpx.Response(
        200,
        json={
            "id": "example",
            "object": "chat.completion",
            "model": "offline",
            "created": 0,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        },
    )


async def run(decision: str) -> None:
    async def mock_reviewer(proposal: str) -> bool:
        print(proposal)
        print(f"Mock reviewer chose {decision}.")
        return decision == "approve"

    # Only the model transport and the reviewer are simulated.
    async with AsyncOpenAI(
        base_url="http://offline.invalid/v1",
        api_key="unused",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock_completion)),
    ) as client:
        model = OpenAIModel(model_id="offline", client=client, stream=False)
        with AgentExecutor(
            model=model, tools=["file_write"], review_tool_call=mock_reviewer
        ) as executor:
            response = await executor.execute_endpoint(
                docs=DocList[TextDoc](
                    [TextDoc(text="Append the invoice review to review-summary.txt.")]
                )
            )
            print(response[0].text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", choices=["approve", "deny"], required=True)
    asyncio.run(run(parser.parse_args().decision))
