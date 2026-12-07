"""Review an MCP classification request made by a Marie AgentExecutor."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Awaitable, Callable

from docarray import DocList
from docarray.documents import TextDoc
from marie.agent import openai_model
from strands.tools.mcp import MCPClient

from marie.executor.agent import AgentExecutor


async def classify_document(
    aimock_url: str, review: Callable[[str], Awaitable[bool]]
) -> str:
    """Run the fixture task through the executor and return the model's final reply."""
    root = aimock_url.rstrip("/")
    model = openai_model("aimock", base_url=f"{root}/v1", api_key="unused")
    with MCPClient(
        url=f"{root}/mcp", tool_filters={"allowed": ["classify_document"]}
    ) as mcp:
        tools = mcp.list_tools_sync()
        if not tools:
            raise RuntimeError("The AIMock server must advertise classify_document.")
        with AgentExecutor(
            model=model, tools=tools, review_tool_call=review
        ) as executor:
            response = await executor.execute_endpoint(
                docs=DocList[TextDoc]([TextDoc(text="Classify document doc_12345.")])
            )
            return response[0].text


async def review_in_terminal(proposal: str) -> bool:
    print(proposal)
    try:
        answer = await asyncio.to_thread(input, "Send this request to MCP? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aimock-url", default="http://127.0.0.1:4010")
    args = parser.parse_args()
    print(asyncio.run(classify_document(args.aimock_url, review_in_terminal)))
