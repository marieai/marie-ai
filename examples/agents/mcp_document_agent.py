"""Use a Marie agent to classify a fixture document through an MCP server."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from marie.agent import Agent, openai_model
from strands.tools.mcp import MCPClient
from strands.vended_interventions.hitl import HumanInTheLoop


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aimock-url", help="Use a local AIMock server for both model and tools"
    )
    parser.add_argument("--task", default="Classify document doc_12345.")
    parser.add_argument(
        "--review", action="store_true", help="Ask before each MCP tool call"
    )
    args = parser.parse_args()
    if args.aimock_url:
        root = args.aimock_url.rstrip("/")
        mcp_url = f"{root}/mcp"
        model = openai_model("aimock", base_url=f"{root}/v1", api_key="unused")
    else:
        mcp_url = os.getenv("MCP_SERVER_URL")
        model_id = os.getenv("OPENAI_MODEL")
        if not mcp_url or not model_id:
            parser.error("set MCP_SERVER_URL and OPENAI_MODEL, or pass --aimock-url")
        model = openai_model(model_id)
    with Agent(
        model=model,
        tools=[MCPClient(url=mcp_url)],
        interventions=[HumanInTheLoop(ask="stdio")] if args.review else None,
        callback_handler=None,
    ) as agent:
        print(agent(args.task, limits={"turns": 3}))


if __name__ == "__main__":
    main()
