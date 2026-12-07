"""Delegate document classification to a specialist, then choose who answers."""

from __future__ import annotations

import argparse

from marie.agent import Agent, openai_model
from strands.models import Model
from strands.tools.mcp import MCPClient


def review_document(
    model: Model, mcp_url: str, task: str, *, handoff: bool = False
) -> str:
    """Let the specialist return its finding to the lead agent or directly to the caller."""
    with Agent(
        name="document_classifier",
        description="Classify a document by ID and return the classification record.",
        model=model,
        system_prompt="Use classify_document for the requested ID and return its JSON record.",
        tools=[MCPClient(url=mcp_url, tool_filters={"allowed": ["classify_document"]})],
        callback_handler=None,
    ) as specialist:
        with Agent(
            name="review_lead",
            model=model,
            system_prompt=(
                "Ask document_classifier to classify the requested document. "
                "When you receive the record, summarize its category and confidence for the reviewer."
            ),
            tools=[specialist.as_tool(delegate=handoff)],
            callback_handler=None,
        ) as lead:
            return str(lead(task))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aimock-url", default="http://127.0.0.1:4010")
    parser.add_argument(
        "--strategy",
        choices=["synthesize", "handoff"],
        default="synthesize",
        help="Let the lead summarize the finding or let the specialist answer directly.",
    )
    args = parser.parse_args()
    root = args.aimock_url.rstrip("/")
    model = openai_model("aimock", base_url=f"{root}/v1", api_key="unused")
    print(
        review_document(
            model,
            f"{root}/mcp",
            "Review document doc_12345.",
            handoff=args.strategy == "handoff",
        )
    )
