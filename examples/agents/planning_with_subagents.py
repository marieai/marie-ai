"""Plan a document review, delegate the steps, and report the findings."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from marie.agent import Agent, openai_model
from strands.hooks import BeforeToolCallEvent
from strands.models import Model
from strands.tools.mcp import MCPClient
from strands.vended_plugins.todos import Todos


def show_step(event: BeforeToolCallEvent) -> None:
    """Display the lead's plan updates and the task it hands each specialist."""
    call = event.tool_use
    if call["name"] == "todo_write":
        print("Plan")
        for item in call["input"]["todos"]:
            print(f"  [{item['status']}] {item['content']}")
    else:
        print(f"Delegate to {call['name']}: {call['input']['input']}")


def plan_review(model: Model, mcp_url: str, task: str) -> str:
    """Run a model-led plan with classification and review specialists."""
    with (
        Agent(
            name="document_classifier",
            description="Classify a document by ID and return its classification record.",
            model=model,
            tools=[
                MCPClient(url=mcp_url, tool_filters={"allowed": ["classify_document"]})
            ],
            system_prompt="Use classify_document for the requested ID and return the JSON record.",
            callback_handler=None,
        ) as classifier,
        Agent(
            name="queue_reviewer",
            description="Recommend a review queue from a classification record.",
            model=model,
            system_prompt=(
                "Apply this example's routing policy: invoices with confidence at least 0.95 "
                "go to accounts payable; all other records go to manual review. Explain the choice."
            ),
            callback_handler=None,
        ) as reviewer,
        Agent(
            name="review_planner",
            model=model,
            plugins=[Todos()],
            tools=[classifier.as_tool(), reviewer.as_tool()],
            system_prompt=(
                "Write your plan with todo_write before delegating. Use document_classifier for "
                "classification, then pass its actual finding to queue_reviewer for routing. "
                "Mark a step completed only after receiving its finding. If a step fails, report what is missing. "
                "Finish with the category, confidence and recommended queue."
            ),
            callback_handler=None,
        ) as planner,
    ):
        planner.add_hook(show_step, BeforeToolCallEvent)
        return str(planner(task))


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--aimock-url", default="http://127.0.0.1:4010")
    provider.add_argument(
        "--model", help="Use your OpenAI-compatible model and MCP_SERVER_URL"
    )
    parser.add_argument(
        "--task", default="Plan the review of doc_12345 and recommend a queue."
    )
    args = parser.parse_args()
    if args.model:
        mcp_url = os.getenv("MCP_SERVER_URL")
        if not mcp_url:
            parser.error("--model requires MCP_SERVER_URL")
        model = openai_model(args.model)
    else:
        root = args.aimock_url.rstrip("/")
        mcp_url = f"{root}/mcp"
        model = openai_model("aimock", base_url=f"{root}/v1", api_key="unused")
    print(plan_review(model, mcp_url, args.task))
