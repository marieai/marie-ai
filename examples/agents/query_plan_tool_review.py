"""Run a Marie query plan locally and review the agent's proposed file write."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import httpx
from docarray import DocList
from openai import AsyncOpenAI
from strands.models.openai import OpenAIModel

from examples.agents.executor_human_in_the_loop import mock_completion
from marie.api import AssetKeyDoc
from marie.executor.agent import AgentExecutor
from marie.query_planner.agent_tool_review_planner import PLAN_ID
from marie.query_planner.base import PlannerInfo
from marie.query_planner.builtin import register_all_known_planners
from marie.query_planner.mapper import JobMetadata
from marie.query_planner.model import QueryPlannersConf
from marie.query_planner.planner import query_planner


async def review_tool_call(proposal: str) -> bool:
    print(proposal, flush=True)
    try:
        answer = await asyncio.to_thread(input, "Allow this tool call? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


async def main() -> None:
    register_all_known_planners(QueryPlannersConf(planners=[]))
    info = PlannerInfo(
        name=PLAN_ID,
        base_id=str(uuid4()),
        metadata={
            "run_params": {"task": "Append the invoice review to review-summary.txt."}
        },
    )
    (node,) = query_planner(info).nodes
    job = JobMetadata.from_task(node, PLAN_ID).metadata
    print(f"{PLAN_ID} dispatching {job.on}", flush=True)
    # Use the scheduler's mapped endpoint and payload with a local executor.
    _, route = job.on.split("://")
    async with AsyncOpenAI(
        base_url="http://offline.invalid/v1",
        api_key="unused",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock_completion)),
    ) as client:
        with AgentExecutor(
            model=OpenAIModel(model_id="offline", client=client, stream=False),
            tools=["file_write"],
            review_tool_call=review_tool_call,
        ) as executor:
            result = await executor.__acall__(
                f"/{route}",
                docs=DocList[AssetKeyDoc](),
                parameters={
                    "job_id": node.task_id,
                    "payload": {"op_params": job.op_params},
                },
                tracing_context=None,
            )
            print(result[0].text)
            print("Tool decisions:", result[0].tags["tool_reviews"])


if __name__ == "__main__":
    asyncio.run(main())
