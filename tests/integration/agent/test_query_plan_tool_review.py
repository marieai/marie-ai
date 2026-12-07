from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.query_planner.agent_tool_review_planner import (
    PLAN_ID,
    query_planner_agent_tool_review,
)
from marie.query_planner.base import PlannerInfo, QueryPlanRegistry
from marie.query_planner.builtin import register_all_known_planners
from marie.query_planner.model import QueryPlannersConf
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import query_plan_work_items
from marie.scheduler.state import WorkState
from tests.agent.reply_model import ReplyModel


def info(**metadata: object) -> PlannerInfo:
    return PlannerInfo(name=PLAN_ID, base_id="0" * 32, metadata=metadata)


@pytest.mark.parametrize("approve", [True, False])
async def test_scheduled_agent_waits_for_its_tool_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approve: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    for registry in ('_plans', '_metadata', '_id_to_name'):
        monkeypatch.setattr(QueryPlanRegistry, registry, {})
    register_all_known_planners(QueryPlannersConf(planners=[]))
    now = datetime.now(timezone.utc)
    submission = WorkInfo(
        name=PLAN_ID,
        data={
            "metadata": {
                "run_params": {"task": "Write the review."},
                "content_items": [{"text": "Unplanned instruction."}],
                "max_iterations": 0,
            }
        },
        state=WorkState.CREATED,
        retry_limit=0,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=60,
        keep_until=now + timedelta(days=1),
    )
    _, (job,) = query_plan_work_items(submission)
    endpoint = job.data["metadata"]["on"]
    assert endpoint == "agent_executor://agent/execute-reviewed"
    parameters, asset = await GatewayJobDistributor()._build_payload(
        job.id,
        JobInfo(status=JobStatus.PENDING, entrypoint=endpoint, metadata=job.data),
    )
    assert asset is None
    path = tmp_path / "review.txt"
    ready = asyncio.get_running_loop().create_future()
    decision = asyncio.get_running_loop().create_future()

    async def review(prompt: str) -> bool:
        ready.set_result(prompt)
        return await decision

    model = ReplyModel(
        {"name": "file_write", "input": {"path": path.name, "content": "Reviewed"}},
        "Finished",
    )
    with AgentExecutor(
        model=model, tools=["file_write"], review_tool_call=review
    ) as executor:
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            run = group.create_task(
                executor.__acall__(
                    "/" + endpoint.split("://")[1],
                    docs=DocList[AssetKeyDoc](),
                    parameters=parameters,
                    tracing_context=None,
                )
            )
            prompt = await ready
            assert job.id in prompt and "Review " in prompt
            assert (
                "file_write" in prompt and path.name in prompt and "Reviewed" in prompt
            )
            assert not run.done()
            assert not path.exists()
            assert model.requests[0][0]["content"] == [{"text": "Write the review."}]
            decision.set_result(approve)
    assert run.result()[0].text.strip() == "Finished"
    assert run.result()[0].tags["tool_reviews"] == {
        "approved": int(approve),
        "denied": int(not approve),
    }
    tool_result = model.requests[-1][-1]["content"][0]["toolResult"]
    assert tool_result["status"] == ("success" if approve else "error")
    if approve:
        assert path.read_text() == "Reviewed"
    else:
        assert not path.exists()


async def test_reviewed_route_requires_deployment_reviewer() -> None:
    model = ReplyModel("Should never run")
    with (
        AgentExecutor(model=model) as executor,
        pytest.raises(ValueError, match="review_tool_call"),
    ):
        await executor.execute_reviewed_endpoint(
            DocList[AssetKeyDoc](), {"payload": {"op_params": {"task": "Run"}}}
        )
    assert not model.requests


@pytest.mark.parametrize(
    "metadata",
    [
        {"run_params": {}},
        {"run_params": {"task": "  "}},
        {"run_params": {"task": "Run", "review_tool_call": False}},
        {"run_params": {"task": "Run"}, "on": "agent_executor://agent/execute"},
    ],
)
def test_review_plan_rejects_invalid_submission(metadata: dict) -> None:
    with pytest.raises(ValueError):
        query_planner_agent_tool_review(info(**metadata))


async def test_cancel_while_waiting_for_configured_reviewer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from examples.agents import query_plan_tool_review

    monkeypatch.chdir(tmp_path)
    ready = asyncio.Event()

    async def review(proposal: str) -> bool:
        ready.set()
        await asyncio.Future()
        return True

    monkeypatch.setattr(query_plan_tool_review, "review_tool_call", review)
    model = ReplyModel(
        {"name": "file_write", "input": {"path": "note.txt", "content": "Reviewed"}}
    )
    with AgentExecutor(
        model=model,
        tools=["file_write"],
        review_tool_call="examples.agents.query_plan_tool_review:review_tool_call",
    ) as executor:
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            run = group.create_task(
                executor.execute_reviewed_endpoint(
                    DocList[AssetKeyDoc](),
                    {
                        "job_id": "job",
                        "payload": {"op_params": {"task": "Write the note"}},
                    },
                )
            )
            await ready.wait()
            run.cancel()
        assert run.cancelled()
    assert not (tmp_path / "note.txt").exists()


def test_worker_config_rejects_non_reviewer_path() -> None:
    with pytest.raises(ValueError, match="async callable"):
        AgentExecutor(review_tool_call="json:dumps")
