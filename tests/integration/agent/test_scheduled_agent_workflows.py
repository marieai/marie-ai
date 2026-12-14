from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.job.job_manager import generate_job_id
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    NoopQueryDefinition,
    Query,
    QueryPlan,
    QueryPlanRegistry,
)
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import query_plan_work_items
from marie.scheduler.state import WorkState
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from tests.agent.reply_model import ReplyModel
from tests.integration.scheduler._queue_consumer_harness import owned_database

AGENT = 'agent_executor://agent/execute'
PROMPTS = ('Return the first label.', 'Return the second label.')


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    for attribute in ('_plans', '_metadata', '_id_to_name'):
        monkeypatch.setattr(QueryPlanRegistry, attribute, {})
    monkeypatch.setattr(QueryPlanRegistry, '_storage_path', None)


def publish_workflow(name: str, prompts: tuple[str, ...]) -> None:
    parallel = len(prompts) > 1
    agents = [
        Query(
            task_id=f'agent-{index}',
            query_str=prompt,
            dependencies=['start'] if parallel else [],
            definition=ExecutorEndpointQueryDefinition(
                endpoint=AGENT, params={'task': prompt, 'store_response': True}
            ),
        )
        for index, prompt in enumerate(prompts)
    ]
    nodes = agents
    if parallel:
        nodes = [
            Query(task_id='start', query_str='Start', definition=NoopQueryDefinition()),
            *agents,
            Query(
                task_id='join',
                query_str='Wait for both agents',
                dependencies=[agent.task_id for agent in agents],
                definition=NoopQueryDefinition(),
            ),
        ]
    definition = QueryPlan(nodes=nodes).model_dump(mode='json')
    assert QueryPlanRegistry.register_from_json(name, definition)


def submission(name: str) -> WorkInfo:
    now = datetime.now(timezone.utc)
    return WorkInfo(
        name=name,
        data={'metadata': {}},
        state=WorkState.CREATED,
        retry_limit=0,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=60,
        keep_until=now + timedelta(days=1),
    )


async def dispatch_agent(job: WorkInfo, prompt: str, reply: str) -> dict:
    endpoint = job.data['metadata']['on']
    params, asset = await GatewayJobDistributor()._build_payload(
        job.id,
        JobInfo(status=JobStatus.PENDING, entrypoint=endpoint, metadata=job.data),
    )
    assert asset is None
    model = ReplyModel(reply)
    with AgentExecutor(model=model, tools=[]) as executor:
        result = await executor.__acall__(
            '/' + endpoint.split('://')[1],
            docs=DocList[AssetKeyDoc](),
            parameters=params,
            tracing_context=None,
        )
    assert model.requests[0][0]['content'] == [{'text': prompt}]
    assert result[0].text == reply
    output = WorkerRequestHandler._job_output(result)
    assert output == {'text': reply}
    return output


@pytest.mark.parametrize('prompts', [PROMPTS[:1], PROMPTS], ids=['single', 'parallel'])
async def test_agents_receive_their_scheduled_prompts(
    prompts: tuple[str, ...],
) -> None:
    name = 'scheduled-agents'
    publish_workflow(name, prompts)
    submitted = submission(name)
    plan, jobs = query_plan_work_items(submitted)
    assert jobs[0].id == submitted.id
    assert query_plan_work_items(submitted)[0] == plan
    other_run = submission(name)
    assert {job.id for job in jobs}.isdisjoint(
        job.id for job in query_plan_work_items(other_run)[1]
    )
    agent_jobs = [job for job in jobs if job.data['metadata']['on'] == AGENT]
    if len(prompts) > 1:
        assert len(jobs) == 4
        assert all(job.dependencies == [jobs[0].id] for job in agent_jobs)
        assert set(jobs[-1].dependencies) == {job.id for job in agent_jobs}
    for index, (job, prompt) in enumerate(zip(agent_jobs, prompts, strict=True)):
        await dispatch_agent(job, prompt, f'Label {index}')


@pytest.mark.parametrize("selected", ["agent-choice", None])
def test_authorized_studio_agent_selection_reaches_only_its_job(selected: str | None) -> None:
    name, agent_id = 'selected-agent', generate_job_id()
    assert QueryPlanRegistry.register_from_json(name, {"nodes": [{
        "task_id": generate_job_id(), "query_str": "Review delivery",
        "definition": {"method": "AGENT", "agent_id": agent_id, "task_description": "Check the notice"},
    }]})
    work = submission(name)
    work.data['metadata']['agent_models'] = {agent_id: selected}
    _, (job,) = query_plan_work_items(work)
    metadata = job.data['metadata']
    assert metadata['on'] == AGENT
    assert metadata['op_params'] == {'task': 'Check the notice', **({'model': selected} if selected else {})}
    assert 'agent_models' not in metadata


async def test_second_submission_preserves_both_runs_and_their_answers() -> None:
    name = 'parallel-agents'
    publish_workflow(name, PROMPTS)
    async with owned_database() as (repo, conn, _):
        await repo.create_queue(name)
        expected = {}
        for run_number in (1, 2):
            submitted = submission(name)
            submitted.dag_id = generate_job_id()
            plan, jobs = query_plan_work_items(submitted)
            assert await repo.create_dag_with_jobs(
                submitted.dag_id, plan, jobs, submitted
            ) == (True, submitted.dag_id)
            for job, node in zip(jobs, plan.nodes, strict=True):
                assert job.id == node.task_id
                assert await repo.lease_jobs([job.id], 'test-worker', 60, name) == {
                    job.id
                }
                attempts = await repo.activate_from_lease(
                    [job.id], 'test-worker', 60, 'gateway'
                )
                output = {}
                if node.query_str in PROMPTS:
                    reply = f'Run {run_number}: {node.query_str}'
                    stored = await repo.get_job_by_id(job.id)
                    output = await dispatch_agent(stored, node.query_str, reply)
                    expected[job.id] = (submitted.dag_id, reply)
                assert (
                    await repo.complete_job(
                        job.id,
                        name,
                        output_metadata=output,
                        run_owner='test-worker',
                        run_attempt_id=attempts[job.id],
                    )
                    == 1
                )
        rows = await conn.fetch(
            "SELECT id, dag_id, output->>'text' FROM marie_scheduler.job WHERE name=%s AND state='completed'",
            name,
        )
        assert len(rows) == 8
        assert {
            str(job): (str(dag), reply) for job, dag, reply in rows if reply is not None
        } == expected
        assert len(expected) == 4


@pytest.mark.parametrize('settings', [{}, {'store_response': False}])
async def test_scheduled_answers_are_saved_only_on_request(settings: dict) -> None:
    params = {
        'job_id': generate_job_id(),
        'payload': {'op_params': {'task': PROMPTS[0], **settings}},
    }
    with AgentExecutor(model=ReplyModel('First label'), tools=[]) as executor:
        result = await executor.__acall__(
            '/agent/execute',
            docs=DocList[AssetKeyDoc](),
            parameters=params,
            tracing_context=None,
        )
    assert result[0].text == 'First label'
    assert WorkerRequestHandler._job_output(result) is None
