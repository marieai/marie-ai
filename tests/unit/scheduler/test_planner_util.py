from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState

import marie.query_planner.mapper as mapper_module
import marie.scheduler.planner_util as planner_util
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    NoopQueryDefinition,
    Query,
    QueryPlan,
)


def test_query_plan_work_items_preserves_submission_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    extract_dir = tmp_path / 'extract'
    (extract_dir / 'base').mkdir(parents=True)
    (extract_dir / 'base' / 'mapper.yml').write_text(
        'model_executors: {}\nserverless_executor: default\n'
    )
    monkeypatch.setattr(mapper_module, '__default_extract_dir__', str(extract_dir))
    monkeypatch.setattr(planner_util, '__default_extract_dir__', str(extract_dir))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('MARIE_DEBUG_QUERY_PLANNER', raising=False)
    plan = QueryPlan(
        nodes=[
            Query(task_id='root', query_str='start', definition=NoopQueryDefinition()),
            Query(
                task_id='child',
                query_str='extract',
                dependencies=['root'],
                definition=ExecutorEndpointQueryDefinition(
                    endpoint='extract://default'
                ),
            ),
        ]
    )
    monkeypatch.setattr(planner_util, 'query_planner', lambda _: plan)
    now = datetime.now(timezone.utc)
    submitted = WorkInfo(
        id='submission',
        name='test-input-planner',
        data={
            'metadata': {'on': 'extract://direct', 'custom': ['preserved']},
            'submission_trace_context': {
                'traceparent': '00-00000000000000000000000000000001-0000000000000002-01',
                'tracestate': 'vendor=value',
            },
        },
        state=WorkState.CREATED,
        retry_limit=3,
        retry_delay=2,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=60,
        keep_until=now + timedelta(days=1),
        dependencies=['submission-parent'],
    )
    original = submitted.model_dump()

    _, jobs = planner_util.query_plan_work_items(submitted)
    diagnostic = tmp_path / 'query_plan_pretty.yaml'
    assert not diagnostic.exists()
    monkeypatch.setenv('MARIE_DEBUG_QUERY_PLANNER', 'true')
    planner_util.query_plan_work_items(submitted)
    assert 'task_id: child' in diagnostic.read_text()

    assert submitted.model_dump() == original
    assert [job.id for job in jobs] == ['root', 'child']
    assert jobs[0].dependencies == []
    assert jobs[1].dependencies == ['root']
    assert jobs[1].data['metadata']['on'] == 'extract://direct'
    restored = WorkInfo.model_validate_json(jobs[1].model_dump_json())
    assert restored.data['submission_trace_context'] == {
        'traceparent': '00-00000000000000000000000000000001-0000000000000002-01',
        'tracestate': 'vendor=value',
    }
    jobs[1].data['metadata']['custom'].append('changed')
    assert submitted.model_dump() == original


def test_package_binding_reaches_each_selected_agent_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from marie.query_planner.base import AgentQueryDefinition

    extract_dir = tmp_path / 'extract'
    (extract_dir / 'base').mkdir(parents=True)
    (extract_dir / 'base' / 'mapper.yml').write_text(
        'model_executors: {}\nserverless_executor: default\n'
    )
    monkeypatch.setattr(mapper_module, '__default_extract_dir__', str(extract_dir))
    monkeypatch.setattr(planner_util, '__default_extract_dir__', str(extract_dir))
    agent_id = '2365274e-4adb-4523-80e8-aff47fae7f66'
    additions = {'first': ['98907955-aad9-4565-8b7c-c3bc9cec57b2'], 'second': []}
    member_tools = [{'path': ['fa29a710-9705-41ff-a623-5aa105561c14'], 'toolIds': additions['first']}]
    nodes = [
        Query(
            task_id=step,
            query_str='Review record',
            definition=AgentQueryDefinition(
                agent_id=agent_id, task_description=step, params={'model': 'unused'},
                step_tool_ids=additions[step],
                member_tool_ids=member_tools if step == 'second' else [],
            ),
        )
        for step in ['first', 'second']
    ]
    monkeypatch.setattr(planner_util, 'query_planner', lambda _: QueryPlan(nodes=nodes))
    now = datetime.now(timezone.utc)
    work = WorkInfo(
        id='submission', name='test-package-planner',
        data={'metadata': {'agent_packages': [agent_id]}},
        state=WorkState.CREATED, retry_limit=1, retry_delay=1,
        retry_backoff=False, start_after=now, expire_in_seconds=60,
        keep_until=now + timedelta(days=1), dependencies=[],
    )
    _, jobs = planner_util.query_plan_work_items(work)
    assert len(jobs) == 2
    for job in jobs:
        meta = job.data['metadata']
        assert meta['on'] == 'agent_executor://agent/execute'
        assert meta['op_params'] == {
            'agent_id': agent_id, 'task': job.id,
            'workload': 'repository-agent', 'store_response': True,
            **({'step_tool_ids': additions[job.id]} if additions[job.id] else {}),
            **({'member_tool_ids': member_tools} if job.id == 'second' else {}),
        }
        assert 'agent_packages' not in meta
    assert work.data['metadata']['agent_packages'] == [agent_id]
