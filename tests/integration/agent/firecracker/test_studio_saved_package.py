"""Consume the package and turn committed by Studio's PostgreSQL engine test."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pytest

from deploy.marie_sandbox.agent_package import package_root, read_package, sha256
from marie.query_planner.agent_turn import plan_agent_turn
from marie.query_planner.base import PlannerInfo, QueryPlan
from marie.query_planner.mapper import JobMetadata
from marie.scheduler.agent_models import bind_agent_models
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import query_plan_work_items
from marie.scheduler.state import WorkState
from tests.integration.agent.firecracker.conftest import local_node as local_node
from tests.integration.agent.firecracker.test_claimed_sandbox import (
    run_claimed_application,
)
from tests.integration.scheduler.test_sandbox_allocations import db as db


async def test_studio_saved_package(db, local_node, tmp_path, monkeypatch):
    source = os.getenv('MARIE_TEST_STUDIO_AGENT_TURN')
    if not source:
        pytest.skip('launched by the Studio package Save engine test')
    request = Path(source)
    fixture = json.loads(request.read_text())
    envelope = fixture['command']
    organization = UUID(envelope['metadata']['organization_id'])
    session = envelope['name'] == 'agent_turn'
    if session:
        plan = plan_agent_turn(
            PlannerInfo(
                name='agent_turn',
                base_id=fixture['baseId'],
                metadata=envelope['metadata'],
            )
        )
        (node,) = plan.nodes
        submission = JobMetadata.from_task(node, 'agent_turn').model_dump()['metadata']
        data = {'metadata': {**envelope['metadata'], **submission}}
    else:
        now = datetime.now(timezone.utc)
        owner = WorkInfo(
            id=fixture['baseId'],
            name=envelope['name'],
            data={'metadata': envelope['metadata']},
            state=WorkState.CREATED,
            start_after=now,
            keep_until=now + timedelta(days=1),
            retry_limit=1,
            retry_delay=1,
            retry_backoff=False,
            expire_in_seconds=60,
        )
        owner._event_plan = QueryPlan.model_validate(fixture['plan'])
        _, (node,) = query_plan_work_items(owner)
        data = node.data
    job = {'organization_id': organization, 'data': data}
    pool, store = db
    async with pool.acquire() as conn:
        await bind_agent_models(
            conn, [job], agent_turn=session, fabric_group_id=fixture['groupId']
        )
    metadata = job['data']['metadata']
    assert metadata['agent_package_digest'] == fixture['manifestDigest']
    raw, wheel = read_package(
        package_root(), str(organization), fixture['agentId'], fixture['manifestDigest']
    )
    assert sha256(wheel) == fixture['wheelDigest']
    manifest = json.loads(raw)
    selection = {key: manifest[key] for key in ('modelId', 'modelSettings', 'output')}
    assert metadata['agent_model_selection'] == selection
    structured = selection['output'] != 'text'
    if 'workspace canary' in metadata['op_params']['task']:
        assert session
        expected = {'file_read', 'file_write', 'file_edit'}
        if 'without shell' not in metadata['op_params']['task']:
            expected.add('shell')
        assert {g['binding'] for g in metadata['agent_tool_grants']} == expected
    elif not fixture['expectFailure']:
        direct = [entry['toolId'] for entry in manifest['tools'] if entry['enabled']]
        (identity,) = direct if session else metadata['op_params']['step_tool_ids']
        assert metadata['agent_tool_grants'] == [
            {
                'toolId': identity,
                'binding': 'get_node_defaults' if session else 'get_node_types',
                'fromStep': not session,
            }
        ]
    await run_claimed_application(
        db,
        local_node,
        tmp_path,
        monkeypatch,
        count=2,
        workload={'workload': 'repository-agent', 'contract': 'repository_agent'},
        task=metadata['op_params']['task'],
        expected_text='{"count":4294967297,"status":null}'
        if structured
        else 'canary passed',
        package_job=job,
        expect_failure=fixture['expectFailure'],
    )
    admitted = await pool.fetchrow(
        f"""SELECT j.dag_id, j.output->'structured' AS structured,
                   r.binding#>>'{{target,manifest_digest}}' AS manifest_digest
            FROM {store.schema}.job j
            JOIN {store.schema}.execution_resource r ON r.job_id=j.id
            WHERE j.organization_id=%s AND j.data#>>'{{metadata,agent_package_digest}}'=%s""",
        organization,
        fixture['manifestDigest'],
    )
    assert admitted['manifest_digest'] == fixture['manifestDigest']
    assert admitted['structured'] == (
        {'count': 4294967297, 'status': None}
        if structured and not fixture['expectFailure']
        else None
    )
    request.with_suffix('.receipt').write_text(str(admitted['dag_id']))
