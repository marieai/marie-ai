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
from tests.fixtures.agent_traces import agent_traces as agent_traces
from tests.fixtures.agent_traces import export_attempts
from tests.integration.agent.firecracker.conftest import local_node as local_node
from tests.integration.agent.firecracker.test_claimed_sandbox import (
    run_claimed_application,
)
from tests.integration.scheduler.test_sandbox_allocations import db as db


async def test_studio_saved_package(
    db, local_node, tmp_path, monkeypatch, agent_traces
):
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
    spec = manifest.get('composition')
    specialist = bool(manifest.get('members')) and not spec
    scratch = 'scratch canary' in metadata['op_params']['task']
    if spec:
        assert metadata['agent_member_bundle']['composition'] == spec
    elif scratch:
        (member,) = metadata['agent_member_bundle']['members']
        assert [g['binding'] for g in member['grants']] == ['file_read']
    elif specialist:
        (member,) = metadata['agent_member_bundle']['members']
        assert not metadata.get('agent_tool_grants')
        assert [g['binding'] for g in member['grants']] == (
            [] if session else ['get_node_defaults']
        )
    elif 'managed web canary' in metadata['op_params']['task']:
        assert session and os.getenv('MARIE_TEST_LIVE_WEB_TOOLS') == '1'
        assert {g['binding'] for g in metadata['agent_tool_grants']} == {'web_search', 'web_fetch'}
    elif 'workspace canary' in metadata['op_params']['task']:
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
        else 'Workspace preserved'
        if scratch
        else (
            'Parent received evidence 1' if session else 'Parent received canary passed'
        )
        if specialist
        else 'canary passed',
        package_job=job,
        expect_failure=fixture['expectFailure'],
    )
    admitted = await pool.fetchrow(
        f"""SELECT j.dag_id, j.id, r.run_attempt_id, j.output->'structured' AS structured,
                   j.output->'agentMetrics' AS metrics,
                   r.binding#>>'{{target,manifest_digest}}' AS manifest_digest
            FROM {store.schema}.job j
            JOIN {store.schema}.execution_resource r ON r.job_id=j.id
            WHERE j.organization_id=%s AND j.data#>>'{{metadata,agent_package_digest}}'=%s""",
        organization,
        fixture['manifestDigest'],
    )
    assert admitted['manifest_digest'] == fixture['manifestDigest']
    if 'branch-defaults' in manifest.get('skillDescriptions', {}):
        metrics = admitted['metrics']
        assert metrics['bootMs'] > 0
        assert metrics['skill']['name'] == 'branch-defaults'
        assert metrics['skill']['method'] == 'bm25'
        assert metrics['skill']['score'] > 0
    assert admitted['structured'] == (
        {'count': 4294967297, 'status': None}
        if structured and not fixture['expectFailure']
        else None
    )
    spans = agent_traces.get_finished_spans()
    (root,) = [s for s in spans if s.name == 'agent.invoke']
    tools = [s for s in spans if s.name == 'agent.tool.dispatch']
    if 'managed web canary' in metadata['op_params']['task']:
        assert admitted['metrics']['searchDetailsVersion'] == 1
        (search,) = [t for t in tools if t.attributes.get('tool.name') == 'web_search']
        assert search.attributes['marie.search.provider'] == 'Exa'
        assert search.attributes['marie.search.result_count'] == 1
        assert search.attributes['marie.search.retry_count'] == 0
        assert 'Strands Agents SDK documentation' not in search.to_json()
        assert 'https://' not in str(search.attributes)
    parent = root
    if spec and fixture['expectFailure']:
        expected = (
            'failed'
            if spec['kind'] == 'graph'
            else 'invalidOutput'
            if structured
            else 'maxTransfers'
        )
        assert root.attributes['marie.stop_reason'] == expected
        visits = [s for s in spans if s.name == 'agent.member']
        assert len(visits) == (2 if spec['kind'] == 'graph' else 1)
        assert all(s.attributes['marie.specialist'] != 'Join' for s in visits)
    elif spec:
        summary = await pool.fetchval(
            f"SELECT data#>'{{metadata,agent_composition_run}}' FROM {store.schema}.job WHERE id=%s",
            admitted['id'],
        )
        assert summary['stopReason'] == 'completed'
        expected = (
            ['Left', 'Right', 'Join']
            if spec['kind'] == 'graph'
            else ['Researcher', 'Coder', 'Researcher']
        )
        assert [v['name'] for v in summary['visits']] == expected
        visits = sorted(
            [s for s in spans if s.name == 'agent.member'], key=lambda s: s.start_time
        )
        assert [s.attributes['marie.visit_id'] for s in visits] == [
            v['visitId'] for v in summary['visits']
        ]
        assert all(s.parent.span_id == root.context.span_id for s in visits)
        if spec['kind'] == 'swarm':
            assert summary['transfers'] == 2 and summary['limits'] == spec
        else:
            assert visits[1].start_time < visits[0].end_time < visits[2].start_time
    if specialist:
        (parent,) = [s for s in spans if s.name == 'agent.specialist']
        assert parent.parent.span_id == root.context.span_id
        assert parent.attributes['marie.specialist'] == 'Reader'
        assert len(tools) == (3 if scratch else 0 if session else 1)
    session_id = admitted['dag_id']
    if session:
        session_id = await pool.fetchval(
            'SELECT thread_id FROM marie_runtime.agent_message WHERE id=%s',
            UUID(metadata['ref_id']),
        )
    for span in [root, *tools]:
        assert span.attributes['marie.organization_id'] == str(organization)
        is_child = bool(span.attributes.get('marie.visit_id'))
        assert span.attributes['marie.agent_id'] == (
            member['agentId'] if is_child else fixture['agentId']
        )
        assert span.attributes['marie.job_id'] == str(admitted['id'])
        assert span.attributes['marie.run_attempt_id'] == str(
            admitted['run_attempt_id']
        )
        assert span.attributes['session.id'] == str(session_id)
        assert span.attributes['marie.dag_id'] == str(admitted['dag_id'])
        assert span.end_time > span.start_time
        assert metadata['op_params']['task'] not in span.to_json()
    if fixture['expectFailure']:
        assert root.status.status_code.name == 'ERROR'
    else:
        assert root.status.status_code.name == 'OK'
        assert root.attributes['llm.token_count.total'] > 0
        assert tools or specialist or spec
    for tool in tools:
        assert tool.context.trace_id == root.context.trace_id
        assert (
            tool.parent.span_id
            == (
                parent if tool.attributes.get('marie.visit_id') else root
            ).context.span_id
        )
        proposal, decision, *calls, result = tool.events
        assert proposal.name == 'agent.tool.proposed'
        assert decision.name == 'agent.tool.decision'
        assert result.name == 'agent.tool.result'
        assert [e.name for e in calls] == (
            ['agent.tool.call'] if decision.attributes['decision'] == 'allow' else []
        )
    request.with_suffix('.receipt').write_text(str(admitted['dag_id']))
    export_attempts(agent_traces)
