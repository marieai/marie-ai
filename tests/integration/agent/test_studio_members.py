"""Read real Studio saves twice, across an edit to a shared descendant."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from marie.executor.agent.repository_tools import tool_descriptors

from deploy.marie_sandbox.agent_package import (
    package_root,
    package_sources,
    read_package,
)
from marie.executor.agent.sandbox_allocation import snapshot
from marie.query_planner.base import AgentQueryDefinition, Query
from marie.query_planner.mapper import JobMetadata
from marie.scheduler.agent_models import bind_agent_models
from marie.scheduler.repository_agents import (
    _admit_members,
    bind_repository_agent,
    load_member_package,
)
from tests.integration.scheduler.test_sandbox_allocations import db as db


async def test_saved_member_bundle(db: tuple) -> None:
    source = os.getenv('MARIE_TEST_STUDIO_MEMBERS')
    if not source:
        pytest.skip('launched by the Studio package Save engine test')
    fixture = Path(source)
    data = json.loads(fixture.read_text())
    org, group = data['org'], data['group']
    paths = data['paths']
    additions = [
        {'path': path, 'toolIds': [tool]}
        for path, tool in zip(paths, data['tools'], strict=True)
    ]
    query = Query(
        task_id=str(uuid4()),
        query_str='Review',
        definition=AgentQueryDefinition(
            agent_id=data['root'],
            task_description='Review',
            member_tool_ids=additions,
            params={'workload': 'repository-agent'},
        ),
    )
    meta = JobMetadata.from_task(query, 'agent_turn').model_dump()['metadata']
    op = meta['op_params']
    assert op['member_tool_ids'] == additions
    job = {'organization_id': org, 'data': {'metadata': meta}}
    pool, _ = db
    async with pool.acquire() as conn, conn.transaction():

        async def resolve(entries: list[dict]) -> dict:
            selected = {**op, 'member_tool_ids': entries}
            fields = {
                **meta,
                'op_params': selected,
                'agent_member_bundle': {'forged': True},
            }
            assert await bind_repository_agent(
                conn, job, fields, selected, agent_turn=False, fabric_group_id=group
            )
            assert 'agent_tool_grants' not in fields
            return fields['agent_member_bundle']

        async def load(bundle: dict, path: list[str], expected: str) -> tuple:
            return await load_member_package(
                conn,
                org=org,
                group=group,
                bundle=bundle,
                expected_digest=expected,
                path=path,
            )

        current = await resolve(additions)
        assert current == await resolve(additions)
        scheduled = {
            'metadata': {
                **meta,
                'agent_member_bundle': current,
                'agent_package_digest': current['rootDigest'],
                'fabric_group_id': group,
            }
        }
        snapshot(scheduled)
        scheduled['metadata']['agent_member_bundle'] = {**current, 'members': []}
        with pytest.raises(ValueError, match='Invalid scheduled member bundle'):
            snapshot(scheduled)
        assert len(current['members']) == 4
        assert current['rootGrants'] == []
        assert all(not r['grants'] for r in current['members'] if len(r['path']) == 1)
        digest = current['rootDigest']
        raw, wheel = read_package(package_root(), org, data['root'], digest)
        root = json.loads(raw)
        binding = {
            'organization_id': org,
            'target': {'agent_id': data['root'], 'manifest_digest': digest},
        }
        with pytest.raises(ValueError, match='cannot run a member composition'):
            package_sources(raw, wheel, binding)

        async def altered_root(**changes: object) -> None:
            await _admit_members(
                conn, org, {**root, **changes}, digest, group, [], additions
            )

        edge = root['members'][0]
        with pytest.raises(ValueError, match='Recursive'):
            await altered_root(members=[{**edge, 'agentId': data['root']}])
        with pytest.raises(PermissionError, match='unavailable'):
            await altered_root(members=[{**edge, 'agentId': str(uuid4())}])
        with pytest.raises(ValueError, match='locked'):
            await altered_root(allowStepTools=False)
        with pytest.raises(PermissionError, match='enclosing agent'):
            await altered_root(tools=[{'toolId': data['tools'][0], 'enabled': False}])
        pin_file = fixture.with_suffix('.pin')
        if pin_file.exists():
            pinned = json.loads(pin_file.read_text())
            assert current['digest'] != pinned['digest']
        else:
            pinned = current
            pin_file.write_text(json.dumps(pinned))
        for path, tool in zip(paths, data['tools'], strict=True):
            raw, wheel, grants = await load(pinned, path, pinned['digest'])
            assert json.loads(raw)['agentId'] == data['child']
            assert wheel and json.loads(raw)['wheel']['sha256'] == data['wheel']
            (descriptor,) = tool_descriptors(grants)
            assert descriptor['toolId'] == tool
            assert descriptor['requireApproval'] is True
        with pytest.raises(PermissionError, match='Invalid admitted'):
            await load(pinned, paths[0], '0' * 64)
        with pytest.raises(PermissionError, match='Invalid admitted'):
            await load({**pinned, 'members': []}, paths[0], pinned['digest'])
        with pytest.raises(PermissionError, match='Unknown member'):
            await load(pinned, [data['child']], pinned['digest'])
        with pytest.raises(ValueError, match='Unknown member path'):
            await resolve([{'path': [data['child']], 'toolIds': data['tools']}])
        with pytest.raises(ValueError, match='repeated'):
            await resolve([additions[0], additions[0]])
        with pytest.raises(ValueError, match='Describe when to call'):
            await bind_agent_models(conn, [job], fabric_group_id=group)
        # Roll back a real catalog withdrawal after checking both paths.
        with pytest.raises(RuntimeError, match='rollback fixture'):
            async with conn.transaction():
                await conn.execute(
                    'UPDATE marie_studio.tool_definitions SET is_enabled=false WHERE id=%s',
                    data['tools'][0],
                )
                with pytest.raises(PermissionError, match='unavailable'):
                    await load(pinned, paths[0], pinned['digest'])
                await load(pinned, paths[1], pinned['digest'])
                raise RuntimeError('rollback fixture')
