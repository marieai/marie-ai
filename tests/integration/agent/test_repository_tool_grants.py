"""Run the read-only tool through a real claim and the runtime catalog."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from opentelemetry import trace

from marie.executor.agent.repository_activity import ToolActivity, invocation_span
from marie.executor.agent.sandbox_contracts import Binding
from marie.executor.agent.sandbox_recovery import Lifecycle
from marie.executor.agent.sandbox_worker import AttemptWorker
from marie.scheduler.repository_agents import _admit_tools
from tests.fixtures.agent_traces import agent_traces as agent_traces
from tests.fixtures.agent_traces import export_attempts
from tests.integration.scheduler.test_sandbox_allocations import db as db
from tests.integration.scheduler.test_sandbox_allocations import prepare


@pytest.fixture
async def tools_catalog(db):
    schema = Path(__file__).resolve().parents[3] / 'config/psql/schema'
    pool, _ = db
    await pool.execute('CREATE SCHEMA marie_runtime')
    try:
        await pool.execute("""
            CREATE TABLE marie_runtime.fabric_groups (
                group_id text PRIMARY KEY, is_enabled boolean DEFAULT true, metadata jsonb);
        """)
        for name in ('139_shared_catalog.sql', '140_agent_catalog.sql', '146_agent_web_tools.sql', '149_agent_system_tools.sql'):
            await pool.execute((schema / name).read_text())
        await pool.execute(
            "INSERT INTO marie_runtime.agent_tool_grants(tool_id,visibility,binding) "
            "SELECT gen_random_uuid(),'system',binding FROM unnest("
            "ARRAY['get_node_defaults','get_node_types','file_read','file_write','web_search','web_fetch','execute_python','publish_artifact']) binding"
        )
        rows = await pool.fetch(
            'SELECT tool_id,binding FROM marie_runtime.agent_tool_grants'
        )
        yield {row['binding']: str(row['tool_id']) for row in rows}
    finally:
        await pool.execute('DROP SCHEMA marie_runtime CASCADE')


@pytest.fixture
async def admitted_tools(db, tools_catalog):
    pool, _ = db
    org, agent = uuid4(), uuid4()
    defaults, types = (
        tools_catalog['get_node_defaults'],
        tools_catalog['get_node_types'],
    )
    digest = 'a' * 64
    assigned = {'toolId': defaults, 'enabled': True}
    manifest = {'tools': [assigned], 'allowStepTools': True}

    await pool.execute(
        "INSERT INTO marie_runtime.agent_execution (id,visibility,organization_id,tools,allow_step_tools,package_digest) "
        "VALUES (%s,'organization',%s,%s::jsonb,%s,%s)",
        agent,
        org,
        json.dumps(manifest.get('tools', [])),
        manifest.get('allowStepTools', False),
        digest,
    )
    async with pool.acquire() as tx, tx.transaction():
        grants = await _admit_tools(tx, org, agent, manifest, [types])
        assert await _admit_tools(tx, org, agent, manifest, []) == [grants[0]]
        with pytest.raises(ValueError, match='does not allow'):
            await _admit_tools(
                tx, org, agent, {**manifest, 'allowStepTools': False}, [types]
            )
        with pytest.raises(PermissionError):
            await _admit_tools(tx, uuid4(), agent, manifest, [])
    read, write = tools_catalog['file_read'], tools_catalog['file_write']
    await pool.execute(
        "INSERT INTO marie_runtime.fabric_groups (group_id,metadata) VALUES ('guest',%s::jsonb)",
        json.dumps({'agentSystemTools': ['file_read', 'file_write']}),
    )
    async with pool.acquire() as tx, tx.transaction():
        grants = await _admit_tools(tx, org, agent, manifest, [types, read, write], 'guest')
        with pytest.raises(PermissionError):
            await _admit_tools(tx, org, agent, manifest, [read], 'other')
    op = {
        'task': 'Review',
        'workload': 'repository-agent',
        'agent_id': str(agent),
        'step_tool_ids': [types, read, write],
    }
    data = {
        'metadata': {
            'on': 'agent_executor://agent/execute',
            'agent_package_digest': digest,
            'agent_tool_grants': grants,
            'fabric_group_id': 'guest',
            'op_params': op,
        }
    }
    return org, agent, data, manifest


async def claim_attempt(db, admitted_tools):
    org, agent, data, _ = admitted_tools
    digest = data['metadata']['agent_package_digest']
    pool, store = db
    claim_input, installed = await prepare(db, organization_id=org, data=data)
    binding = Binding.model_validate(
        {
            **installed.model_dump(),
            'target': {
                **installed.target.model_dump(),
                'workload': 'repository-agent',
                'contract': 'repository_agent',
                'agent_id': agent,
                'manifest_digest': digest,
            },
        }
    )
    # A first launch gets its deployment pin as part of worker claim.
    await pool.execute(
        f"UPDATE {store.schema}.job SET sandbox='{{}}' WHERE id=%s", claim_input.job_id
    )
    worker = object.__new__(AttemptWorker)
    worker.lifecycle = Lifecycle(pool, store.schema)
    async with pool.acquire() as tx, tx.transaction():
        claim, row = await store.claim_and_record(tx, claim_input, binding)
        item = worker.lifecycle.restore(row, claim)
        dag = await tx.fetchval(
            f'SELECT dag_id FROM {store.schema}.job WHERE id=%s', claim_input.job_id
        )
    return worker, replace(item, dag_id=str(dag))


async def test_concurrent_attempts_with_same_call_id(
    db, admitted_tools, tools_catalog, agent_traces
):
    tool_id = tools_catalog['get_node_defaults']
    barrier = asyncio.Barrier(2)

    async def invoke(tokens: int) -> str:
        worker, item = await claim_attempt(db, admitted_tools)
        for phase in ('launching', 'ready', 'running'):
            await worker.lifecycle.check(item.claim, phase)
        with invocation_span(item) as span:
            activity = ToolActivity(item, None)
            await asyncio.wait_for(barrier.wait(), 10)
            arguments = {'method': 'BRANCH'}
            result = await worker._dispatch_repository_tool(
                item, 'same', tool_id, arguments, activity=activity
            )
            assert result['evaluation_mode'] == 'first_match'
            with pytest.raises(PermissionError, match='Repeated'):
                await worker._dispatch_repository_tool(
                    item, 'same', tool_id, arguments, activity=activity
                )
            activity.observe(
                {
                    'usage': {
                        'inputTokens': tokens,
                        'outputTokens': 1,
                        'totalTokens': tokens + 1,
                    }
                }
            )
            span.add_event('agent.invocation.result')
            span.set_status(trace.StatusCode.OK)
        return str(item.claim.claim_input.job_id)

    with trace.get_tracer('test').start_as_current_span('shared transport') as parent:
        jobs = await asyncio.gather(invoke(10), invoke(20))
    spans = agent_traces.get_finished_spans()
    roots = [s for s in spans if s.name == 'agent.invoke']
    tools = [s for s in spans if s.name == 'agent.tool.dispatch']
    assert len(roots) == len(tools) == len({s.context.trace_id for s in roots}) == 2
    for root in roots:
        (tool,) = [s for s in tools if s.context.trace_id == root.context.trace_id]
        assert root.parent is None
        assert root.links[0].context == parent.get_span_context()
        assert tool.parent.span_id == root.context.span_id
        for key in ('marie.job_id', 'marie.run_attempt_id', 'marie.dag_id'):
            assert root.attributes[key] == tool.attributes[key]
        assert (
            root.attributes['llm.token_count.prompt']
            == (10, 20)[jobs.index(root.attributes['marie.job_id'])]
        )
        assert [e.name for e in tool.events] == [
            'agent.tool.proposed',
            'agent.tool.decision',
            'agent.tool.call',
            'agent.tool.result',
        ]
        assert 'BRANCH' not in tool.to_json()
    export_attempts(agent_traces)


async def test_expired_during_approval_cannot_dispatch(
    db, admitted_tools, tools_catalog, monkeypatch
):
    _, store = db
    _, _, data, _ = admitted_tools
    tool_id = tools_catalog['get_node_defaults']
    grant = next(
        g for g in data['metadata']['agent_tool_grants'] if g['toolId'] == tool_id
    )
    grant['requireApproval'] = True
    worker, item = await claim_attempt(db, admitted_tools)
    for phase in ('launching', 'ready', 'running'):
        await worker.lifecycle.check(item.claim, phase)

    async def consume(tx, *args):
        await tx.execute(
            f'UPDATE {store.schema}.job SET run_lease_expires_at=clock_timestamp() WHERE id=%s',
            item.claim.claim_input.job_id,
        )

    handler = Mock()
    monkeypatch.setattr(
        'marie.executor.agent.sandbox_worker.call_repository_tool', handler
    )
    activity = ToolActivity(item, SimpleNamespace(call=None, member=None, consume=consume))
    with pytest.raises(PermissionError, match='Expired'):
        await worker._dispatch_repository_tool(
            item, 'lookup', tool_id, {'method': 'BRANCH'}, activity=activity
        )
    handler.assert_not_called()


async def test_admission_and_live_tool_call(
    db, tools_catalog, admitted_tools, agent_traces
):
    pool, store = db
    _, agent, _, manifest = admitted_tools
    (assigned,) = manifest['tools']
    defaults, types = (
        tools_catalog['get_node_defaults'],
        tools_catalog['get_node_types'],
    )
    read, write = tools_catalog['file_read'], tools_catalog['file_write']
    worker, item = await claim_attempt(db, admitted_tools)
    claim = item.claim
    claim_input = claim.claim_input
    activity = ToolActivity(item, None)

    async def call(item, ident, arguments):
        return await worker._dispatch_repository_tool(
            item, str(uuid4()), ident, arguments, activity=activity
        )

    with pytest.raises(PermissionError, match='Expired'):
        await call(item, defaults, {'method': 'BRANCH'})
    for phase in ('launching', 'ready', 'running'):
        await worker.lifecycle.check(claim, phase)
    assert (await call(item, defaults, {'method': 'BRANCH'}))[
        'evaluation_mode'
    ] == 'first_match'
    assert (await call(item, types, {}))['total'] > 1
    with pytest.raises(PermissionError, match='outside'):
        await call(item, str(uuid4()), {})
    with pytest.raises(ValueError, match='Invalid arguments'):
        await call(item, defaults, {'method': 'BRANCH', 'endpoint': '/invoke'})

    # Withdraw write after admission. The worker must recheck the actual run target.
    await pool.execute(
        "UPDATE marie_runtime.fabric_groups SET metadata=%s::jsonb WHERE group_id='guest'",
        json.dumps({'agentSystemTools': ['file_read']}),
    )
    with pytest.raises(PermissionError, match='unavailable'):
        await call(item, write, {'path': 'report.txt', 'content': 'blocked'})
    denied = agent_traces.get_finished_spans()[-1]
    assert denied.attributes['marie.tool_id'] == write
    assert denied.events[1].attributes['decision'] == 'deny'
    assert all(e.name != 'agent.tool.call' for e in denied.events)
    assert 'blocked' not in denied.to_json()
    assert await call(item, read, {'path': 'report.txt'}) == {
        'executeInBox': 'file_read'
    }
    activity.finish('success')

    async def save(**changes):
        await pool.execute(
            'UPDATE marie_runtime.agent_execution SET tools=%s::jsonb, allow_step_tools=%s WHERE id=%s',
            json.dumps(changes.get('tools', manifest['tools'])),
            changes.get('allowStepTools', manifest['allowStepTools']),
            agent,
        )

    await save(allowStepTools=False)
    with pytest.raises(PermissionError, match='unavailable'):
        await call(item, types, {})
    assert (await call(item, defaults, {'method': 'NOOP'}))['endpoint'] == 'noop'
    await save(tools=[{**assigned, 'enabled': False}])
    with pytest.raises(PermissionError, match='unavailable'):
        await call(item, defaults, {'method': 'BRANCH'})
    await save()
    await pool.execute(
        "UPDATE marie_runtime.agent_tool_grants SET visibility='disabled' WHERE tool_id=%s",
        defaults,
    )
    with pytest.raises(PermissionError, match='unavailable'):
        await call(item, defaults, {'method': 'BRANCH'})
    await pool.execute(
        "UPDATE marie_runtime.agent_tool_grants SET visibility='system' WHERE tool_id=%s", defaults
    )
    await pool.execute(
        "UPDATE marie_runtime.agent_tool_grants SET binding='get_node_types' WHERE tool_id=%s",
        defaults,
    )
    with pytest.raises(PermissionError, match='changed'):
        await call(item, defaults, {'method': 'BRANCH'})

    # The attempt is initially runnable. Hold the catalog row until the DB clock
    # crosses each fence while the dispatch transaction is actually waiting there.
    for table, key, clock in (
        ('job', 'id', 'run_lease_expires_at'),
        ('execution_resource', 'job_id', 'deadline'),
    ):
        async with pool.acquire() as writer, writer.transaction():
            await writer.fetchval(
                'SELECT tool_id FROM marie_runtime.agent_tool_grants WHERE tool_id=%s FOR UPDATE',
                types,
            )
            expires = await pool.fetchval(
                f"UPDATE {store.schema}.{table} SET {clock}=clock_timestamp()+interval '1 second' "
                f"WHERE {key}=%s RETURNING {clock}",
                claim_input.job_id,
            )
            pending = asyncio.create_task(call(item, types, {}))
            async with asyncio.timeout(5):
                while not await pool.fetchval(
                    """SELECT EXISTS(SELECT FROM pg_stat_activity
                       WHERE wait_event_type='Lock' AND query LIKE
                         'SELECT marie_runtime.agent_package_tool_allowed(%')"""
                ):
                    if pending.done():
                        await pending
                        pytest.fail(
                            'Tool call returned before the catalog row was unlocked'
                        )
                    await asyncio.sleep(0.01)
            await writer.execute(
                'SELECT pg_sleep(GREATEST(0, EXTRACT(epoch FROM %s::timestamptz-clock_timestamp())) + 0.02)',
                expires,
            )
        with pytest.raises(PermissionError, match='Expired'):
            await pending
        await pool.execute(
            f"UPDATE {store.schema}.{table} SET {clock}=clock_timestamp()+interval '30 seconds' WHERE {key}=%s",
            claim_input.job_id,
        )

    await pool.execute(
        f"UPDATE {store.schema}.job_attempt SET terminal_at=now() WHERE run_attempt_id=%s",
        claim_input.run_attempt_id,
    )
    with pytest.raises(PermissionError, match='Expired'):
        await call(item, types, {})


async def test_web_dispatch_rechecks_each_grant(
    db, admitted_tools, tools_catalog, monkeypatch, agent_traces
):
    from unittest.mock import AsyncMock

    from marie.executor.agent import repository_web

    pool, _ = db
    org, agent, data, manifest = admitted_tools
    search, fetch = tools_catalog['web_search'], tools_catalog['web_fetch']
    async with pool.acquire() as tx, tx.transaction():
        with pytest.raises(PermissionError):
            await _admit_tools(tx, org, agent, manifest, [search], 'guest')
        await tx.execute(
            "UPDATE marie_runtime.fabric_groups SET metadata=%s::jsonb WHERE group_id='guest'",
            json.dumps({'agentSystemTools': ['web_search', 'web_fetch']}),
        )
        for owner, runtime in [(uuid4(), 'guest'), (org, 'other')]:
            with pytest.raises(PermissionError):
                await _admit_tools(tx, owner, agent, manifest, [search], runtime)
        grants = await _admit_tools(tx, org, agent, manifest, [search, fetch], 'guest')
    data['metadata']['agent_tool_grants'] = grants
    data['metadata']['op_params']['step_tool_ids'] = [search, fetch]
    worker, item = await claim_attempt(db, admitted_tools)
    for phase in ('launching', 'ready', 'running'):
        await worker.lifecycle.check(item.claim, phase)
    activity = ToolActivity(item, None)
    execute = AsyncMock(return_value={'text': 'private web result'})
    monkeypatch.setattr(repository_web, 'call_web_tool', execute)

    async def call(ident: str, arguments: dict) -> dict | str:
        return await worker._dispatch_repository_tool(
            item, str(uuid4()), ident, arguments, activity=activity
        )

    query = {'query': 'private search term'}
    with pytest.raises(ValueError):
        await call(search, {**query, 'url': 'https://example.org'})
    execute.assert_not_awaited()
    assert await call(search, query) == execute.return_value
    execute.assert_awaited_once_with('web_search', query)
    attrs = agent_traces.get_finished_spans()[-1].attributes
    assert attrs['marie.search.provider'] == 'Exa'
    assert attrs['marie.search.retry_count'] == 0
    assert attrs['marie.search.result_count'] == 0
    await pool.execute(
        "UPDATE marie_runtime.fabric_groups SET metadata=%s::jsonb WHERE group_id='guest'",
        json.dumps({'agentSystemTools': ['web_fetch']}),
    )
    with pytest.raises(PermissionError):
        await call(search, query)
    args = {'url': 'https://example.org/private-path'}
    assert await call(fetch, args) == execute.return_value
    execute.assert_awaited_with('web_fetch', args)
    assert execute.await_count == 2
    for span in agent_traces.get_finished_spans():
        assert 'private' not in span.to_json()


@pytest.mark.parametrize('guarded', [False, True])
async def test_session_tools_publish_only_the_winning_reply(
    db, admitted_tools, tools_catalog, guarded
):
    from unittest.mock import AsyncMock

    from marie.executor.agent.agent_turn import AgentTurn
    from marie.executor.agent.repository_files import call_workspace

    pool, _ = db
    org, agent, data, manifest = admitted_tools
    owner, thread, message = uuid4(), uuid4(), uuid4()
    schema = Path(__file__).resolve().parents[3] / 'config/psql/schema'
    await pool.execute(
        'CREATE TABLE marie_runtime.organization_membership (organization_id uuid, user_id uuid, status text, UNIQUE(organization_id,user_id))'
    )
    for name in ('132_agent_conversations.sql', '150_agent_artifacts.sql'):
        await pool.execute((schema / name).read_text())
    names = ['execute_python', 'publish_artifact']
    ids = [tools_catalog[name] for name in names]
    manifest['tools'] = [{'toolId': ident, 'enabled': True} for ident in ids]
    await pool.execute('UPDATE marie_runtime.agent_execution SET tools=%s::jsonb WHERE id=%s',
                       json.dumps(manifest['tools']), agent)
    async with pool.acquire() as tx, tx.transaction():
        with pytest.raises(PermissionError):
            await _admit_tools(tx, org, agent, manifest, [], 'guest')
        await tx.execute(
            "UPDATE marie_runtime.fabric_groups SET metadata=%s::jsonb WHERE group_id='guest'",
            json.dumps({'agentSystemTools': names}),
        )
        grants = await _admit_tools(tx, org, agent, manifest, [], 'guest')
    data['metadata'].update(agent_tool_grants=grants, ref_type='agent_turn', ref_id=str(message))
    del data['metadata']['op_params']['step_tool_ids']
    worker, item = await claim_attempt(db, admitted_tools)
    await pool.execute("INSERT INTO marie_runtime.organization_membership VALUES (%s,%s,'active')", org, owner)
    await pool.execute(
        "INSERT INTO marie_runtime.agent_thread(id,user_id,organization_id,pending_turn_id,pending_job_id) VALUES (%s,%s,%s,%s,%s)",
        thread, owner, org, message, item.claim.claim_input.job_id,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_session_pins(thread_id,agent_id,organization_id,manifest_digest,runtime_group_id) VALUES (%s,%s,%s,%s,'guest')",
        thread, agent, org, 'a' * 64,
    )
    await pool.execute(
        "INSERT INTO marie_runtime.agent_message(id,thread_id,role,content) VALUES (%s,%s,'user','Review')",
        message, thread,
    )
    for phase in ('launching', 'ready', 'running'):
        await worker.lifecycle.check(item.claim, phase)
    turn = await AgentTurn.load(pool, item.claim, message)
    activity = ToolActivity(item, None)
    exchange = AsyncMock(side_effect=[b'P42', b'Fsynthetic file'])
    args = {'activity': activity, 'turn': turn, 'workspace_exchange': exchange}
    execute = worker._dispatch_repository_tool
    assert await execute(item, 'calc', ids[0], {'code': 'print(6 * 7)'}, **args) == {'stdout': '42'}
    with pytest.raises(ValueError):
        await execute(item, 'invalid', ids[1], {'name': '../file'}, **args)
    meta = await execute(item, 'attach', ids[1], {'name': 'result.txt'}, **args)
    assert meta['size'] == 14
    assert not await pool.fetchval('SELECT count(*) FROM marie_runtime.agent_artifact')
    await pool.execute("UPDATE marie_runtime.fabric_groups SET metadata='{}'")
    with pytest.raises(PermissionError):
        await execute(item, 'denied', ids[0], {'code': 'print(1)'}, **args)
    assert exchange.await_count == 2
    turn.calls = [{'tool_call_id': 'attach', 'tool_name': names[1], 'tool_success': True}]
    turn.current = [{'role': 'user', 'content': [{'text': 'Review'}]},
                    {'role': 'assistant', 'content': [{'text': 'Done'}]}]
    async with pool.acquire() as tx, tx.transaction():
        await turn.publish(tx, 'Redacted' if guarded else 'Done', 'completed')
    result = await pool.fetchval('SELECT content FROM marie_runtime.agent_artifact')
    if guarded:
        assert result is None
        return
    assert bytes(result) == b'synthetic file'
    following = uuid4()
    await pool.execute('UPDATE marie_runtime.agent_thread SET pending_turn_id=%s,pending_job_id=%s', following, item.claim.claim_input.job_id)
    source = {'input_id': meta['id']}
    resume = AsyncMock(return_value=b'Pdone')
    turn.message = following
    await call_workspace(pool, turn, resume, names[0], 'revise', source)
    resume.assert_awaited_once_with(names[0], ('result.txt', b'synthetic file'))
    await pool.execute("UPDATE marie_runtime.organization_membership SET status='inactive'")
    assert 'error' in await call_workspace(pool, turn, resume, names[0], 'inactive', source)
    await pool.execute("UPDATE marie_runtime.organization_membership SET status='active'")
    turn.thread = uuid4()
    assert 'error' in await call_workspace(pool, turn, resume, names[0], 'other', source)
    assert resume.await_count == 1
