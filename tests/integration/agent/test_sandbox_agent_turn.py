"""Exercise two scheduled agent turns with the real profile and a synthetic model."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import yaml
from strands import Agent, tool
from strands.types import Snapshot

from deploy.marie_sandbox.protocol import invocation
from marie.executor.agent.agent_turn import CHECKPOINT_LIMIT, AgentTurn, _messages
from marie.executor.agent.sandbox_allocation import digest
from marie.executor.agent.sandbox_contracts import AttemptDeployment
from marie.executor.agent.sandbox_worker import _CURRENT, AttemptWorker
from marie.query_planner.agent_turn import plan_agent_turn
from marie.query_planner.base import PlannerInfo, QueryPlanRegistry
from marie.scheduler.planner_util import query_plan_work_items
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.agent.reply_model import ReplyModel
from tests.events.runtime_identity import SEED_MEMBER
from tests.integration.agent.test_scheduled_agent_workflows import submission
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_durable_suspension import activate
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider

NAME = 'agent_turn'
ROOT = Path('deploy/marie_sandbox')


@pytest.mark.parametrize(
    'params', [None, 'task', {}, {'task': ' '}, {'task': 'é' * 8193}]
)
def test_agent_turn_rejects_invalid_task(params: object) -> None:
    info = PlannerInfo(
        name=NAME, base_id='0' * 32, metadata={'ref_type': NAME, 'run_params': params}
    )
    with pytest.raises(ValueError, match='Invalid scheduled agent turn'):
        plan_agent_turn(info)


def test_agent_turn_cannot_select_another_endpoint() -> None:
    info = PlannerInfo(
        name=NAME,
        base_id='0' * 32,
        metadata={
            'ref_type': NAME,
            'run_params': {'task': 'Hello'},
            'on': 'agent_executor://agent/execute-reviewed',
        },
    )
    with pytest.raises(ValueError, match='Invalid scheduled agent turn'):
        plan_agent_turn(info)


class Application(FixtureProvider):
    def __init__(self, model: ReplyModel) -> None:
        super().__init__()
        self.model = model
        self.calls = 0

    def _run(self, payload: bytes) -> bytes:
        request = invocation(payload)
        request.pop('workload')

        @tool
        def lookup() -> str:
            """Return a synthetic tool result."""
            self.calls += 1
            return 'private-tool-value'

        def agent(**kwargs):
            current = Agent(**{**kwargs, 'tools': [lookup]})
            self.session_id = current.session_id
            self.previous_count = current.state.get('count')
            current.state.set('count', (self.previous_count or 0) + 1)
            return current

        output = io.StringIO()
        with (
            patch('marie.agent.Agent', agent),
            patch('marie.agent.openai_model', return_value=self.model) as create_model,
            patch.object(sys, 'stdin', io.StringIO(json.dumps(request))),
            contextlib.redirect_stdout(output),
        ):
            runpy.run_path(str(ROOT / 'profiles/default/agent.py'))
            assert create_model.call_args.args == (request['model'],)
        return json.dumps({'text': output.getvalue()}).encode()

    async def invoke(self, item, payload: bytes) -> bytes:
        return await asyncio.to_thread(self._run, payload)


async def test_agent_continuity_across_workers(monkeypatch, sandbox_releases):
    org, user, thread = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(QueryPlanRegistry, '_plans', {NAME: plan_agent_turn})
    monkeypatch.setenv('MODEL_URL', 'https://example.invalid')
    monkeypatch.delenv('MODEL_ID', raising=False)
    monkeypatch.delenv('MCP_SERVER_URL', raising=False)
    flow = yaml.safe_load((ROOT / 'flow-canary.yml').read_text())
    settings = flow['executors'][0]['uses']['with']['sandbox']
    deployment = AttemptDeployment.from_config(settings)
    async with owned_database() as (repo, tx, config):
        await repo.create_queue(NAME)
        assert await tx.fetchval("SELECT to_regnamespace('marie_studio') IS NULL")
        assert await tx.fetchval(
            "SELECT to_regclass('marie_runtime.agent_thread') IS NOT NULL"
        )
        await tx.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org',%s,%s)",
            org,
            str(org),
            user,
        )
        await tx.execute(SEED_MEMBER, org, user, 'member')
        await tx.execute(
            'INSERT INTO marie_runtime.agent_thread(id,organization_id,user_id) VALUES (%s,%s,%s)',
            thread,
            org,
            user,
        )
        assistant = uuid4()
        await tx.execute("""INSERT INTO marie_runtime.agent_model_choices(id,preference,model)
                         VALUES (gen_random_uuid(),'default_config','system-fallback')""")
        await tx.execute(
            """INSERT INTO marie_runtime.agent_execution
               (id,model,visibility,organization_id,created_by_id,allow_step_tools)
               VALUES (%s,'agent-choice','personal',%s,%s,false)""",
            assistant,
            org,
            user,
        )
        await tx.execute(
            'UPDATE marie_runtime.agent_thread SET assistant_id=%s WHERE id=%s',
            assistant,
            thread,
        )
        turn_dags = set()
        for index, task in enumerate(('Look up demo', 'Confirm receipt')):
            message = uuid4()
            await tx.execute(
                'UPDATE marie_runtime.agent_thread SET pending_turn_id=%s', message
            )
            await tx.execute(
                "INSERT INTO marie_runtime.agent_message(id,thread_id,role,content) VALUES (%s,%s,'user',%s)",
                message,
                thread,
                task,
            )
            work = submission(NAME)
            work.dag_id = str(uuid4())
            work._organization_id = org
            work.data['metadata'] = {
                'ref_type': NAME,
                'ref_id': str(message),
                'planner': NAME,
                'run_params': {'task': task},
            }
            plan, jobs = query_plan_work_items(work)
            if not index:
                await tx.execute(
                    'UPDATE marie_runtime.agent_thread SET pending_turn_id=%s', uuid4()
                )
                with pytest.raises(PermissionError, match='Unavailable agent turn'):
                    await repo.create_dag_with_jobs(work.dag_id, plan, jobs, work)
                assert (
                    await tx.fetchval('SELECT count(*) FROM marie_scheduler.job') == 0
                )
                await tx.execute(
                    'UPDATE marie_runtime.agent_thread SET pending_turn_id=%s', message
                )
            created, admitted = await repo.create_dag_with_jobs(
                work.dag_id, plan, jobs, work
            )
            assert created
            assert admitted == work.dag_id and admitted not in turn_dags
            turn_dags.add(admitted)
            job = await repo.get_job_by_id(jobs[0].id)
            assert job.dag_id == admitted
            assert job.data['metadata']['op_params']['model'] == 'agent-choice'
            attempt = await activate(tx, job.id)
            worker = AttemptWorker(deployment, 'application')
            model = (
                ReplyModel('OK')
                if index
                else ReplyModel({'name': 'lookup', 'input': {}}, 'Found it')
            )
            worker.provider = Application(model)
            await worker.pool.initialize(config)
            store = worker.lifecycle.store
            handler = MagicMock(_deployment='agent_executor')
            handler._semaphore.validate_holder.return_value = True
            handler._job_info_client.storage.connection_pool = AsyncMock(
                return_value=worker.pool
            )
            params = {
                'job_id': str(job.id),
                'run_attempt_id': str(attempt),
                'run_owner': 'owner',
                'payload': job.data['metadata'],
            }
            try:
                async with tx.transaction():
                    assert await store.target(
                        tx,
                        job.id,
                        attempt,
                        'owner',
                        0,
                        worker.incarnation,
                        proof=digest('proof'),
                    )
                item = await worker._claim(
                    handler,
                    params,
                    '/agent/execute',
                    {
                        'marie-worker': str(worker.incarnation),
                        'marie-proof': 'proof',
                        'marie-epoch': '1',
                    },
                )
                claim = item.claim
                with pytest.raises(PermissionError):
                    await AgentTurn.load(worker.pool, claim, uuid4())
                if not index:
                    await tx.execute(
                        "UPDATE marie_runtime.organization_membership SET status='suspended' WHERE user_id=%s",
                        user,
                    )
                    with pytest.raises(PermissionError):
                        await AgentTurn.load(worker.pool, claim, message)
                    await tx.execute(
                        "UPDATE marie_runtime.organization_membership SET status='active' WHERE user_id=%s",
                        user,
                    )
                    # An unreadable prototype checkpoint must not silently reset history.
                    await tx.execute(
                        'UPDATE marie_runtime.agent_thread SET agent_snapshot=%s WHERE id=%s',
                        b'\xfflegacy',
                        thread,
                    )
                    with pytest.raises(ValueError, match='Unreadable agent snapshot'):
                        await AgentTurn.load(worker.pool, claim, message)
                    await tx.execute(
                        'UPDATE marie_runtime.agent_thread SET agent_snapshot=NULL WHERE id=%s',
                        thread,
                    )
                turn = await AgentTurn.load(worker.pool, claim, message)
                if index:
                    changed = claim.model_copy(update={'binding_digest': '0' * 64})
                    with pytest.raises(PermissionError, match='thread and deployment'):
                        await AgentTurn.load(worker.pool, changed, message)
                    assert 'owner' not in json.loads(turn.session)
                    assert (
                        len(
                            Snapshot.from_dict(json.loads(turn.session)).data[
                                'messages'
                            ]
                        )
                        == 4
                    )
                token = _CURRENT.set((item, turn, None, False))
                try:
                    answer = await worker.execute(
                        task,
                        'System',
                        params,
                        submitted_task=task,
                    )
                finally:
                    _CURRENT.reset(token)
                assert worker.provider.session_id == str(thread)
                assert worker.provider.previous_count == (1 if index else None)
                assert worker.provider.calls == (0 if index else 1)
                if index:
                    assert len(model.requests[0]) == 5
                    assert 'private-tool-value' in json.dumps(model.requests[0])
                if not index:
                    oversized = json.loads(json.dumps(turn.current))
                    oversized[2]['content'][0]['toolResult']['content'] = [
                        {'text': 'x' * 50000}
                    ]
                    with patch.object(turn, 'current', oversized):
                        compact, calls = turn._checkpoint(answer)
                        assert calls == turn.calls
                        messages = json.loads(compact)['data']['messages']
                        assert messages == [oversized[0], oversized[-1]]
                    filtered, calls = turn._checkpoint('Redacted')
                    assert not calls
                    assert (
                        b'private-tool-value' not in filtered
                        and b'Found it' not in filtered
                    )
                    assert b'Redacted' in filtered
                    # The oldest turn contains a tool pair. Dropping just the
                    # first two messages would strand its result at the start.
                    pair = [turn.current[0], turn.current[-1]]
                    for history in (turn.current + pair * 62, [*oversized, *pair]):
                        with patch.object(
                            turn, 'session', json.dumps({'data': {'messages': history}})
                        ):
                            saved, _ = turn._checkpoint(answer)
                        assert len(saved) <= CHECKPOINT_LIMIT
                        assert (
                            json.loads(saved)['data']['messages']
                            == history[4:] + turn.current
                        )
                # Losing the reservation after execution must also roll back publication.
                with pytest.raises(PermissionError):
                    async with tx.transaction():
                        await tx.execute(
                            'UPDATE marie_runtime.agent_thread SET pending_turn_id=NULL,pending_job_id=NULL'
                        )
                        assert await store.commit_result(
                            tx, claim, {'on_complete': 'done'}
                        )
                        await turn.publish(tx, answer, 'completed')
                assert (
                    await tx.fetchval(
                        'SELECT output FROM marie_scheduler.job WHERE id=%s', job.id
                    )
                    is None
                )
                async with tx.transaction():
                    assert await store.commit_result(tx, claim, {'on_complete': 'done'})
                    await turn.publish(tx, answer, 'completed')
                with pytest.raises(PermissionError):
                    await turn.publish(tx, answer, 'completed')
                assert await tx.fetchval(
                    'SELECT output FROM marie_scheduler.job WHERE id=%s', job.id
                ) == {'on_complete': 'done'}
                assert await worker.lifecycle.cleanup(
                    attempt, worker=claim, provider=worker.provider
                )
            finally:
                await worker.aclose()
            # The fixture drives the worker directly. Simulate the gateway's terminal write.
            await tx.execute(
                "UPDATE marie_scheduler.job SET state='completed',completed_on=now() WHERE id=%s",
                job.id,
            )
            assert await repo.resolve_dag_state(admitted) == 'completed'
        assert await tx.fetch(
            "SELECT task_count,jsonb_array_length(serialized_dag->'nodes') FROM marie_scheduler.dag"
        ) == [(1, 1), (1, 1)]
        records = await tx.fetch(
            "SELECT role,content,tool_call_id,tool_name,tool_success,turn_id,job_id,run_attempt_id FROM marie_runtime.agent_message ORDER BY created_at"
        )
        assert [r[0] for r in records] == [
            'user',
            'tool',
            'assistant',
            'user',
            'assistant',
        ]
        assert records[1][1:5] == (None, 'test-call', 'lookup', True)
        assert all(records[1][5:]) and records[1][5:] == records[2][5:]
        assert 'private-tool-value' not in str(records)
        assert 'forge_tool_result' not in str(records)
        saved = json.loads(
            await tx.fetchval(
                'SELECT agent_snapshot FROM marie_runtime.agent_thread WHERE id=%s',
                thread,
            )
        )
        assert saved['data']['messages'][2]['content'][0]['toolResult']['content'] == [
            {'text': 'private-tool-value'}
        ]


def test_reject_unpaired_tool_call():
    with pytest.raises(ValueError):
        _messages(
            [
                {'role': 'user', 'content': [{'text': 'one'}]},
                {
                    'role': 'assistant',
                    'content': [
                        {
                            'toolUse': {
                                'name': 'lookup',
                                'toolUseId': 'call',
                                'input': {},
                            }
                        }
                    ],
                },
                {
                    'role': 'user',
                    'content': [
                        {
                            'toolResult': {
                                'toolUseId': 'other',
                                'content': [],
                                'status': 'success',
                            }
                        }
                    ],
                },
                {'role': 'assistant', 'content': [{'text': 'ok'}]},
            ],
            'one',
        )


def test_structured_mcp_result_keeps_the_call_pair(tmp_path):
    from mcp import StdioServerParameters, stdio_client
    from strands.tools.mcp import MCPClient

    server = tmp_path / 'lookup.py'
    server.write_text(
        """from mcp.server.fastmcp import FastMCP
app = FastMCP("test")
@app.tool()
def lookup() -> dict[str, int]:
    return {"count": 3}
app.run(transport="stdio")
"""
    )
    params = StdioServerParameters(command=sys.executable, args=[str(server)])
    client = MCPClient(lambda: stdio_client(params))
    model = ReplyModel({'name': 'lookup', 'input': {}}, 'Found three')
    with Agent(model=model, tools=[client], callback_handler=None) as agent:
        agent('Lookup')
        messages = agent.take_snapshot(include=['messages']).to_dict()['data'][
            'messages'
        ]
    answer, calls = _messages(messages, 'Lookup')
    assert answer == 'Found three' and calls[0]['tool_success']
    assert set(messages[2]['content'][0]['toolResult']) == {
        'toolUseId',
        'content',
        'status',
    }
    assert 'count' in json.dumps(messages[2]['content'])


async def test_session_checkpoint_retention_and_restore() -> None:
    org, user, thread = uuid4(), uuid4(), uuid4()
    restore = 'SELECT marie_runtime.restore_agent_checkpoint(%s,%s,%s,%s)'

    async with (
        owned_database() as (_, tx, config),
        contextlib.AsyncExitStack() as stack,
    ):
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(config)
        stack.push_async_callback(pool.close)
        await tx.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org',%s,%s)",
            org,
            str(org),
            user,
        )
        await tx.execute(SEED_MEMBER, org, user, 'member')
        await tx.execute(
            'INSERT INTO marie_runtime.agent_thread(id,organization_id,user_id) VALUES (%s,%s,%s)',
            thread,
            org,
            user,
        )
        turns = [uuid4() for _ in range(4)]
        for index, message in enumerate(turns):
            job = uuid4()
            claim = SimpleNamespace(
                binding_digest='binding',
                claim_input=SimpleNamespace(
                    organization_id=org, job_id=job, run_attempt_id=uuid4()
                ),
            )
            await tx.execute(
                'UPDATE marie_runtime.agent_thread SET pending_turn_id=%s,pending_job_id=%s WHERE id=%s',
                message,
                job,
                thread,
            )
            if index == 3:
                assert not await tx.fetchval(restore, org, user, thread, turns[2])
            turn = await AgentTurn.load(pool, claim, message)
            turn.accept(
                json.dumps(
                    {
                        'schema_version': '1.0',
                        'scope': 'agent',
                        'data': {
                            'state': {'count': index},
                            'messages': [
                                {'role': 'user', 'content': [{'text': 'hello'}]},
                                {'role': 'assistant', 'content': [{'text': 'reply'}]},
                            ],
                        },
                    }
                ),
                'hello',
            )
            if index == 3:
                with pytest.raises(RuntimeError, match='rollback'):
                    async with tx.transaction():
                        await turn.publish(tx, 'reply', 'completed', checkpoint_limit=2)
                        raise RuntimeError('rollback')
                assert not await tx.fetchval(
                    'SELECT 1 FROM marie_runtime.agent_checkpoint WHERE turn_id=%s',
                    message,
                )
                assert await tx.fetchval(
                    'SELECT 1 FROM marie_runtime.agent_checkpoint WHERE turn_id=%s',
                    turns[1],
                )
            async with tx.transaction():
                await turn.publish(
                    tx, 'reply', 'completed', checkpoint_limit=2 if index else 0
                )
            if not index:
                assert not await tx.fetchval(
                    'SELECT count(*) FROM marie_runtime.agent_checkpoint'
                )
        assert (
            await tx.fetchval('SELECT count(*) FROM marie_runtime.agent_checkpoint')
            == 2
        )
        assert not await tx.fetchval(restore, org, user, thread, turns[1])
        assert not await tx.fetchval(restore, uuid4(), user, thread, turns[2])
        assert not await tx.fetchval(restore, org, uuid4(), thread, turns[2])
        assert not await tx.fetchval(restore, org, user, uuid4(), turns[2])
        assert await tx.fetchval(restore, org, user, thread, turns[2])
        saved = json.loads(
            await tx.fetchval('SELECT agent_snapshot FROM marie_runtime.agent_thread')
        )
        assert saved['data']['state'] == {'count': 2}
        assert len(saved['data']['messages']) == 6
        assert (
            await tx.fetchval('SELECT count(*) FROM marie_runtime.agent_message') == 4
        )
        await tx.execute(
            "UPDATE marie_runtime.organization_membership SET status='suspended' WHERE user_id=%s",
            user,
        )
        assert not await tx.fetchval(restore, org, user, thread, turns[3])
        await tx.execute('DELETE FROM marie_runtime.agent_thread WHERE id=%s', thread)
        assert not await tx.fetchval(
            'SELECT count(*) FROM marie_runtime.agent_checkpoint'
        )


def test_composition_inspection_respects_output_guards_and_snapshot_budget() -> None:
    claim = SimpleNamespace(
        binding_digest='a' * 64, claim_input=SimpleNamespace(run_attempt_id=uuid4())
    )
    turn = AgentTurn(uuid4(), uuid4(), uuid4(), claim)
    turn.accept(
        json.dumps(
            {
                'schema_version': '1.0',
                'scope': 'agent',
                'data': {
                    'messages': [
                        {'role': 'user', 'content': [{'text': 'hello'}]},
                        {'role': 'assistant', 'content': [{'text': 'reply'}]},
                    ]
                },
            }
        ),
        'hello',
    )
    member = {'visitId': str(uuid4()), 'input': {}, 'output': 'private'}
    tool = dict(
        visitId=member['visitId'],
        callId='call',
        name='lookup',
        success=True,
        input={},
        output='private',
    )
    turn.accept_composition([member], [tool])
    raw, calls = turn._checkpoint('reply')
    assert calls == [dict(tool_call_id='call', tool_name='lookup', tool_success=True)]
    (record,) = json.loads(raw)['compositionTurns']
    assert record['members'] == [member] and record['tools'] == [tool]
    assert record['attemptId'] == str(claim.claim_input.run_attempt_id)
    assert record['turnId'] == str(turn.message)
    raw, calls = turn._checkpoint('filtered')
    assert calls == [] and b'private' not in raw and b'reply' not in raw
    turn.accept_composition([dict(member, output='x' * CHECKPOINT_LIMIT)], [tool, tool])
    raw, calls = turn._checkpoint('reply')
    assert calls == [] and 'compositionTurns' not in json.loads(raw)
    assert len(raw) <= CHECKPOINT_LIMIT and b'reply' in raw
