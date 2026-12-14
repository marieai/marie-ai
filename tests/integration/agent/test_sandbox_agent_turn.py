"""Exercise two scheduled agent turns with the real profile and a synthetic model."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
import yaml
from strands import Agent, tool
from strands.types import Snapshot

from deploy.marie_sandbox.protocol import invocation
from marie.executor.agent.agent_turn import CHECKPOINT_LIMIT, AgentTurn, _messages
from marie.executor.agent.sandbox_allocation import APPLICATION, digest, snapshot
from marie.executor.agent.sandbox_contracts import (
    AttemptDeployment,
    ClaimInput,
    resolve_binding,
)
from marie.executor.agent.sandbox_worker import _CURRENT, AttemptWorker
from marie.query_planner.agent_turn import plan_agent_turn
from marie.query_planner.base import PlannerInfo, QueryPlanRegistry
from marie.scheduler.planner_util import query_plan_work_items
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
            return Agent(**{**kwargs, 'tools': [lookup]})

        output = io.StringIO()
        with (
            patch('marie.agent.Agent', agent),
            patch('marie.agent.openai_model', return_value=self.model),
            patch.object(sys, 'stdin', io.StringIO(json.dumps(request))),
            contextlib.redirect_stdout(output),
        ):
            runpy.run_path(str(ROOT / 'profiles/default/agent.py'))
        return json.dumps({'text': output.getvalue()}).encode()

    async def invoke(self, item, payload: bytes) -> bytes:
        return await asyncio.to_thread(self._run, payload)


async def test_agent_continuity_across_workers(monkeypatch, sandbox_releases):
    org, user, thread = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(QueryPlanRegistry, '_plans', {NAME: plan_agent_turn})
    monkeypatch.setenv('MODEL_URL', 'https://example.invalid')
    monkeypatch.setenv('MODEL_ID', 'fake')
    monkeypatch.delenv('MCP_SERVER_URL', raising=False)
    monkeypatch.setenv('MARIE_FIRECRACKER_NODE', 'host')
    monkeypatch.setenv('TEST_CHECKPOINT', base64.b64encode(os.urandom(32)).decode())
    flow = yaml.safe_load((ROOT / 'flow-canary.yml').read_text())
    flow['executors'][0]['uses']['with']['sandbox']['checkpoint_key_env'] = (
        'TEST_CHECKPOINT'
    )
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
            assert (await repo.create_dag_with_jobs(work.dag_id, plan, jobs, work))[0]
            job = jobs[0]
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
            _, identity = snapshot(job.data)
            c = ClaimInput(
                job_id=job.id,
                run_attempt_id=attempt,
                run_owner='owner',
                organization_id=org,
                route=APPLICATION,
                dispatch_epoch=1,
                worker_incarnation=worker.incarnation,
                host_id='host',
                input_digest=identity,
            )
            binding = resolve_binding(
                deployment, APPLICATION, 'default', organization_id=org
            )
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
                    claim, row = await store.claim_and_record(tx, c, binding)
                item = worker.lifecycle.restore(row, claim)
                with pytest.raises(PermissionError):
                    await AgentTurn.load(worker.pool, claim, uuid4(), 'TEST_CHECKPOINT')
                if not index:
                    await tx.execute(
                        "UPDATE marie_runtime.organization_membership SET status='suspended' WHERE user_id=%s",
                        user,
                    )
                    with pytest.raises(PermissionError):
                        await AgentTurn.load(
                            worker.pool, claim, message, 'TEST_CHECKPOINT'
                        )
                    await tx.execute(
                        "UPDATE marie_runtime.organization_membership SET status='active' WHERE user_id=%s",
                        user,
                    )
                turn = await AgentTurn.load(
                    worker.pool, claim, message, 'TEST_CHECKPOINT'
                )
                if index:
                    assert (
                        len(
                            Snapshot.from_dict(json.loads(turn.session)).data[
                                'messages'
                            ]
                        )
                        == 4
                    )
                token = _CURRENT.set((item, turn))
                try:
                    answer = await worker.execute(
                        task,
                        'System',
                        {'job_id': job.id, 'payload': job.data['metadata']},
                        submitted_task=task,
                    )
                finally:
                    _CURRENT.reset(token)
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
                        messages = json.loads(
                            turn.cipher.decrypt(
                                compact[:12], compact[12:], turn._scope()
                            )
                        )['data']['messages']
                        assert messages == [oversized[0], oversized[-1]]
                    filtered, calls = turn._checkpoint('Redacted')
                    assert not calls
                    recovered = turn.cipher.decrypt(
                        filtered[:12], filtered[12:], turn._scope()
                    )
                    assert (
                        b'private-tool-value' not in recovered
                        and b'Found it' not in recovered
                    )
                    assert b'Redacted' in recovered
                    # The oldest turn contains a tool pair. Dropping just the
                    # first two messages would strand its result at the start.
                    pair = [turn.current[0], turn.current[-1]]
                    for history in (turn.current + pair * 62, [*oversized, *pair]):
                        with patch.object(
                            turn, 'session', json.dumps({'data': {'messages': history}})
                        ):
                            saved, _ = turn._checkpoint(answer)
                        raw = turn.cipher.decrypt(saved[:12], saved[12:], turn._scope())
                        assert len(raw) <= CHECKPOINT_LIMIT
                        assert (
                            json.loads(raw)['data']['messages']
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
        assert b'private-tool-value' not in await tx.fetchval(
            "SELECT agent_snapshot FROM marie_runtime.agent_thread"
        )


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
