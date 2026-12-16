"""Exercise turn admission, job isolation and lifecycle events across owners."""

from contextlib import AsyncExitStack
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from marie.query_planner.agent_turn import plan_agent_turn
from marie.query_planner.base import QueryPlanRegistry
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.repository import JobRepository
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.services.dag_submission_service import DagSubmissionService
from marie.serve.runtimes.gateway.marie.agent_run_commands import (
    request_agent_cancellation,
)
from tests.events.runtime_identity import SEED_MEMBER
from tests.integration.agent.test_scheduled_agent_workflows import submission
from tests.integration.scheduler._queue_consumer_harness import owned_database


async def test_session_turns_use_independent_dags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = 'agent_turn'
    queues = frozenset({name})
    monkeypatch.setattr(QueryPlanRegistry, '_plans', {name: plan_agent_turn})
    org, user, thread = uuid4(), uuid4(), uuid4()
    async with owned_database() as (repo, tx, config), AsyncExitStack() as stack:
        await repo.create_queue(name)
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
        agent = uuid4()
        await tx.execute("""
            CREATE TABLE marie_runtime.agent_package_sessions (
                thread_id uuid, organization_id uuid, agent_id uuid, manifest_digest text, runtime_group_id text);
            CREATE TABLE marie_runtime.agent_package_access (
                id uuid, organization_id uuid, visibility text, created_by_id uuid);
            INSERT INTO marie_runtime.fabric_groups(group_id,name) VALUES ('default','Default')
              ON CONFLICT (group_id) DO NOTHING;
        """)
        await tx.execute(
            "INSERT INTO marie_runtime.agent_package_sessions VALUES (%s,%s,%s,repeat('a',64),'default')",
            thread,
            org,
            agent,
        )
        await tx.execute(
            "INSERT INTO marie_runtime.agent_package_access VALUES (%s,%s,'personal',%s)",
            agent,
            org,
            user,
        )
        monkeypatch.setattr(
            'marie.scheduler.repository_agents.read_package',
            lambda *_: (b'{"modelId":"test-model","tools":[]}', {}),
        )
        service = DagSubmissionService(
            repository=repo,
            dag_admission_callback=AsyncMock(),
            known_queues={name},
            notify_callback=AsyncMock(),
            is_running=lambda: True,
            submission_processed_callback=None,
            logger=MagicMock(),
        )
        previous = None
        history = {}
        for epoch, outcome in enumerate(('failed', 'cancelled', 'completed'), 1):
            turn = uuid4()
            await tx.execute(
                "INSERT INTO marie_runtime.agent_message(id,thread_id,role,content) VALUES (%s,%s,'user','hello')",
                turn,
                thread,
            )
            await tx.execute(
                'UPDATE marie_runtime.agent_thread SET pending_turn_id=%s,pending_job_id=NULL WHERE id=%s',
                turn,
                thread,
            )
            work = submission(name)
            work._organization_id = org
            work.routing_fabric_group_id = "default"
            work.data['metadata'] = {
                'ref_type': name,
                'ref_id': str(turn),
                'planner': name,
                'run_params': {'task': 'hello'},
            }
            if epoch == 2:
                work.routing_fabric_group_id = 'other'
                with pytest.raises(PermissionError):
                    await service.submit(work)
                assert await tx.fetchrow(
                    'SELECT state,task_count FROM marie_scheduler.dag WHERE id=%s',
                    previous,
                ) == ('failed', 1)
                work.routing_fabric_group_id = 'default'
            dag = await service.submit(work)
            assert dag == work.id and dag not in history
            # Even a new submission ID with queue deduplication disabled cannot
            # claim the same reserved message or leave a second DAG behind.
            duplicate = work.model_copy(
                update={'id': submission(name).id, 'policy': 'allow_all'}
            )
            with pytest.raises(PermissionError, match='Unavailable agent turn'):
                await service.submit(duplicate)
            assert not await tx.fetchval(
                'SELECT 1 FROM marie_scheduler.dag WHERE id=%s', duplicate.id
            )
            owner = JobRepository(config, dag_owner=str(epoch), dag_ttl_seconds=60)
            await owner.initialize()
            stack.push_async_callback(owner.close)
            owner.event_bus_enabled = True
            if previous:
                assert await owner.cancel_pending_jobs_for_dag(previous) == 0
            [(candidate, plan, ready)] = await owner.load_admission_batch(
                subscribed_queues=queues,
                limit=2,
                sla_interval_seconds=60,
            )
            assert candidate == dag and len(plan['nodes']) == 1
            [job] = ready
            hydrated_plan, hydrated_jobs = await owner.load_dag_and_jobs(
                dag, subscribed_queues=queues
            )
            assert hydrated_plan == plan
            assert [(dag_id, wi['id']) for dag_id, wi in hydrated_jobs] == [
                (dag, job['id'])
            ]
            assert job['data']['metadata']['op_params']['agent_id'] == str(agent)
            assert (
                job['data']['metadata']['op_params']['workload'] == 'repository-agent'
            )
            assert job['id'] == str(
                await tx.fetchval(
                    'SELECT pending_job_id FROM marie_runtime.agent_thread WHERE id=%s',
                    thread,
                )
            )
            manager = DAGManagementService(
                owner,
                MemoryFrontier(),
                {},
                subscribed_queues=queues,
                owned_admission=True,
                slot_snapshot_provider=lambda: {'agent_executor': 1},
            )
            assert await manager.hydrate_single_dag(dag)
            assert owner.dag_epochs[dag] == 1
            if previous:
                # A late completion belongs to the earlier DAG, even on the same listener.
                await manager.handle_state_change(
                    {'op': 'UPDATE', 'dag_id': previous, 'state': 'failed'}
                )
                assert manager.is_admitted(dag)
            if outcome == 'cancelled':
                # Exercise the same command Studio uses before the job is leased.
                result = await request_agent_cancellation(
                    owner,
                    job_id=job['id'],
                    organization_id=org,
                    requested_by=user,
                    reason='Cancel',
                )
                assert result['state'] == outcome
            else:
                await tx.execute(
                    'UPDATE marie_scheduler.job SET state=%s,completed_on=now() WHERE id=%s',
                    outcome,
                    job['id'],
                )
            assert await manager.resolve_dag_status(
                job['id'], await owner.get_job_by_id(job['id'])
            )
            assert not manager.is_admitted(dag)
            state = 'completed' if outcome == 'completed' else 'failed'
            history[dag] = (str(turn), state, 1)
            rows = await tx.fetch(
                'SELECT id::text,ref_id,state,task_count FROM marie_scheduler.dag'
            )
            assert {key: tuple(values) for key, *values in rows} == history
            events = await tx.fetch(
                "SELECT payload->>'id' FROM marie_scheduler.event_log WHERE payload->>'subject'=%s",
                dag,
            )
            assert {event[0] for event in events} == {
                f'{dag}/started',
                f'{dag}/{state}',
            }
            previous = dag
