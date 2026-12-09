"""Concurrent gateway/scheduler qualification with a deterministic worker boundary.

PostgreSQL pools, gateway submission, scheduler loops, LISTEN notifications and
CloudEvents routing are real. The JobManager/executor boundary and etcd tickets
are local fixtures; this test does not exercise VM teardown or network transport.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from psycopg.rows import tuple_row

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.events.publish import emit
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher
from marie.job.common import JobInfo, JobStatus
from marie.job.event_publisher import EventPublisher
from marie.query_planner import mapper
from marie.query_planner.base import (
    ExecutorEndpointQueryDefinition,
    Query,
    QueryPlan,
    QueryPlanRegistry,
)
from marie.query_planner.planner import PlannerInfo
from marie.scheduler import planner_util, psql
from marie.scheduler.repository import JobRepository
from marie.scheduler.suspension import SuspensionStore
from marie.state.semaphore_store import SemaphoreReleaseResult
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.unit.serve.runtimes.gateway.test_marie_gateway_submission import (
    build_gateway,
)


class Tickets:
    """Bounded capacity fixture with the production ticket ownership contract."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.holders: dict[str, str] = {}
        self.lock = threading.Lock()
        self.high_water = 0
        self.stale_releases = 0

    def reconcile_all(self, **kwargs: Any) -> dict:
        return {}

    def available_count_all(self) -> dict[str, int]:
        with self.lock:
            return {'stress': self.capacity - len(self.holders)}

    def reserve_many(self, executor: str, ids: list[str], **kwargs: Any) -> set[str]:
        with self.lock:
            reserved = set()
            for job in ids:
                if job not in self.holders and len(self.holders) < self.capacity:
                    self.holders[job] = kwargs['run_attempt_id_by_ticket'][job]
                    reserved.add(job)
            self.high_water = max(self.high_water, len(self.holders))
            return reserved

    def renew(self, executor: str, job: str, **kwargs: Any) -> bool:
        with self.lock:
            return self.holders.get(job) == kwargs['run_attempt_id']

    def release(self, executor: str, job: str, **kwargs: Any) -> SemaphoreReleaseResult:
        with self.lock:
            current = self.holders.get(job)
            if current is not None and current != kwargs['run_attempt_id']:
                self.stale_releases += 1
                return SemaphoreReleaseResult(False, 'stale_attempt', 1)
            self.holders.pop(job, None)
            return SemaphoreReleaseResult(True, 'released', 1)


class WorkerBoundary:
    """Simulate executor outcomes while retaining real scheduler dispatch/events."""

    _etcd_client = None

    def __init__(
        self, pool: AsyncPostgresConnectionPool, tickets: Tickets, shared: dict
    ) -> None:
        self.pool = pool
        self.tickets = tickets
        self.shared = shared
        self.event_publisher = EventPublisher(worker_count=4, publish_blocking=True)
        self.tasks: set[asyncio.Task] = set()

    def job_info_client(self) -> WorkerBoundary:
        return self

    async def get_info(self, job: str) -> JobInfo | None:
        return self.shared['infos'].get(job)

    async def get_job_status(self, job: str) -> JobStatus | None:
        info = await self.get_info(job)
        return info.status if info else None

    async def handle_job_status_notification(self, payload: dict) -> None:
        pass

    async def submit_job(
        self,
        *,
        submission_id: str,
        entrypoint: str,
        metadata: dict,
        confirmation_event: asyncio.Event,
        run_owner: str,
        run_attempt_id: str,
        **kwargs: Any,
    ) -> str:
        info = JobInfo(
            status=JobStatus.RUNNING,
            entrypoint=entrypoint,
            metadata=metadata,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
        )
        self.shared['infos'][submission_id] = info
        confirmation_event.set()
        task = asyncio.create_task(self.execute(submission_id, info))
        self.tasks.add(task)

        def done(completed: asyncio.Task) -> None:
            self.tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                self.shared['errors'].append(repr(completed.exception()))

        task.add_done_callback(done)
        return submission_id

    async def publish(
        self,
        job: str,
        info: JobInfo,
        status: JobStatus,
        runtime_env: dict | None = None,
    ) -> None:
        info.status = status
        info.runtime_env = runtime_env
        if status.is_attempt_terminal():
            info.end_time = int(time.time() * 1000)
        await self.event_publisher.publish(
            status,
            {
                'job_id': job,
                'run_owner': info.run_owner,
                'run_attempt_id': info.run_attempt_id,
                'jobinfo_replace_kwargs': {'runtime_env': runtime_env},
            },
        )

    async def execute(self, job: str, info: JobInfo) -> None:
        row = await self.pool.fetchval(
            'SELECT to_jsonb(j) FROM marie_scheduler.job j WHERE id=%s', job
        )
        assert row['state'] == 'active' and row['run_attempt_id'] == info.run_attempt_id
        assert row['run_owner'] == info.run_owner
        blocked = await self.pool.fetchval(
            '''SELECT count(*) FROM marie_scheduler.job_dependencies d
            JOIN marie_scheduler.job p ON p.id=d.depends_on_id
            WHERE d.job_id=%s AND p.state NOT IN ('completed','skipped')''',
            job,
        )
        assert blocked == 0, ('dependency_order', job)
        self.shared['dispatches'].append(
            {
                'job': job,
                'attempt': info.run_attempt_id,
                'dag': row['dag_id'],
                'state': row['state'],
                'generation': row['suspension_generation'],
                'at': time.monotonic(),
                'endpoint': info.entrypoint,
            }
        )
        await self.publish(job, info, JobStatus.RUNNING)
        await asyncio.sleep(0.005)
        mode = row['data']['metadata']['stress_mode']
        generation = row['suspension_generation']
        if generation:
            origin = next(
                wait
                for wait in self.shared['waits']
                if wait['job_id'] == job and wait['generation'] == generation
            )
            await self.event_publisher.publish(
                JobStatus.SUSPENDED,
                {
                    'job_id': job,
                    'run_owner': origin['run_owner'],
                    'run_attempt_id': origin['run_attempt_id'],
                    'jobinfo_replace_kwargs': {
                        'runtime_env': {
                            'job_suspension': {
                                'id': origin['id'],
                                'generation': generation,
                            }
                        }
                    },
                },
            )
            await self.event_publisher.join()
            assert self.tickets.holders.get(job) == info.run_attempt_id
        if info.entrypoint.endswith('wait'):
            if (
                mode == 'recover'
                and generation == 1
                and job not in self.shared['crashed']
            ):
                await self.event_publisher.join()
                self.shared['crashed'].add(job)
                self.shared['infos'].pop(job, None)
                self.tickets.release('stress', job, run_attempt_id=info.run_attempt_id)
                await self.pool.execute(
                    '''UPDATE marie_scheduler.job
                    SET run_lease_expires_at=clock_timestamp()-interval '1 second' WHERE id=%s''',
                    job,
                )
                return
            cycles = 2 if mode == 'repeat' else 0 if mode == 'normal' else 1
            if generation < cycles:
                store = SuspensionStore(self.pool)
                wait = await store.suspend(
                    job_id=job,
                    run_owner=info.run_owner,
                    run_attempt_id=info.run_attempt_id,
                    reason='external_event',
                    checkpoint=b'fixture-encrypted-snapshot',
                    interrupt={'id': str(generation)},
                    proposal={'mode': mode},
                    wait_pattern={
                        'source': [
                            'urn:stress:wake:' + row['data']['hitl_scope']['tenant_id']
                        ],
                        'type': ['test.stress.resume'],
                    },
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
                )
                await store.confirm_cleanup(
                    wait['id'], run_attempt_id=info.run_attempt_id
                )
                marker = {'id': wait['id'], 'generation': wait['generation']}
                await self.publish(
                    job, info, JobStatus.SUSPENDED, {'job_suspension': marker}
                )
                await self.event_publisher.join()
                self.shared['waits'].append(wait)
                return
        await self.publish(
            job, info, JobStatus.SUCCEEDED, {'job_output': {'done': True}}
        )
        await self.event_publisher.join()
        self.tickets.release('stress', job, run_attempt_id=info.run_attempt_id)


async def eventually(
    predicate: Callable[[], Awaitable[Any]], shared: dict, *, timeout: float = 30
) -> Any:
    async with asyncio.timeout(timeout):
        while True:
            assert not shared['errors'], shared['errors']
            result = await predicate()
            if result:
                return result
            await asyncio.sleep(0.02)


@pytest.mark.timeout(120)
async def test_mixed_gateway_suspension_stress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    count = int(os.environ.get('MARIE_SUSPENSION_STRESS_DAGS', '30'))
    assert 10 <= count <= 300 and count % 10 == 0
    phase_timeout = max(30, count / 4)
    started = time.monotonic()
    shared = dict(infos={}, waits=[], dispatches=[], crashed=set(), errors=[], wakes={})
    tickets = Tickets(6)
    monkeypatch.setattr(psql, 'SemaphoreStore', lambda *a, **k: tickets)
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    monkeypatch.setenv('MARIE_ALLOW_PLANNER_REREGISTRATION', '1')
    monkeypatch.delenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', raising=False)
    monkeypatch.setattr(mapper, '__default_extract_dir__', str(tmp_path))
    monkeypatch.setattr(planner_util, '__default_extract_dir__', str(tmp_path))
    (tmp_path / 'base').mkdir()
    (tmp_path / 'base' / 'mapper.yml').write_text(
        'model_executors: {}\nserverless_executor: stress\n'
    )
    original_write = planner_util.plan_to_yaml
    monkeypatch.setattr(
        planner_util,
        'plan_to_yaml',
        lambda plan: original_write(plan, str(tmp_path / 'plan.yaml')),
    )

    async def no_cron(self: JobRepository) -> None:
        pass

    monkeypatch.setattr(JobRepository, 'initialize_cron', no_cron)

    def plan(info: PlannerInfo) -> QueryPlan:
        ids = [str(uuid4()) for _ in range(3)]
        return QueryPlan(
            nodes=[
                Query(
                    task_id=ident,
                    query_str=role,
                    dependencies=[] if i == 0 else [ids[i - 1]],
                    definition=ExecutorEndpointQueryDefinition(
                        endpoint='stress://' + role, params={}
                    ),
                )
                for i, (ident, role) in enumerate(
                    zip(ids, ['prepare', 'wait', 'child'])
                )
            ]
        )

    QueryPlanRegistry.register('suspension-stress', plan)
    async with owned_database() as (_, conn, config):
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(
            dict(config, min_connections=4, max_connections=16),
            row_factory=tuple_row,
            autocommit=True,
        )
        schedulers, managers, router_task = [], [], None
        try:
            scopes, keys = [], []
            for index in range(2):
                org, tenant = uuid4(), uuid4()
                await pool.execute(
                    "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Stress',%s,%s)",
                    org,
                    str(org),
                    uuid4(),
                )
                await pool.execute(
                    "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES(%s,%s,'Stress',%s)",
                    tenant,
                    org,
                    str(tenant),
                )
                scope = dict(organization_id=str(org), tenant_id=str(tenant))
                scopes.append(scope)
                key = KeyGenerator.generate_key('mas_')
                APIKeyManager.add_key(dict(name='stress', api_key=key, **scope))
                keys.append(key)
                manager = WorkerBoundary(pool, tickets, shared)
                scheduler = psql.PostgreSQLJobScheduler(
                    dict(
                        config,
                        gateway_instance_id=f'stress-{index}',
                        queue_names=['stress'],
                        maintenance_interval=1,
                        lease_ttl_seconds=2,
                        run_ttl_seconds=30,
                        run_lease_renewal_interval_seconds=1,
                        min_pool_size=2,
                        max_pool_size=8,
                        dag_manager={'max_concurrent_dags': 6},
                    ),
                    manager,
                )
                managers.append(manager)
                schedulers.append(scheduler)
                await scheduler.start()
            dispatch = SchedulerTargetDispatcher(
                schedulers[0], pool, fabric_group_id='stress'
            )
            router = EventRouter(pool, dispatch, concurrency=4, poll_seconds=0.02)
            for scope in scopes:
                await dispatch.provision(
                    'resume',
                    {'type': 'resume', 'queue': 'stress', 'fabric_group_id': 'stress'},
                    **scope,
                )
                await router.save_rule(
                    scope['organization_id'],
                    scope['tenant_id'],
                    dict(
                        name='resume',
                        pattern={'type': ['test.stress.resume']},
                        targets=[
                            {
                                'id': 'resume',
                                'type': 'resume',
                                'binding': 'resume',
                                'input_path': '$.data',
                            }
                        ],
                    ),
                )
            router_task = asyncio.create_task(router.run())
            gateway, _ = build_gateway()
            gateway.job_scheduler = schedulers[0]
            gateway.llm_dispatch_runtime.config.fabric_group_id = 'stress'
            gateway.event_router = None
            modes = ['normal', 'repeat', 'cancel', 'expire', 'recover']

            async def submit(index: int) -> str:
                reply = await gateway.handle_job_submit_command(
                    dict(
                        api_key=keys[index % 2],
                        hitl_scope=scopes[(index + 1) % 2],
                        action_type='invoke',
                        command='submit',
                        action='submit',
                        name='stress',
                        metadata=dict(
                            project_id='stress',
                            ref_type='test',
                            ref_id=str(index),
                            planner='suspension-stress',
                            stress_mode=modes[index % 5],
                        ),
                    )
                )
                assert reply.parameters['status'] == 'ok', reply.parameters
                return reply.parameters['job_id']

            dags = await asyncio.gather(*(submit(i) for i in range(count)))
            persisted_scopes = dict(await pool.fetch(
                "SELECT dag_id::text, min(data->'hitl_scope'->>'tenant_id') FROM marie_scheduler.job GROUP BY dag_id"
            ))
            assert persisted_scopes == {
                dag: scopes[index % 2]['tenant_id'] for index, dag in enumerate(dags)
            }

            async def waiting() -> bool:
                return (
                    len(shared['waits']) == count * 4 // 5
                    and not tickets.holders
                    and not any(scheduler.active_dags for scheduler in schedulers)
                )

            await eventually(waiting, shared, timeout=phase_timeout)
            first_wave = list(shared['waits'])
            assert (
                await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job WHERE state='suspended'"
                )
                == count * 4 // 5
            )
            assert (
                await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.job WHERE state='suspended' AND (run_owner IS NOT NULL OR run_attempt_id IS NOT NULL OR lease_owner IS NOT NULL OR run_lease_expires_at IS NOT NULL)"
                )
                == 0
            )
            sessions = dict(
                await pool.fetch('SELECT id,session_id FROM marie_scheduler.job')
            )
            for scheduler in schedulers:
                await scheduler.stop()
                await scheduler.start()
            restarted = time.monotonic()

            async def wake(wait: dict, *, foreign: bool = False) -> dict:
                scope = {
                    'organization_id': wait['organization_id'],
                    'tenant_id': wait['tenant_id'],
                }
                if foreign:
                    scope = next(
                        s for s in scopes if s['tenant_id'] != wait['tenant_id']
                    )
                else:
                    shared['wakes'].setdefault(
                        (wait['job_id'], wait['generation']), time.monotonic()
                    )
                async with pool.acquire() as connection, connection.transaction():
                    return await emit(
                        connection,
                        **scope,
                        source='urn:stress:wake:' + scope['tenant_id'],
                        type='test.stress.resume',
                        id=('foreign-' if foreign else '') + wait['id'],
                        data={
                            'suspension_id': wait['id'],
                            'generation': wait['generation'],
                        },
                    )

            foreign = first_wave[0]
            await wake(foreign, foreign=True)

            async def rejected() -> int:
                return await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.event_delivery WHERE last_error IS NOT NULL"
                )

            await eventually(rejected, shared, timeout=phase_timeout)
            assert (
                await pool.fetchval(
                    'SELECT state::text FROM marie_scheduler.job WHERE id=%s',
                    foreign['job_id'],
                )
                == 'suspended'
            )

            ready = []
            for wait in first_wave:
                mode = wait['proposal']['mode']
                if mode == 'cancel':
                    await schedulers[0].repository.cancel_pending_jobs_for_dag(
                        wait['dag_id']
                    )
                    await schedulers[0].repository.resolve_dag_state(wait['dag_id'])
                elif mode == 'expire':
                    await pool.execute(
                        "UPDATE marie_scheduler.job_suspension SET expires_at=clock_timestamp()-interval '1 second' WHERE id=%s",
                        wait['id'],
                    )
                else:
                    ready.append(wait)
            receipts = await asyncio.gather(
                *(wake(wait) for wait in ready for _ in range(3))
            )
            for scheduler in schedulers:
                await scheduler.maintenance_service.expire()
            await asyncio.gather(
                *(
                    wake(wait)
                    for wait in first_wave
                    if wait['proposal']['mode'] in {'cancel', 'expire'}
                )
            )

            async def second_cycle() -> bool:
                return (
                    len(shared['waits']) == count
                    and len(shared['crashed']) == count // 5
                )

            await eventually(second_cycle, shared, timeout=phase_timeout)
            second_wave = shared['waits'][len(first_wave) :]
            receipts += await asyncio.gather(
                *(wake(wait) for wait in second_wave for _ in range(3))
            )

            # Delayed origin outcomes race with second-cycle execution.
            for wait in ready:
                await schedulers[0].handle_job_event(
                    JobStatus.SUCCEEDED.value,
                    {
                        'job_id': wait['job_id'],
                        'run_owner': wait['run_owner'],
                        'run_attempt_id': wait['run_attempt_id'],
                    },
                )

            async def finished() -> bool:
                return (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.dag WHERE state IN ('completed','failed')"
                    )
                    == count
                    and not tickets.holders
                )

            await eventually(finished, shared, timeout=phase_timeout)

            async def deliveries_finished() -> bool:
                rows = dict(
                    await pool.fetch(
                        'SELECT status,count(*) FROM marie_scheduler.event_delivery GROUP BY status'
                    )
                )
                return rows == {'succeeded': count * 3 // 5, 'dead': count * 2 // 5 + 1}

            await eventually(deliveries_finished, shared, timeout=phase_timeout)
            assert (
                dict(await pool.fetch('SELECT id,session_id FROM marie_scheduler.job'))
                == sessions
            )
            rows = await pool.fetch(
                "SELECT data->'metadata'->>'stress_mode',state::text,retry_count,job_level FROM marie_scheduler.job"
            )
            assert len(rows) == count * 3
            for mode, state, retries, level in rows:
                assert retries == (1 if mode == 'recover' and level == 1 else 0), (
                    mode,
                    state,
                    retries,
                    level,
                )
                if mode not in {'cancel', 'expire'}:
                    assert state == 'completed'
                elif level == 2:
                    assert state == 'completed'
                elif level == 1:
                    assert state == ('cancelled' if mode == 'cancel' else 'expired')
                else:
                    assert state == 'cancelled'
            assert not await pool.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE state='active' OR lease_owner IS NOT NULL OR run_owner IS NOT NULL OR run_lease_expires_at IS NOT NULL"
            )
            assert len({row['attempt'] for row in shared['dispatches']}) == len(
                shared['dispatches']
            )
            assert len(shared['dispatches']) == count * 17 // 5
            assert await pool.fetchval(
                'SELECT count(*) FROM marie_scheduler.job_attempt'
            ) == len(shared['dispatches'])
            assert not await pool.fetchval(
                "SELECT count(*) FROM (SELECT job_id FROM marie_scheduler.job_attempt WHERE terminal_accepted AND terminal_work_state='completed' GROUP BY job_id HAVING count(*)>1) duplicate"
            )
            assert tickets.high_water <= tickets.capacity
            assert tickets.stale_releases >= count * 3 // 5
            publication_counts = Counter(receipt['status'] for receipt in receipts)
            assert publication_counts == {
                'accepted': count * 3 // 5,
                'duplicate': count * 6 // 5,
            }
            first_dispatch = {}
            for row in shared['dispatches']:
                if row['generation']:
                    first_dispatch.setdefault(
                        (row['job'], row['generation']), row['at']
                    )
            latencies = sorted(
                first_dispatch[key] - shared['wakes'][key] for key in first_dispatch
            )
            metrics = dict(
                dags=count,
                jobs=len(rows),
                dispatches=len(shared['dispatches']),
                wait_generations=len(shared['waits']),
                crashes=len(shared['crashed']),
                max_active_tickets=tickets.high_water,
                final_tickets=len(tickets.holders),
                stale_ticket_releases_rejected=tickets.stale_releases,
                elapsed_seconds=round(time.monotonic() - started, 3),
                after_restart_seconds=round(time.monotonic() - restarted, 3),
                wake_publications=dict(publication_counts),
                rejected_wake_deliveries=count * 2 // 5 + 1,
                wake_dispatch_latency_seconds=dict(
                    median=statistics.median(latencies),
                    p95=latencies[int((len(latencies) - 1) * 0.95)],
                    maximum=max(latencies),
                ),
                pool=pool.stats(),
                boundaries=__doc__,
            )
            evidence = Path(
                os.environ.get(
                    'MARIE_SUSPENSION_STRESS_REPORT',
                    str(tmp_path / 'stress-report.json'),
                )
            )
            evidence.write_text(json.dumps(metrics, indent=2, default=str))
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in metrics.items()
                        if k not in {'wake_receipts', 'pool', 'boundaries'}
                    }
                )
            )
        except BaseException:
            diagnostic = dict(
                states=await pool.fetch(
                    "SELECT data->'metadata'->>'stress_mode',state::text,count(*) FROM marie_scheduler.job GROUP BY 1,2 ORDER BY 1,2"
                ),
                deliveries=await pool.fetch(
                    'SELECT status,last_error,count(*) FROM marie_scheduler.event_delivery GROUP BY 1,2'
                ),
                holders=tickets.holders,
                workers=[len(manager.tasks) for manager in managers],
                waits=len(shared['waits']),
                crashed=list(shared['crashed']),
                errors=shared['errors'],
            )
            print('STRESS_FAILURE ' + json.dumps(diagnostic, default=str))
            raise
        finally:
            if router_task:
                router_task.cancel()
                await asyncio.gather(router_task, return_exceptions=True)
            for manager in managers:
                if manager.tasks:
                    await asyncio.gather(*manager.tasks, return_exceptions=True)
            for scheduler in schedulers:
                await scheduler.stop()
            for manager in managers:
                await manager.event_publisher.stop()
            await pool.close()
