"""Independent HTTP gateway process for the opt-in HA qualification.

The production HTTP route closure is mounted without running the deployment
constructor. Executor transport and checkpoint bytes are deterministic fixtures;
gateway authentication, submission, scheduler, event router and etcd are real.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace
from uuid import uuid4


def _scheduler_mode_options(*, single_job: bool, lifecycle_events: bool) -> dict:
    if single_job:
        return {'event_bus_enabled': lifecycle_events}
    return {
        'lease_ttl_seconds': 2,
        'run_ttl_seconds': 6,
        'run_lease_renewal_interval_seconds': 1,
        'maintenance_interval': 1,
    }


def _capacity_router(scheduler, enabled: bool):
    if not enabled:
        return None
    from marie.events.routing import EventRouter
    from marie.events.targets import SchedulerTargetDispatcher

    pool = scheduler.repository._pool
    dispatch = SchedulerTargetDispatcher(scheduler, pool, fabric_group_id='ha')
    router = EventRouter(pool, dispatch)
    for channel in ('event_bus', 'event_delivery'):
        scheduler.notification_service.register_handler(channel, router.wake)
    return router


def run_gateway(settings: dict) -> None:
    with open(settings['log'], 'a', buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        asyncio.run(_serve(settings))


async def _serve(settings: dict) -> None:
    import uvicorn
    from fastapi import FastAPI
    from psycopg.rows import tuple_row
    from psycopg.types.json import Jsonb

    from marie.auth.api_key_manager import APIKeyManager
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
    from marie.scheduler import planner_util, psql
    from marie.scheduler.repository import JobRepository
    from marie.scheduler.suspension import SuspensionStore
    from marie.serve.discovery.etcd_client import EtcdClient
    from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (
        GatewayLlmDispatchRuntime,  # noqa: F401
    )
    from marie.serve.runtimes.servers import marie_gateway
    from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

    name = settings['name']
    queue_name = settings.get('queue_name', 'ha')
    executor_name = settings.get('executor_name', 'ha')
    artifacts = Path(settings['artifacts'])
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / 'base').mkdir(exist_ok=True)
    (artifacts / 'base' / 'mapper.yml').write_text(
        'model_executors: {}\nserverless_executor: ha\n'
    )
    mapper.__default_extract_dir__ = str(artifacts)
    planner_util.__default_extract_dir__ = str(artifacts)
    original_plan = planner_util.plan_to_yaml
    planner_util.plan_to_yaml = lambda plan: original_plan(
        plan, str(artifacts / 'plan.yaml')
    )
    os.environ['MARIE_ALLOW_PLANNER_REREGISTRATION'] = '1'
    executor_capacity = settings.get('job_shape') in ('single', 'diamond')
    lifecycle_events = executor_capacity and settings.get('lifecycle_events', False)
    if not lifecycle_events:
        os.environ.pop('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', None)
    APIKeyManager._keys = {}
    for scope, token in zip(settings['scopes'], settings['tokens']):
        APIKeyManager.add_key(dict(name='ha-test', api_key=token, **scope))

    def plan(_info):
        if 'plan_factory' in settings:
            return settings['plan_factory'](_info, settings)
        if settings.get('job_shape') == 'diamond':
            parents = {'root': (), 'left': ('root',), 'right': ('root',), 'join': ('left', 'right')}
        elif executor_capacity:
            parents = {'single': ()}
        else:
            parents = {'prepare': (), 'wait': ('prepare',), 'child': ('wait',)}
        ids = {role: str(uuid4()) for role in parents}
        return QueryPlan(
            nodes=[
                Query(
                    task_id=ids[role],
                    query_str=role,
                    dependencies=[ids[parent] for parent in dependencies],
                    definition=ExecutorEndpointQueryDefinition(
                        endpoint=f'{executor_name}://{role}', params={}
                    ),
                )
                for role, dependencies in parents.items()
            ]
        )

    QueryPlanRegistry.register('ha-suspension', plan)

    async def no_cron(_self):
        pass

    JobRepository.initialize_cron = no_cron
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(settings['database'], min_connections=3, max_connections=12),
        row_factory=tuple_row,
        autocommit=True,
    )
    etcd = EtcdClient(
        '127.0.0.1',
        settings['etcd_port'],
        namespace=settings['namespace'],
        timeout=3,
        retry_times=2,
    )

    class Worker:
        def __init__(self):
            self._etcd_client = etcd
            self.event_publisher = (
                EventPublisher(publish_blocking=True, subscriber_timeout_s=0)
                if executor_capacity
                else EventPublisher(worker_count=2, publish_blocking=True)
            )
            self.tasks = set()

        def job_info_client(self):
            return self

        async def get_info(self, job):
            row = await pool.fetchrow(
                'SELECT status,entrypoint,run_owner,run_attempt_id,end_time,runtime_env FROM public.ha_runtime WHERE id=%s',
                job,
            )
            return (
                JobInfo(
                    status=JobStatus(row[0]),
                    entrypoint=row[1],
                    run_owner=row[2],
                    run_attempt_id=str(row[3]),
                    end_time=row[4],
                    runtime_env=row[5],
                )
                if row
                else None
            )

        async def get_job_status(self, job):
            info = await self.get_info(job)
            return info.status if info else None

        async def handle_job_status_notification(self, _payload):
            pass

        async def publish(self, job, info, status, runtime_env=None):
            await pool.execute(
                'UPDATE public.ha_runtime SET status=%s,end_time=%s,runtime_env=%s WHERE id=%s AND run_attempt_id=%s',
                status.value,
                int(time.time() * 1000) if status.is_attempt_terminal() else None,
                Jsonb(runtime_env),
                job,
                info.run_attempt_id,
            )
            await self.event_publisher.publish(
                status,
                dict(
                    job_id=job,
                    run_owner=info.run_owner,
                    run_attempt_id=info.run_attempt_id,
                    jobinfo_replace_kwargs={'runtime_env': runtime_env},
                ),
            )
            if not executor_capacity:
                await self.event_publisher.join()

        async def submit_job(
            self,
            *,
            submission_id,
            entrypoint,
            metadata,
            confirmation_event,
            run_owner,
            run_attempt_id,
            **_kwargs,
        ):
            await pool.execute(
                '''INSERT INTO public.ha_runtime(id,status,entrypoint,run_owner,run_attempt_id)
                VALUES(%s,'RUNNING',%s,%s,%s) ON CONFLICT(id) DO UPDATE SET status=EXCLUDED.status,
                entrypoint=EXCLUDED.entrypoint,run_owner=EXCLUDED.run_owner,run_attempt_id=EXCLUDED.run_attempt_id,end_time=NULL,runtime_env=NULL''',
                submission_id,
                entrypoint,
                run_owner,
                run_attempt_id,
            )
            info = await self.get_info(submission_id)
            confirmation_event.set()
            task = asyncio.create_task(self.execute(submission_id, info))
            self.tasks.add(task)

            def done(completed):
                self.tasks.discard(completed)
                if not completed.cancelled() and completed.exception() is not None:
                    asyncio.create_task(
                        pool.execute(
                            'INSERT INTO public.ha_errors(gateway,error) VALUES(%s,%s)',
                            name,
                            repr(completed.exception()),
                        )
                    )

            task.add_done_callback(done)
            return submission_id

        async def execute(self, job, info):
            row = await pool.fetchval(
                'SELECT to_jsonb(j) FROM marie_scheduler.job j WHERE id=%s', job
            )
            assert (
                row['state'] == 'active'
                and row['run_attempt_id'] == info.run_attempt_id
                and row['run_owner'] == info.run_owner
            )
            assert not await pool.fetchval(
                '''SELECT count(*) FROM marie_scheduler.job_dependencies d JOIN marie_scheduler.job p ON p.id=d.depends_on_id
                WHERE d.job_id=%s AND p.state NOT IN ('completed','skipped')''',
                job,
            )
            await pool.execute(
                'INSERT INTO public.ha_dispatch(job_id,dag_id,attempt_id,gateway,pid,suspension_id,endpoint) VALUES(%s,%s,%s,%s,%s,%s,%s)',
                job,
                row['dag_id'],
                info.run_attempt_id,
                name,
                os.getpid(),
                row['current_suspension_id'],
                info.entrypoint,
            )
            await self.publish(job, info, JobStatus.RUNNING)
            if not executor_capacity:
                while not await pool.fetchval('SELECT released FROM public.ha_control'):
                    await asyncio.sleep(0.025)
                await asyncio.sleep(0.01)
            if executor_capacity or info.entrypoint == 'ha://wait':
                if not executor_capacity and row['current_suspension_id'] is None:
                    wait = await SuspensionStore(pool).suspend(
                        job_id=job,
                        run_owner=info.run_owner,
                        run_attempt_id=info.run_attempt_id,
                        reason='external_event',
                        checkpoint=b'fixture-encrypted-checkpoint',
                        interrupt={'fixture': True},
                        proposal={'fixture': True},
                        wait_pattern={
                            'source': [
                                'urn:ha:wake:'
                                + str(row['organization_id'])
                            ],
                            'type': ['test.ha.resume'],
                        },
                        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
                    )
                    await SuspensionStore(pool).confirm_cleanup(
                        wait['id'], run_attempt_id=info.run_attempt_id
                    )
                    await self.publish(
                        job,
                        info,
                        JobStatus.SUSPENDED,
                        {
                            'job_suspension': {
                                'id': wait['id'],
                            }
                        },
                    )
                    return
                # This test artifact is deliberately separate from production human-reviewed effects.
                async with pool.acquire() as conn, conn.transaction():
                    active = await conn.fetchval(
                        'SELECT state::text FROM marie_scheduler.job WHERE id=%s AND run_owner=%s AND run_attempt_id=%s FOR UPDATE',
                        job,
                        info.run_owner,
                        info.run_attempt_id,
                    )
                    assert active == 'active'
                    await conn.execute(
                        'INSERT INTO public.ha_effect(job_id,session_id,attempt_id) VALUES(%s,%s,%s)',
                        job,
                        row['session_id'],
                        info.run_attempt_id,
                    )
            await self.publish(
                job, info, JobStatus.SUCCEEDED, {'job_output': {'fixture': True}}
            )
            await asyncio.to_thread(
                scheduler._semaphore_store.release,
                executor_name,
                job,
                run_attempt_id=info.run_attempt_id,
                owner=job,
            )

    worker = (
        settings['worker_factory'](pool, etcd, name, settings)
        if 'worker_factory' in settings
        else Worker()
    )
    scheduler = psql.PostgreSQLJobScheduler(
        dict(
            settings['database'],
            gateway_instance_id=name,
            **_scheduler_mode_options(
                single_job=executor_capacity, lifecycle_events=lifecycle_events
            ),
            queue_names=[queue_name],
            min_pool_size=2,
            max_pool_size=10,
            dag_manager={'max_concurrent_dags': settings.get('max_active_dags', 2)},
        ),
        worker,
    )
    worker.scheduler = scheduler
    capacity_task = None
    capacity_stop = asyncio.Event()
    if settings.get('observe_capacity', False):
        capacity_reads = 0
        reservation_requests = reservation_denials = 0
        reservation_statuses = {}
        actual_available = scheduler._semaphore_store.available_count_all
        actual_reserve = scheduler._reserve_semaphore_slots

        def observe_available():
            nonlocal capacity_reads
            result = actual_available()
            if result.get('ha') == 0:
                capacity_reads += 1
            return result

        async def observe_reserve(executor, jobs, run_attempt_ids):
            nonlocal reservation_requests, reservation_denials
            result = await actual_reserve(executor, jobs, run_attempt_ids)
            reservation_requests += len(result)
            for status in result.values():
                label = status.value
                reservation_statuses[label] = reservation_statuses.get(label, 0) + 1
                if label != 'reserved':
                    reservation_denials += 1
            return result

        scheduler._semaphore_store.available_count_all = observe_available
        scheduler._reserve_semaphore_slots = observe_reserve

        async def observe_capacity():
            while not capacity_stop.is_set():
                ready = await scheduler.frontier.peek_ready(64)
                eligible = await pool.fetchval(
                    '''SELECT count(*) FROM marie_scheduler.job j
                    WHERE j.name=%s AND j.state IN ('created','retry') AND j.start_after<=clock_timestamp()
                    AND (j.lease_owner IS NULL OR j.lease_expires_at<=clock_timestamp())
                    AND NOT EXISTS(SELECT 1 FROM marie_scheduler.job_dependencies d JOIN marie_scheduler.job p ON p.id=d.depends_on_id
                        WHERE d.job_id=j.id AND p.state NOT IN ('completed','skipped'))''',
                    queue_name,
                )
                holders = await asyncio.to_thread(
                    scheduler._semaphore_store.list_holders_all
                )
                available = await asyncio.to_thread(actual_available)
                await pool.execute(
                    '''INSERT INTO public.ha_capacity(gateway,pid,holders,available,eligible,frontier_ready,zero_capacity_reads,
                    reservation_requests,reservation_denials,reservation_statuses) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',
                    name,
                    os.getpid(),
                    len(holders.get('ha', {})),
                    available.get('ha', 0),
                    eligible,
                    len(ready),
                    capacity_reads,
                    reservation_requests,
                    reservation_denials,
                    Jsonb(reservation_statuses),
                )
                await asyncio.sleep(0.05)

        capacity_task = asyncio.create_task(observe_capacity())
    router = _capacity_router(scheduler, lifecycle_events) if executor_capacity else None
    await scheduler.start()
    if settings.get('database_auth'):
        APIKeyManager.use_database(scheduler.repository)

    class ObservedDispatcher(SchedulerTargetDispatcher):
        async def __call__(self, delivery_id, *args, **kwargs):
            receipt = await super().__call__(delivery_id, *args, **kwargs)
            await pool.execute(
                'INSERT INTO public.ha_routed(delivery_id,gateway,pid) VALUES(%s,%s,%s)',
                delivery_id,
                name,
                os.getpid(),
            )
            return receipt

    if not executor_capacity:
        dispatch = ObservedDispatcher(scheduler, pool, fabric_group_id='ha')
        router = EventRouter(pool, dispatch, concurrency=4, poll_seconds=0.02)
        for scope in settings['scopes'] if settings.get('configure_rules', True) else []:
            await dispatch.provision(
                'resume',
                {'type': 'resume', 'queue': 'ha', 'fabric_group_id': 'ha'},
                **scope,
            )
            await router.save_rule(
                scope['organization_id'],
                {
                    'name': 'ha-resume',
                    'pattern': {'type': ['test.ha.resume']},
                    'targets': [
                        {
                            'id': 'resume',
                            'type': 'resume',
                            'binding': 'resume',
                            'input_path': '$.data',
                        }
                    ],
                },
            )
    router_task = asyncio.create_task(router.run()) if router is not None else None

    gateway = object.__new__(marie_gateway.MarieServerGateway)
    gateway.args = {}
    gateway.logger = logging.getLogger(name)
    gateway.job_scheduler = scheduler
    gateway.gateway_instance_id = name
    gateway.event_router = router
    gateway.llm_dispatch_runtime = SimpleNamespace(
        config=SimpleNamespace(fabric_group_id='ha')
    )
    gateway._infrastructure_metric_scope = {'gateway': name}
    gateway._gateway_request_seconds = None
    gateway.semaphore_store = scheduler._semaphore_store
    gateway.desired_store = marie_gateway.DesiredStore(etcd)
    reconcile_task = asyncio.create_task(gateway._reconcile_loop(interval_s=10))
    # Use the exact production route closure and methods; skip unrelated deployments.
    code = next(
        value
        for value in marie_gateway.MarieServerGateway.__init__.__code__.co_consts
        if isinstance(value, CodeType) and value.co_name == '_extend_rest_function'
    )
    cell = (lambda: gateway).__closure__[0]
    for symbol in (
        'register_wasm_routes',
        'register_blueprint_routes',
        'register_kb_routes',
        'register_kb_catalog_routes',
    ):
        setattr(marie_gateway, symbol, lambda *args: None)
    app = FunctionType(code, vars(marie_gateway), closure=(cell,))(FastAPI())

    if executor_capacity:
        @app.post('/_qualification/capacity-changed')
        async def notify_capacity_change():
            from marie.serve.runtimes.servers.cluster_state import ClusterState

            ClusterState.notify_deployment_update()
            return {'status': 'OK'}

    @app.get('/_qualification/health')
    async def health():
        return {
            'gateway': name,
            'pid': os.getpid(),
            'owner': scheduler.lease_owner,
            'subscribed_queues': sorted(scheduler.subscribed_queues or ()),
            'active_dags': len(scheduler.dag_service.active_dags),
            **(
                {
                    'scheduler_timings': {
                        'lease_ttl_seconds': scheduler.lease_ttl_seconds,
                        'run_ttl_seconds': scheduler.run_ttl_seconds,
                        'run_lease_renewal_interval_seconds': scheduler.run_lease_renewal_interval_seconds,
                        'maintenance_interval': scheduler.maintenance_service.maintenance_interval,
                    },
                    'lifecycle_events': scheduler.repository.event_bus_enabled,
                    'executor_name': executor_name,
                    'event_router_running': router_task is not None
                    and not router_task.done(),
                }
                if executor_capacity
                else {}
            ),
        }

    async def record_requests(request, call_next):
        response = await call_next(request)
        await pool.execute(
            'INSERT INTO public.ha_http(gateway,pid,path,status) VALUES(%s,%s,%s,%s)',
            name,
            os.getpid(),
            request.url.path,
            response.status_code,
        )
        return response

    app.middleware('http')(record_requests)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host='127.0.0.1',
            port=settings['port'],
            log_level='warning',
            lifespan='off',
        )
    )
    try:
        await server.serve()
    finally:
        reconcile_task.cancel()
        await asyncio.gather(reconcile_task, return_exceptions=True)
        capacity_stop.set()
        if capacity_task is not None:
            await capacity_task
        if router_task is not None:
            router.stop()
            await router_task
        for task in list(worker.tasks):
            task.cancel()
        await asyncio.gather(*worker.tasks, return_exceptions=True)
        await scheduler.stop()
        await worker.event_publisher.stop()
        if hasattr(worker, 'aclose'):
            await worker.aclose()
        await pool.close()
        etcd.close()
