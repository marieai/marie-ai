"""Opt-in multi-process HTTP/PG/etcd HA qualification with SIGKILL and restart.

Real: production invoke and event HTTP handlers, authentication, independent
gateway/scheduler/EventRouter processes, PostgreSQL leases/attempts/notifications,
CloudEvent delivery, etcd CAS capacity and the production periodic semaphore
reconciliation loop (empty deployment discovery). Fixtures: deployment construction,
executor transport/status storage, checkpoint bytes and an atomic SQL artifact.
Native Firecracker execution is qualified separately, not by this stress test.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import socket
import statistics
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
from psycopg.rows import tuple_row

from marie.events.manage_access import set_grant
from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.semaphore_store import SemaphoreStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.runtime_identity import seed_runtime_key
from tests.integration.scheduler._gateway_suspension_ha_worker import run_gateway
from tests.integration.scheduler._queue_consumer_harness import owned_database


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


async def until(predicate, *, timeout=90):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        last = await predicate()
        if last:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f'HA phase did not finish within {timeout}s: {last!r}')


async def start_gateway(settings, client):
    process = multiprocessing.get_context('spawn').Process(
        target=run_gateway, args=(settings,)
    )
    process.start()

    async def healthy():
        assert (
            process.is_alive()
        ), f"Gateway {settings['name']} exited {process.exitcode}; see {settings['log']}"
        try:
            reply = await client.get(
                f"http://127.0.0.1:{settings['port']}/_qualification/health"
            )
            return reply.json() if reply.status_code == 200 else None
        except httpx.HTTPError:
            return None

    try:
        identity = await until(healthy, timeout=60)
    except BaseException:
        process.kill()
        await asyncio.to_thread(process.join, 5)
        raise
    assert identity['pid'] == process.pid
    return process, identity


async def sql_profile(conn) -> list[dict]:
    """Summarize cumulative database work without exporting SQL text or parameters."""
    return await conn.fetchval(
        r"""
        SELECT coalesce(jsonb_agg(to_jsonb(q) ORDER BY q.total_ms DESC), '[]'::jsonb)
        FROM (
            SELECT s.queryid::text AS query_id, s.toplevel AS top_level,
                substring(lower(ltrim(s.query)) FROM '^(select|insert|with|update|delete|commit)\y') AS command,
                ARRAY(SELECT DISTINCT m[1] FROM regexp_matches(s.query,
                    '(?:marie_scheduler|marie_runtime|public)\.([a-z_][a-z_0-9]*)', 'gi') AS m
                    ORDER BY m[1]) AS relations_and_functions,
                s.calls, round(s.total_exec_time::numeric, 1) AS total_ms,
                round(s.mean_exec_time::numeric, 2) AS mean_ms,
                round(s.max_exec_time::numeric, 1) AS max_ms, s.shared_blks_hit,
                s.shared_blks_read, s.wal_bytes
            FROM pg_stat_statements AS s
            WHERE s.dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
                AND s.query ~* '^\s*(select|insert|with|update|delete|commit)\y'
                AND s.query !~* 'pg_stat_statements'
            ORDER BY s.total_exec_time DESC LIMIT 25
        ) q
        """
    )


async def install_ha_tables(conn):
    await conn.execute(
        '''
        CREATE TABLE public.ha_runtime(id uuid PRIMARY KEY,status text,entrypoint text,run_owner text,run_attempt_id uuid,end_time bigint,runtime_env jsonb);
        CREATE TABLE public.ha_dispatch(job_id uuid,dag_id uuid,attempt_id uuid PRIMARY KEY,gateway text,pid int,suspension_id uuid,endpoint text,at timestamptz DEFAULT clock_timestamp());
        CREATE TABLE public.ha_control(released boolean NOT NULL);
        INSERT INTO public.ha_control VALUES(false);
        CREATE TABLE public.ha_effect(job_id uuid PRIMARY KEY,session_id uuid,attempt_id uuid,at timestamptz DEFAULT clock_timestamp());
        CREATE TABLE public.ha_errors(gateway text,error text);
        CREATE TABLE public.ha_http(gateway text,pid int,path text,status int,at timestamptz DEFAULT clock_timestamp());
        CREATE TABLE public.ha_routed(delivery_id uuid,gateway text,pid int,at timestamptz DEFAULT clock_timestamp());
        CREATE TABLE public.ha_capacity(gateway text,pid int,holders int,available int,eligible int,frontier_ready int,zero_capacity_reads int,
            reservation_requests int,reservation_denials int,reservation_statuses jsonb,at timestamptz DEFAULT clock_timestamp());
    '''
    )


def seed_credentials(config):
    scopes, tokens = [], []
    with psycopg.connect(
        host=config['hostname'],
        port=config['port'],
        dbname=config['database'],
        user=config['username'],
    ) as conn:
        for _ in range(2):
            org = uuid4()
            conn.execute(
                "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'HA qualification',%s,%s)",
                (org, str(org), uuid4()),
            )
            token, key, _ = seed_runtime_key(conn, org)
            set_grant(
                conn,
                uuid4(),
                key,
                org,
                scopes=['events:publish'],
                sources=['urn:ha:wake:' + str(org)],
            )
            scopes.append({'organization_id': str(org)})
            tokens.append(token)
    return scopes, tokens


async def run_rolling_traffic(
    seeded: list[str],
    already_completed: int,
    count: int,
    limit: int,
    *,
    poll: Callable[[list[str]], Awaitable[list[tuple[str, str, dict | None]]]],
    submit: Callable[[int], Awaitable[str]],
    resume: Callable[[list[dict], int], Awaitable[None]],
    checkpoint: Callable[[str], Awaitable[None]],
) -> dict[str, int]:
    active = dict.fromkeys(seeded, time.monotonic())
    woke: set[str] = set()
    next_index = already_completed + len(seeded)
    wake_offset = already_completed
    completed_count = already_completed
    progress_at = already_completed + limit
    peak = len(active)
    overlapping_refills = 0
    while active or next_index < count:
        waits = []
        finished = []
        timeout = 180 - (time.monotonic() - min(active.values())) if active else 180
        async with asyncio.timeout(timeout):
            observations = await poll(list(active)) if active else []
            for dag, state, wait in observations:
                assert state not in ('failed', 'cancelled', 'expired'), (dag, state)
                if state == 'completed':
                    assert dag in woke, dag
                    finished.append(dag)
                elif wait is not None and dag not in woke:
                    waits.append(wait)
            assert len({w['dag_id'] for w in waits}) == len(waits)
            for dag in finished:
                del active[dag]
                woke.remove(dag)
            completed_count += len(finished)
            end = min(count, next_index + limit - len(active))
            if finished and active and end > next_index:
                overlapping_refills += end - next_index
            async with asyncio.TaskGroup() as group:
                if waits:
                    group.create_task(resume(waits, wake_offset))
                pending = [group.create_task(submit(i)) for i in range(next_index, end)]
            for task in pending:
                dag = task.result()
                assert dag not in active, dag
                active[dag] = time.monotonic()
            woke.update(w['dag_id'] for w in waits)
            wake_offset += len(waits)
            next_index = end
            peak = max(peak, len(active))
            if completed_count >= progress_at or completed_count == count:
                await checkpoint(f'completed_{completed_count}_workflows')
                progress_at = completed_count + limit
            if not waits and not finished and not pending:
                await asyncio.sleep(0.05)
    assert completed_count == count and not woke
    return {
        'peak_in_flight': peak,
        'submissions_refilling_live_workflows': overlapping_refills,
    }


@pytest.mark.timeout(
    480 + 6 * max(0, int(os.getenv('MARIE_SUSPENSION_HA_DAGS', '10')) - 10)
)
async def test_two_gateway_processes_suspend_wake_failover_and_restart(tmp_path):
    port = os.environ.get('MARIE_SUSPENSION_HA_ETCD_PORT')
    pg_port = os.environ.get('MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT')
    if not port or not pg_port:
        pytest.skip(
            'Set HA etcd and scheduler PostgreSQL ports to owned disposable services'
        )
    assert int(port) not in (2379, 2380), 'Never use the live/default etcd service'
    assert int(pg_port) != 5432, 'Never use the live/default PostgreSQL service'
    count = int(os.environ.get('MARIE_SUSPENSION_HA_DAGS', '10'))
    gateway_count = int(os.environ.get('MARIE_SUSPENSION_HA_GATEWAYS', '2'))
    capacity = int(os.environ.get('MARIE_SUSPENSION_HA_CAPACITY', '4'))
    workload_type = os.environ.get('MARIE_SUSPENSION_HA_WORKLOAD', 'failover')
    assert workload_type in ('failover', 'capacity')
    healthy = workload_type == 'capacity'
    traffic = os.environ.get(
        'MARIE_SUSPENSION_HA_TRAFFIC', 'rolling' if healthy else 'windowed'
    )
    assert traffic in ('windowed', 'rolling') and (not healthy or traffic == 'rolling')
    assert gateway_count >= 2 and capacity >= 1
    if healthy:
        assert count >= gateway_count
        window = int(os.environ.get('MARIE_SUSPENSION_HA_IN_FLIGHT', 4 * capacity))
        assert window >= 1
        initial_count = 0
    else:
        assert count >= max(10, gateway_count + 1, capacity + 2)
        window = max(4 * capacity, gateway_count)
        # Leave runnable DAGs for both owners to observe while slots are full,
        # and reserve one submission for the restarted gateway's probe.
        initial_count = min(
            count - 1, max(gateway_count, 2 * capacity, min(count // 2, window))
        )
    namespace = 'ha-qualification-' + uuid4().hex
    run_id = os.environ.get('MARIE_SUSPENSION_HA_RUN_ID', namespace)
    etcd = EtcdClient(
        '127.0.0.1', int(port), namespace=namespace, timeout=3, retry_times=2
    )
    tickets = SemaphoreStore(etcd)
    tickets.set_capacity('ha', capacity)
    processes, topology, timeline, submissions, wake_results = [], [], [], [], []
    identity_snapshot = {}
    high_water = 0
    ticket_samples = []
    sampling_stop = asyncio.Event()
    started = time.monotonic()
    wall_started = time.time()
    async with owned_database() as (_, conn, config):
        profile_sql = os.environ.get('MARIE_SCHEDULER_SCALE_PROFILE_SQL') == '1'
        if profile_sql:
            await conn.execute('CREATE EXTENSION pg_stat_statements')
        await install_ha_tables(conn)
        scopes, tokens = seed_credentials(config)
        pool = AsyncPostgresConnectionPool()
        await pool.initialize(
            dict(config, min_connections=2, max_connections=8),
            row_factory=tuple_row,
            autocommit=True,
        )
        settings = [
            dict(
                database=config,
                etcd_port=int(port),
                namespace=namespace,
                name=f'gateway-{i}',
                artifacts=str(tmp_path / f'gateway-{i}'),
                log=str(tmp_path / f'gateway-{i}.log'),
                scopes=scopes,
                tokens=tokens,
                configure_rules=i == 0,
                max_active_dags=8,
                observe_capacity=True,
            )
            for i in range(gateway_count)
        ]
        async with (
            httpx.AsyncClient(
                timeout=20, limits=httpx.Limits(max_connections=32)
            ) as client,
            AsyncExitStack() as stack,
        ):
            stress_submit = None
            if os.environ.get('MARIE_SUSPENSION_HA_STRESS_CLIENT') == '1':
                from scheduler_scale_submit import stress_submitter

                stress_submit = await stack.enter_async_context(stress_submitter())
            check_scope_override = (
                not healthy and gateway_count == 2 and stress_submit is None
            )

            async def sample_tickets():
                while not sampling_stop.is_set():
                    holders = await asyncio.to_thread(tickets.list_holders_all)
                    ticket_samples.append(
                        (time.monotonic() - started, len(holders.get('ha', {})))
                    )
                    await asyncio.sleep(0.02)

            sampling_task = asyncio.create_task(sample_tickets())

            async def checkpoint(label):
                nonlocal high_water
                holders = await asyncio.to_thread(tickets.list_holders_all)
                n = len(holders.get('ha', {}))
                high_water = max(high_water, n)
                assert n <= capacity
                timeline.append(
                    {
                        'phase': label,
                        'seconds': time.monotonic() - started,
                        'tickets': n,
                        'jobs': await pool.fetch(
                            'SELECT state::text,count(*) FROM marie_scheduler.job GROUP BY 1'
                        ),
                        'dispatches': await pool.fetch(
                            'SELECT gateway,pid,count(*) FROM public.ha_dispatch GROUP BY 1,2'
                        ),
                    }
                )
                print(
                    f'HA phase {label}, submitted={len(submissions)}, tickets={n}, elapsed={time.monotonic() - started:.1f}s',
                    flush=True,
                )

            semaphore = asyncio.Semaphore(20)

            async def submit(index, target):
                async with semaphore:
                    before = time.monotonic()
                    if stress_submit is not None:
                        dag_id = await stress_submit(
                            settings[target]['port'],
                            tokens[index % 2],
                            index,
                            run_id,
                        )
                    else:
                        dag_id = await submit_http(index, target)
                    submissions.append(
                        {
                            'index': index,
                            'dag': dag_id,
                            'gateway': settings[target]['name'],
                            'seconds': time.monotonic() - before,
                            'submitted_at': time.monotonic() - started,
                        }
                    )
                    return dag_id

            async def submit_http(index: int, target: int) -> str:
                scope_index = index % 2
                requested_scope = scopes[
                    1 - scope_index if check_scope_override else scope_index
                ]
                response = await client.post(
                    f"http://127.0.0.1:{settings[target]['port']}/api/v1/invoke",
                    headers={'Authorization': 'Bearer ' + tokens[scope_index]},
                    json={
                        'parameters': {
                            'invoke_action': {
                                'command': 'job',
                                'action': 'submit',
                                'action_type': 'invoke',
                                'name': 'ha',
                                'hitl_scope': requested_scope,
                                'metadata': {
                                    'project_id': 'ha',
                                    'ref_type': 'fixture',
                                    'ref_id': str(index),
                                    'planner': 'ha-suspension',
                                },
                            }
                        }
                    },
                )
                assert response.status_code == 200, response.text
                payload = response.json()['parameters']
                assert payload['status'] == 'ok', payload
                return payload['job_id']

            async def wake(wait, target, *, wrong_organization=False):
                scope_index = next(
                    i
                    for i, scope in enumerate(scopes)
                    if scope['organization_id'] == wait['organization_id']
                )
                event = {
                    'specversion': '1.0',
                    'id': (
                        f"wake-{run_id}-{wait['id']}"
                        if not check_scope_override
                        else 'wake-' + wait['id']
                    ),
                    'source': 'urn:ha:wake:' + wait['organization_id'],
                    'type': 'test.ha.resume',
                    'data': {
                        'suspension_id': wait['id'],
                    },
                }
                async with semaphore:
                    before = time.monotonic()
                    reply = await client.post(
                        f"http://127.0.0.1:{settings[target]['port']}/api/events/put",
                        json=event,
                        headers={
                            'Content-Type': 'application/cloudevents+json',
                            'Authorization': 'Bearer '
                            + tokens[
                                1 - scope_index if wrong_organization else scope_index
                            ],
                        },
                    )
                if wrong_organization:
                    assert reply.status_code == 403, reply.text
                    return
                assert reply.status_code == 200, reply.text
                result = reply.json()
                assert result['status'] in ('accepted', 'duplicate'), result
                wake_results.append(
                    {
                        'gateway': settings[target]['name'],
                        'status': result['status'],
                        'seconds': time.monotonic() - before,
                        'job_id': wait['job_id'],
                        'at': time.time(),
                    }
                )

            async def waits_for(dags):
                rows = await pool.fetchval(
                    "SELECT coalesce(jsonb_agg(to_jsonb(s)-'checkpoint'),'[]'::jsonb) FROM marie_scheduler.job_suspension s WHERE s.dag_id=ANY(%s::uuid[])",
                    dags,
                )
                return rows if len(rows) == len(dags) else None

            async def no_errors():
                errors = await pool.fetch('SELECT * FROM public.ha_errors')
                assert not errors, errors

            async def capture_waits(dags: list[str]) -> list[dict]:
                waits = await until(lambda: waits_for(dags), timeout=180)
                await snapshot_sessions(dags)
                return waits

            async def snapshot_sessions(dags: list[str]) -> None:
                sessions = await pool.fetch(
                    'SELECT id::text,session_id::text FROM marie_scheduler.job WHERE dag_id=ANY(%s::uuid[])',
                    dags,
                )
                assert len(sessions) == 3 * len(dags)
                identity_snapshot.update(sessions)

            def paired_wakes(waits: list[dict], offset: int):
                return (
                    wake(wait, (offset + index + duplicate) % gateway_count)
                    for index, wait in enumerate(waits)
                    for duplicate in (0, 1)
                )

            async def wake_pairs(waits: list[dict], offset: int) -> None:
                await asyncio.gather(*paired_wakes(waits, offset))

            async def rolling_poll(
                dags: list[str],
            ) -> list[tuple[str, str, dict | None]]:
                await no_errors()
                if healthy:
                    assert all(process.is_alive() for process in processes)
                return await pool.fetch(
                    """SELECT d.id::text, d.state::text,
                           CASE WHEN s.id IS NOT NULL THEN jsonb_build_object(
                               'id',s.id,'dag_id',d.id,'job_id',s.job_id,'organization_id',s.organization_id) END
                       FROM marie_scheduler.dag d
                       LEFT JOIN marie_scheduler.job j ON j.dag_id=d.id AND j.current_suspension_id IS NOT NULL
                       LEFT JOIN marie_scheduler.job_suspension s ON s.id=j.current_suspension_id
                       WHERE d.id=ANY(%s::uuid[])""",
                    dags,
                )

            async def rolling_resume(waits: list[dict], offset: int) -> None:
                await snapshot_sessions([w['dag_id'] for w in waits])
                async with asyncio.TaskGroup() as group:
                    for request in paired_wakes(waits, offset):
                        group.create_task(request)

            async def completed(dags: list[str]) -> bool:
                await no_errors()
                return await pool.fetchval(
                    "SELECT count(*)=%s FROM marie_scheduler.dag WHERE id=ANY(%s::uuid[]) AND state='completed'",
                    len(dags),
                    dags,
                )

            async def exercise_failover():
                initial = await asyncio.gather(
                    *(submit(i, i % gateway_count) for i in range(initial_count))
                )

                async def plans_persisted():
                    return await pool.fetchval(
                        'SELECT count(*)=%s FROM marie_scheduler.job', 3 * len(initial)
                    )

                await until(plans_persisted)

                async def capacity_blocked() -> bool:
                    return await pool.fetchval(
                        """SELECT count(DISTINCT gateway)>=2 FROM public.ha_capacity
                        WHERE holders=%s AND available=0 AND eligible>0 AND zero_capacity_reads>0""",
                        capacity,
                    )

                await until(capacity_blocked)
                await checkpoint('gateways_deferred_eligible_work_at_shared_capacity')

                async def active_owner() -> str | None:
                    return await pool.fetchval(
                        """SELECT d.gateway FROM public.ha_dispatch d
                        JOIN marie_scheduler.job j ON j.id=d.job_id AND j.run_attempt_id=d.attempt_id
                        WHERE j.state='active' ORDER BY d.at LIMIT 1"""
                    )

                victim_name = await until(active_owner)
                victim_index = next(
                    i for i, s in enumerate(settings) if s['name'] == victim_name
                )
                survivors = [i for i in range(gateway_count) if i != victim_index]
                await checkpoint('active_owner_selected')
                holders = await asyncio.to_thread(tickets.list_holders_all)
                stale_job, holder = next(iter(holders['ha'].items()))
                stale_release = await asyncio.to_thread(
                    tickets.release,
                    'ha',
                    stale_job,
                    run_attempt_id=str(uuid4()),
                    owner=stale_job,
                )
                assert stale_release is False
                assert (await asyncio.to_thread(tickets.list_holders_all))['ha'][
                    stale_job
                ].run_attempt_id == holder.run_attempt_id
                victim = processes[victim_index]
                killed_attempts = await pool.fetch(
                    'SELECT id::text,run_attempt_id::text FROM marie_scheduler.job WHERE state=\'active\' AND run_owner=%s',
                    topology[victim_index]['owner'],
                )
                assert killed_attempts
                killed_wall_time = time.time()
                victim.kill()
                await asyncio.to_thread(victim.join, 5)
                assert victim.exitcode == -9
                await checkpoint('active_gateway_sigkill')
                await pool.execute('UPDATE public.ha_control SET released=true')
                initial_waits = await capture_waits(initial)
                await no_errors()
                rejected_cross_org_wakes = 0
                if check_scope_override:
                    await wake(initial_waits[0], survivors[0], wrong_organization=True)
                    rejected_cross_org_wakes = 1
                await asyncio.gather(
                    wake(initial_waits[0], survivors[0]),
                    wake(initial_waits[0], survivors[-1]),
                )
                await until(lambda: completed([initial_waits[0]['dag_id']]))
                await checkpoint('survivor_completed_wake_while_peer_down')
                assert not victim.is_alive()
                await pool.execute('UPDATE public.ha_control SET released=false')

                # Let the replacement dispatch an exclusive probe before shared admission resumes.
                async def set_survivor_scheduling(action: str) -> None:
                    replies = await asyncio.gather(
                        *(
                            client.post(
                                f"http://127.0.0.1:{settings[i]['port']}/api/scheduler/{action}"
                            )
                            for i in survivors
                        )
                    )
                    for reply in replies:
                        assert (
                            reply.status_code == 200 and reply.json()['status'] == 'OK'
                        ), reply.text

                await set_survivor_scheduling('pause')
                await checkpoint('idle_survivors_paused_for_restart_probe')
                replacement_name = victim_name + '-restarted'
                settings[victim_index] = {
                    **settings[victim_index],
                    'name': replacement_name,
                    'configure_rules': False,
                    'log': str(tmp_path / f'{replacement_name}.log'),
                }
                restarted, identity = await start_gateway(
                    settings[victim_index], client
                )
                processes.append(restarted)
                topology.append({**identity, 'port': settings[victim_index]['port']})
                assert restarted.pid != victim.pid
                probe = await submit(initial_count, victim_index)

                async def restarted_dispatched():
                    return await pool.fetchval(
                        'SELECT count(*)>0 FROM public.ha_dispatch WHERE pid=%s',
                        restarted.pid,
                    )

                await until(restarted_dispatched)
                await checkpoint('restarted_process_dispatched')
                await set_survivor_scheduling('unpause')
                await checkpoint('survivors_unpaused')
                await pool.execute('UPDATE public.ha_control SET released=true')
                await wake_pairs(initial_waits[1:], 1)
                await until(lambda: completed(initial), timeout=180)

                return (
                    probe,
                    killed_attempts,
                    killed_wall_time,
                    rejected_cross_org_wakes,
                )

            try:
                for setting in settings:
                    # Pick the port immediately before binding so prior gateways already own theirs.
                    setting['port'] = free_port()
                    process, identity = await start_gateway(setting, client)
                    processes.append(process)
                    topology.append({**identity, 'port': setting['port']})
                assert len({p.pid for p in processes}) == gateway_count
                assert len({item['owner'] for item in topology}) == gateway_count
                assert all(p.is_alive() for p in processes)
                await checkpoint('initial_gateways_healthy')
                if healthy:
                    await pool.execute('UPDATE public.ha_control SET released=true')
                workload_started = time.monotonic()
                if healthy:
                    seeded = []
                    killed_attempts = []
                    killed_wall_time = None
                    rejected_cross_org_wakes = 0
                else:
                    (
                        probe,
                        killed_attempts,
                        killed_wall_time,
                        rejected_cross_org_wakes,
                    ) = await exercise_failover()
                    seeded = [probe]

                steady_started = workload_started if healthy else time.monotonic()
                windows = []
                rolling = None
                if traffic == 'rolling':
                    rolling = await run_rolling_traffic(
                        seeded,
                        initial_count,
                        count,
                        window,
                        poll=rolling_poll,
                        submit=lambda i: submit(i, i % gateway_count),
                        resume=rolling_resume,
                        checkpoint=checkpoint,
                    )
                else:
                    for start in range(initial_count, count, window):
                        batch_started = time.monotonic()
                        end = min(start + window, count)
                        batch = list(seeded) if start == initial_count else []
                        batch.extend(
                            await asyncio.gather(
                                *(
                                    submit(i, i % gateway_count)
                                    for i in range(start + len(batch), end)
                                )
                            )
                        )
                        submitted_at = time.monotonic()
                        waits = await capture_waits(batch)
                        suspended_at = time.monotonic()
                        await wake_pairs(waits, start)
                        wakes_sent_at = time.monotonic()
                        await until(lambda: completed(batch), timeout=180)
                        windows.append(
                            {
                                'workflows': len(batch),
                                'submit_seconds': submitted_at - batch_started,
                                'await_suspension_seconds': suspended_at - submitted_at,
                                'wake_http_seconds': wakes_sent_at - suspended_at,
                                'await_completion_seconds': time.monotonic()
                                - wakes_sent_at,
                            }
                        )
                        await checkpoint(f'completed_{end}_workflows')
                steady_seconds = time.monotonic() - steady_started

                assert await pool.fetchval(
                    "SELECT count(*)=%s AND bool_and(state='completed') FROM marie_scheduler.dag",
                    count,
                )

                async def resources_drained():
                    holders = await asyncio.to_thread(tickets.list_holders_all)
                    available = await asyncio.to_thread(tickets.available_count_all)
                    return (
                        not holders.get('ha')
                        and available.get('ha') == capacity
                        and not await pool.fetchval(
                            "SELECT count(*) FROM marie_scheduler.job WHERE state IN ('active','suspended') OR run_owner IS NOT NULL OR lease_owner IS NOT NULL"
                        )
                    )

                await until(resources_drained, timeout=40)

                async def admissions_drained():
                    responses = await asyncio.gather(
                        *(
                            client.get(
                                f"http://127.0.0.1:{setting['port']}/_qualification/health"
                            )
                            for setting in settings
                        )
                    )
                    return all(
                        response.status_code == 200
                        and response.json()['active_dags'] == 0
                        for response in responses
                    )

                await until(admissions_drained)
                workload_seconds = time.monotonic() - workload_started
                sampling_stop.set()
                await sampling_task
                assert ticket_samples
                if healthy:
                    assert len(processes) == gateway_count and all(
                        p.is_alive() for p in processes
                    )
                else:
                    assert max(n for _, n in ticket_samples) == capacity
                assert all(0 <= n <= capacity for _, n in ticket_samples)
                await checkpoint('final_drain')
                rows = await pool.fetch(
                    "SELECT dag_id::text,id::text,state::text,retry_count,session_id::text,data->'hitl_scope'->>'organization_id' FROM marie_scheduler.job"
                )
                assert len(rows) == 3 * count and len({r[1] for r in rows}) == 3 * count
                assert {row[1]: row[4] for row in rows} == identity_snapshot
                assert len({s['dag'] for s in submissions}) == count
                assert all(row[2] == 'completed' for row in rows)
                assert {s['gateway'] for s in submissions} == {
                    g['gateway'] for g in topology
                }
                expected_scopes = {
                    s['dag']: scopes[s['index'] % 2]['organization_id']
                    for s in submissions
                }
                assert all(row[5] == expected_scopes[row[0]] for row in rows)
                assert not await pool.fetchval(
                    "SELECT count(*) FROM (SELECT job_id FROM marie_scheduler.job_attempt WHERE terminal_accepted AND terminal_work_state='completed' GROUP BY job_id HAVING count(*)<>1) x"
                )
                assert (
                    await pool.fetchval(
                        "SELECT count(*) FROM marie_scheduler.job_attempt WHERE terminal_accepted AND terminal_work_state='completed'"
                    )
                    == 3 * count
                )
                assert (
                    await pool.fetchval('SELECT count(*) FROM public.ha_effect')
                    == count
                )
                assert not await pool.fetchval(
                    'SELECT count(*) FROM public.ha_effect e JOIN marie_scheduler.job j ON j.id=e.job_id WHERE e.session_id IS DISTINCT FROM j.session_id'
                )
                assert (
                    await pool.fetchval(
                        'SELECT count(*) FROM marie_scheduler.job_suspension'
                    )
                    == count
                )
                recovered = await pool.fetch(
                    "SELECT job_id::text,run_attempt_id::text FROM marie_scheduler.job_attempt WHERE recovery_at IS NOT NULL"
                )
                if healthy:
                    assert not recovered, recovered
                recovery_timings = [
                    {
                        'job_id': job,
                        'attempt_id': attempt,
                        'recovered_at': at.isoformat(),
                        'seconds_after_sigkill': at.timestamp() - killed_wall_time,
                    }
                    for job, attempt, at in await pool.fetch(
                        'SELECT job_id::text,run_attempt_id::text,recovery_at FROM marie_scheduler.job_attempt WHERE recovery_at IS NOT NULL'
                    )
                ]
                assert {a[1] for a in killed_attempts} <= {a[1] for a in recovered}
                assert sum(row[3] for row in rows) == len(recovered)
                assert len(recovered) == len(killed_attempts)
                assert sum(r['status'] == 'accepted' for r in wake_results) == count
                assert sum(r['status'] == 'duplicate' for r in wake_results) == count
                assert not await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.event_delivery WHERE status NOT IN ('succeeded','skipped')"
                )
                assert (
                    await pool.fetchval(
                        'SELECT count(*) FROM marie_scheduler.event_delivery'
                    )
                    == count
                )
                assert (
                    await pool.fetchval('SELECT count(*) FROM public.ha_routed')
                    == count
                )
                assert (
                    await pool.fetchval(
                        'SELECT count(DISTINCT delivery_id) FROM public.ha_routed'
                    )
                    == count
                )
                if count >= 100:
                    assert (
                        await pool.fetchval(
                            'SELECT count(DISTINCT gateway) FROM public.ha_routed'
                        )
                        >= 2
                    )
                latencies = sorted(s['seconds'] for s in submissions)
                continuation_latencies = sorted(
                    float(row[0])
                    for row in await pool.fetch(
                        '''SELECT extract(epoch FROM (d.at-s.resumed_at))
                    FROM public.ha_dispatch d JOIN marie_scheduler.job_suspension s ON s.job_id=d.job_id AND s.id=d.suspension_id'''
                    )
                )
                assert (
                    len(continuation_latencies) == count
                    and min(continuation_latencies) >= 0
                )
                report = {
                    'run_id': run_id,
                    'traffic': traffic,
                    'workload_type': workload_type,
                    'job_shape': 'suspension',
                    'offered_in_flight': window,
                    'workload_start_offset_seconds': workload_started - started,
                    'steady_start_offset_seconds': steady_started - started,
                    'steady_seconds': steady_seconds,
                    'steady_workflows_per_second': (count - initial_count)
                    / steady_seconds,
                    'gateways': gateway_count,
                    'dags': count,
                    'jobs': len(rows),
                    'topology': topology,
                    'fault_timeline': timeline,
                    'elapsed_seconds': time.monotonic() - started,
                    'initial_boot_seconds': workload_started - started,
                    'workload_seconds': workload_seconds,
                    'workflows_per_second': count / workload_seconds,
                    'dags_per_second': count / (time.monotonic() - started),
                    'nodes_per_second': len(rows) / workload_seconds,
                    'window_dags': window,
                    'submission_latency_seconds': {
                        'median': statistics.median(latencies),
                        'p50': statistics.median(latencies),
                        'p95': latencies[int(0.95 * (len(latencies) - 1))],
                        'max': max(latencies),
                    },
                    'submissions_by_gateway': {
                        g['gateway']: sum(
                            s['gateway'] == g['gateway'] for s in submissions
                        )
                        for g in topology
                    },
                    'dispatches_by_gateway': await pool.fetch(
                        'SELECT gateway,pid,count(*) FROM public.ha_dispatch GROUP BY 1,2'
                    ),
                    'event_deliveries_by_gateway': await pool.fetch(
                        'SELECT gateway,pid,count(*) FROM public.ha_routed GROUP BY 1,2'
                    ),
                    'continuation_latency_seconds': {
                        'median': statistics.median(continuation_latencies),
                        'p50': statistics.median(continuation_latencies),
                        'p95': continuation_latencies[
                            int(0.95 * (len(continuation_latencies) - 1))
                        ],
                        'max': max(continuation_latencies),
                    },
                    'http_counts': await pool.fetch(
                        'SELECT gateway,pid,path,status,count(*) FROM public.ha_http GROUP BY 1,2,3,4'
                    ),
                    'killed_attempts': killed_attempts,
                    'recovered_attempts': recovered,
                    'recovery_timings': recovery_timings,
                    'retry_count': sum(r[3] for r in rows),
                    'accepted_wakes': count,
                    'duplicate_wakes': count,
                    'effects': count,
                    'durable_event_deliveries': count,
                    'shared_rules': 2,
                    'max_sampled_tickets': (
                        max(n for _, n in ticket_samples) if healthy else high_water
                    ),
                    'capacity_limit': capacity,
                    'max_active_dags_per_gateway': 8,
                    'capacity_samples': len(ticket_samples),
                    'capacity_sample_interval_requested_ms': 20,
                    'peak_observed_tickets': max(n for _, n in ticket_samples),
                    'oversubscription_samples': sum(
                        n > capacity for _, n in ticket_samples
                    ),
                    'samples_at_capacity': sum(
                        n == capacity for _, n in ticket_samples
                    ),
                    'eligible_work_source': 'Shared subscribed ha queue: due, unleased or expired lease, dependencies complete; local frontier need not be populated while capacity is full.',
                    'capacity_deferral_observations': await pool.fetch(
                        '''SELECT gateway,pid,count(*),max(eligible),max(zero_capacity_reads)
                        FROM public.ha_capacity WHERE holders=%s AND available=0 AND eligible>0 AND zero_capacity_reads>0 GROUP BY 1,2''',
                        capacity,
                    ),
                    'reservation_observations': await pool.fetch(
                        '''SELECT DISTINCT ON(gateway,pid) gateway,pid,reservation_requests,reservation_denials,reservation_statuses
                        FROM public.ha_capacity ORDER BY gateway,pid,at DESC'''
                    ),
                    'stale_attempt_ticket_releases_rejected': 0 if healthy else 1,
                    'cross_organization_http_wakes_rejected': rejected_cross_org_wakes,
                    'final_tickets': 0,
                    'final_available_capacity': capacity,
                    'final_active_dags_per_gateway': 0,
                    'final_run_or_queue_leases': 0,
                    'etcd_port': int(port),
                    'etcd_namespace': namespace,
                    'postgres_port': config['port'],
                    'boundaries': __doc__,
                    'wall_started': wall_started,
                }
                if healthy:
                    report['peak_observed_eligible_jobs'] = await pool.fetchval(
                        'SELECT max(eligible) FROM public.ha_capacity'
                    )
                else:
                    report['post_failover_windows'] = windows
                    report['post_failover_seconds'] = steady_seconds
                    report['post_failover_workflows_per_second'] = report[
                        'steady_workflows_per_second'
                    ]
                if rolling is not None:
                    report['rolling_traffic'] = rolling
                if profile_sql:
                    report['sql_profile'] = await sql_profile(conn)
                destination = Path(
                    os.environ.get(
                        'MARIE_SUSPENSION_HA_REPORT', str(tmp_path / 'ha-report.json')
                    )
                )
                destination.write_text(json.dumps(report, indent=2, default=str))
                print(json.dumps(report, default=str))
            except BaseException:
                diagnostic = {
                    'jobs': await pool.fetch(
                        'SELECT state::text,count(*) FROM marie_scheduler.job GROUP BY 1'
                    ),
                    'errors': await pool.fetch('SELECT * FROM public.ha_errors'),
                    'dispatch': await pool.fetch(
                        'SELECT gateway,count(*) FROM public.ha_dispatch GROUP BY 1'
                    ),
                    'processes': [(p.pid, p.exitcode) for p in processes],
                    'logs': str(tmp_path),
                }
                print('HA FAILURE', json.dumps(diagnostic, default=str))
                raise
            finally:
                sampling_stop.set()
                await asyncio.gather(sampling_task, return_exceptions=True)
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    await asyncio.to_thread(process.join, 8)
                    if process.is_alive():
                        process.kill()
                        await asyncio.to_thread(process.join, 3)
                await pool.close()
                etcd.delete_prefix('')
                etcd.close()
