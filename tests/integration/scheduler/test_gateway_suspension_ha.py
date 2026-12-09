"""Opt-in two-process HTTP/PG/etcd HA qualification with SIGKILL and restart.

Real: production invoke and event HTTP handlers, authentication, two independent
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
from tests.events.studio_identity import install_studio_identity, seed_studio_key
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
        assert process.is_alive(), (
            f"Gateway {settings['name']} exited {process.exitcode}; see {settings['log']}"
        )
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


async def install_ha_tables(conn):
    await conn.execute('''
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
    ''')


def seed_credentials(config):
    scopes, tokens = [], []
    with psycopg.connect(
        host=config['hostname'],
        port=config['port'],
        dbname=config['database'],
        user=config['username'],
    ) as conn:
        install_studio_identity(conn)
        for _ in range(2):
            org, tenant = uuid4(), uuid4()
            conn.execute(
                "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'HA qualification',%s,%s)",
                (org, str(org), uuid4()),
            )
            conn.execute(
                "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES(%s,%s,'HA qualification',%s)",
                (tenant, org, str(tenant)),
            )
            token, key, _ = seed_studio_key(conn, org)
            set_grant(
                conn,
                uuid4(),
                key,
                tenant,
                scopes=['events:publish'],
                sources=['urn:ha:wake:' + str(tenant)],
            )
            scopes.append({'organization_id': str(org), 'tenant_id': str(tenant)})
            tokens.append(token)
    return scopes, tokens


@pytest.mark.timeout(480)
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
    assert 10 <= count <= 300 and count % 2 == 0
    namespace = 'ha-qualification-' + uuid4().hex
    etcd = EtcdClient(
        '127.0.0.1', int(port), namespace=namespace, timeout=3, retry_times=2
    )
    tickets = SemaphoreStore(etcd)
    tickets.set_capacity('ha', 4)
    processes, topology, timeline, submissions, wake_results = [], [], [], [], []
    identity_snapshot = {}
    high_water = 0
    ticket_samples = []
    sampling_stop = asyncio.Event()
    started = time.monotonic()
    wall_started = time.time()
    async with owned_database() as (_, conn, config):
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
                port=free_port(),
                artifacts=str(tmp_path / f'gateway-{i}'),
                log=str(tmp_path / f'gateway-{i}.log'),
                scopes=scopes,
                tokens=tokens,
                configure_rules=i == 0,
                max_active_dags=8,
                observe_capacity=True,
            )
            for i in range(2)
        ]
        async with httpx.AsyncClient(
            timeout=20, limits=httpx.Limits(max_connections=32)
        ) as client:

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
                assert n <= 4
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

            semaphore = asyncio.Semaphore(20)

            async def submit(index, target):
                async with semaphore:
                    before = time.monotonic()
                    response = await client.post(
                        f"http://127.0.0.1:{settings[target]['port']}/api/v1/invoke",
                        headers={'Authorization': 'Bearer ' + tokens[index % 2]},
                        json={
                            'parameters': {
                                'invoke_action': {
                                    'command': 'job',
                                    'action': 'submit',
                                    'action_type': 'invoke',
                                    'name': 'ha',
                                    'hitl_scope': scopes[(index + 1) % 2],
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
                    submissions.append(
                        {
                            'index': index,
                            'dag': payload['job_id'],
                            'gateway': settings[target]['name'],
                            'seconds': time.monotonic() - before,
                            'submitted_at': time.monotonic() - started,
                        }
                    )
                    return payload['job_id']

            async def wake(wait, target, *, wrong_tenant=False):
                scope_index = next(
                    i
                    for i, scope in enumerate(scopes)
                    if scope['tenant_id'] == wait['tenant_id']
                )
                event = {
                    'specversion': '1.0',
                    'id': 'wake-' + wait['id'],
                    'source': 'urn:ha:wake:' + wait['tenant_id'],
                    'type': 'test.ha.resume',
                    'data': {
                        'suspension_id': wait['id'],
                    },
                }
                before = time.monotonic()
                reply = await client.post(
                    f"http://127.0.0.1:{settings[target]['port']}/api/events/put",
                    json=event,
                    headers={
                        'Content-Type': 'application/cloudevents+json',
                        'Authorization': 'Bearer '
                        + tokens[1 - scope_index if wrong_tenant else scope_index],
                    },
                )
                if wrong_tenant:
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
                    "SELECT coalesce(jsonb_agg((to_jsonb(s)-'checkpoint') || jsonb_build_object('tenant_id', j.data#>>'{hitl_scope,tenant_id}')),'[]'::jsonb) FROM marie_scheduler.job_suspension s JOIN marie_scheduler.job j ON j.id=s.job_id WHERE s.dag_id=ANY(%s::uuid[])",
                    dags,
                )
                return rows if len(rows) == len(dags) else None

            async def no_errors():
                errors = await pool.fetch('SELECT * FROM public.ha_errors')
                assert not errors, errors

            try:
                for setting in settings:
                    process, identity = await start_gateway(setting, client)
                    processes.append(process)
                    topology.append({**identity, 'port': setting['port']})
                initial = await asyncio.gather(
                    *(submit(i, i % 2) for i in range(count // 2))
                )

                async def plans_persisted():
                    return await pool.fetchval(
                        'SELECT count(*)=%s FROM marie_scheduler.job', 3 * len(initial)
                    )

                await until(plans_persisted)

                async def both_capacity_blocked():
                    return await pool.fetchval('''SELECT count(DISTINCT gateway)=2 FROM public.ha_capacity
                        WHERE holders=4 AND available=0 AND eligible>0 AND zero_capacity_reads>0''')

                await until(both_capacity_blocked)
                await checkpoint(
                    'both_gateways_deferred_eligible_work_at_shared_capacity'
                )

                async def active_owner():
                    return await pool.fetchval(
                        'SELECT gateway FROM public.ha_dispatch ORDER BY at LIMIT 1'
                    )

                victim_name = await until(active_owner)
                if settings[0]['name'] != victim_name:
                    settings.reverse()
                    processes.reverse()
                    topology.reverse()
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
                victim = processes[0]
                killed_attempts = await pool.fetch(
                    'SELECT id::text,run_attempt_id::text FROM marie_scheduler.job WHERE state=\'active\' AND run_owner=%s',
                    topology[0]['owner'],
                )
                assert killed_attempts
                killed_wall_time = time.time()
                victim.kill()
                await asyncio.to_thread(victim.join, 5)
                assert victim.exitcode == -9
                await checkpoint('active_gateway_sigkill')
                await pool.execute('UPDATE public.ha_control SET released=true')
                initial_waits = await until(lambda: waits_for(initial), timeout=150)
                identity_snapshot.update(
                    await pool.fetch(
                        'SELECT id::text,session_id::text FROM marie_scheduler.job WHERE dag_id=ANY(%s::uuid[])',
                        initial,
                    )
                )
                await no_errors()
                await wake(initial_waits[0], 1, wrong_tenant=True)
                await asyncio.gather(
                    wake(initial_waits[0], 1), wake(initial_waits[0], 1)
                )

                async def first_completed():
                    return await pool.fetchval(
                        "SELECT state::text='completed' FROM marie_scheduler.dag WHERE id=%s",
                        initial_waits[0]['dag_id'],
                    )

                await until(first_completed)
                await checkpoint('survivor_completed_wake_while_peer_down')
                assert not victim.is_alive()
                await pool.execute('UPDATE public.ha_control SET released=false')
                # Admission fairness is not an HA contract. Pause the idle survivor
                # until the restarted process dispatches one probe, then compete normally.
                pause = await client.post(
                    f"http://127.0.0.1:{settings[1]['port']}/api/scheduler/pause"
                )
                assert pause.status_code == 200 and pause.json()['status'] == 'OK', (
                    pause.text
                )
                await checkpoint('idle_survivor_paused_for_restart_probe')
                settings[0] = {
                    **settings[0],
                    'name': victim_name + '-restarted',
                    'configure_rules': False,
                    'log': str(tmp_path / 'gateway-0-restarted.log'),
                }
                restarted, identity = await start_gateway(settings[0], client)
                processes.append(restarted)
                topology.append({**identity, 'port': settings[0]['port']})
                assert restarted.pid != victim.pid
                remaining = [await submit(count // 2, 0)]

                async def restarted_dispatched():
                    return await pool.fetchval(
                        'SELECT count(*)>0 FROM public.ha_dispatch WHERE pid=%s',
                        restarted.pid,
                    )

                await until(restarted_dispatched)
                await checkpoint('restarted_process_dispatched')
                unpause = await client.post(
                    f"http://127.0.0.1:{settings[1]['port']}/api/scheduler/unpause"
                )
                assert (
                    unpause.status_code == 200 and unpause.json()['status'] == 'OK'
                ), unpause.text
                await checkpoint('survivor_unpaused')
                remaining.extend(
                    await asyncio.gather(
                        *(submit(i, i % 2) for i in range(count // 2 + 1, count))
                    )
                )
                await pool.execute('UPDATE public.ha_control SET released=true')
                await asyncio.gather(
                    *(
                        wake(wait, target)
                        for wait in initial_waits[1:]
                        for target in (0, 1)
                    )
                )
                remaining_waits = await until(lambda: waits_for(remaining), timeout=150)
                identity_snapshot.update(
                    await pool.fetch(
                        'SELECT id::text,session_id::text FROM marie_scheduler.job WHERE dag_id=ANY(%s::uuid[])',
                        remaining,
                    )
                )
                await asyncio.gather(
                    *(
                        wake(wait, target)
                        for wait in remaining_waits
                        for target in (0, 1)
                    )
                )

                async def drained():
                    await no_errors()
                    return await pool.fetchval(
                        "SELECT count(*)=%s AND bool_and(state='completed') FROM marie_scheduler.dag",
                        count,
                    )

                await until(drained, timeout=150)

                async def resources_drained():
                    holders = await asyncio.to_thread(tickets.list_holders_all)
                    available = await asyncio.to_thread(tickets.available_count_all)
                    return (
                        not holders.get('ha')
                        and available.get('ha') == 4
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
                sampling_stop.set()
                await sampling_task
                assert ticket_samples and max(n for _, n in ticket_samples) == 4
                assert all(0 <= n <= 4 for _, n in ticket_samples)
                await checkpoint('final_drain')
                rows = await pool.fetch(
                    "SELECT dag_id::text,id::text,state::text,retry_count,session_id::text,data->'hitl_scope'->>'tenant_id' FROM marie_scheduler.job"
                )
                assert len(rows) == 3 * count and len({r[1] for r in rows}) == 3 * count
                assert {row[1]: row[4] for row in rows} == identity_snapshot
                assert len(set(initial + remaining)) == count
                expected_scopes = {
                    s['dag']: scopes[s['index'] % 2]['tenant_id'] for s in submissions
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
                        == 2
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
                    'dags': count,
                    'jobs': len(rows),
                    'topology': topology,
                    'fault_timeline': timeline,
                    'elapsed_seconds': time.monotonic() - started,
                    'dags_per_second': count / (time.monotonic() - started),
                    'submission_latency_seconds': {
                        'median': statistics.median(latencies),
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
                    'max_sampled_tickets': high_water,
                    'capacity_limit': 4,
                    'max_active_dags_per_gateway': 8,
                    'capacity_samples': len(ticket_samples),
                    'capacity_sample_interval_requested_ms': 20,
                    'peak_observed_tickets': max(n for _, n in ticket_samples),
                    'oversubscription_samples': sum(n > 4 for _, n in ticket_samples),
                    'samples_at_capacity': sum(n == 4 for _, n in ticket_samples),
                    'eligible_work_source': 'Shared subscribed ha queue: due, unleased or expired lease, dependencies complete; local frontier need not be populated while capacity is full.',
                    'capacity_deferral_observations': await pool.fetch('''SELECT gateway,pid,count(*),max(eligible),max(zero_capacity_reads)
                        FROM public.ha_capacity WHERE holders=4 AND available=0 AND eligible>0 AND zero_capacity_reads>0 GROUP BY 1,2'''),
                    'reservation_observations': await pool.fetch('''SELECT DISTINCT ON(gateway,pid) gateway,pid,reservation_requests,reservation_denials,reservation_statuses
                        FROM public.ha_capacity ORDER BY gateway,pid,at DESC'''),
                    'stale_attempt_ticket_releases_rejected': 1,
                    'cross_tenant_http_wakes_rejected': 1,
                    'final_tickets': 0,
                    'final_available_capacity': 4,
                    'final_active_dags_per_gateway': 0,
                    'final_run_or_queue_leases': 0,
                    'etcd_port': int(port),
                    'etcd_namespace': namespace,
                    'postgres_port': config['port'],
                    'boundaries': __doc__,
                    'wall_started': wall_started,
                }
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
