"""Healthy active-active HTTP capacity case with single-node or fork-and-join executor DAGs.

The controller refills each outstanding HTTP submission after PostgreSQL delivers
the committed DAG completion notification. Executor work is one fenced SQL effect.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from collections import Counter
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path
from uuid import uuid4

import etcd3
import grpc
import httpx
import psycopg
import pytest

from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.semaphore_store import SemaphoreStore, _count_key
from marie.utils.types import strtobool
from tests.integration.scheduler import test_gateway_suspension_ha as ha
from tests.integration.scheduler._gateway_suspension_ha_worker import run_gateway
from tests.integration.scheduler._queue_consumer_harness import owned_database


def _gateway_queues(gateways: int, shards: int) -> list[str]:
    if shards < 1 or gateways % shards or gateways // shards < 2:
        raise ValueError("Queue shards require equal groups of at least two gateways")
    if shards == 1:
        return ['ha'] * gateways
    return [f'ha-{slot % shards}' for slot in range(gateways)]


def _executor_layout(
    queues: list[str], capacity: int, mode: str
) -> tuple[dict[str, str], dict[str, int]]:
    if mode not in ('shared', 'per-queue'):
        raise ValueError(f'Unknown executor pool mode {mode}')
    routing = {q: q if mode == 'per-queue' else 'ha' for q in queues}
    pools = dict.fromkeys(routing.values())
    slots, extra = divmod(capacity, len(pools))
    if slots < 1:
        raise ValueError('Each executor pool requires at least one slot')
    return routing, {name: slots + (i < extra) for i, name in enumerate(pools)}


async def _verify_lifecycle_events(
    conn, count: int, *, enabled: bool, accepted: bool, nodes_per_dag: int = 1
) -> dict:
    rows = await conn.fetch(
        """SELECT e.payload->'data'->>'status' AS phase, count(*), count(DISTINCT j.dag_id),
                  bool_and((
                      r.organization_id = g.event_organization_id
                      AND r.organization_id::text = j.data->'hitl_scope'->>'organization_id'
                      AND r.source = 'urn:marie:job:' || r.organization_id::text
                      AND r.source = e.source AND r.source = e.payload->>'source'
                      AND e.organization_id = r.organization_id AND e.event_id = r.event_id
                      AND r.ce_id = e.payload->>'id'
                      AND r.ce_id = j.dag_id::text || '/' || (e.payload->'data'->>'status')
                      AND e.payload->'data'->>'job_id' = j.dag_id::text
                      AND e.payload->>'type' = j.name || '.' || (e.payload->'data'->>'status')
                  ) IS TRUE)
           FROM marie_scheduler.event_bus_receipt r
           LEFT JOIN marie_scheduler.event_bus_readable e ON e.event_log_id=r.event_log_id
           LEFT JOIN marie_scheduler.dag g ON g.id::text=e.payload->>'subject'
           LEFT JOIN marie_scheduler.job j ON j.dag_id=g.id
           WHERE r.source LIKE 'urn:marie:job:%'
           GROUP BY phase"""
    )
    phases = {'scheduled', 'started', 'completed'} if enabled else set()
    if enabled and accepted:
        phases.add('accepted')
    assert {phase for phase, *_ in rows} == phases, 'Unexpected lifecycle phases'
    for phase, events, dags, owned in rows:
        assert (
            owned and events == count * nodes_per_dag and dags == count
        ), f'Invalid {phase} lifecycle occurrences'
    return {phase: dags for phase, _, dags, _ in rows}


async def _audit_diamond(conn, count: int) -> dict:
    """Verify all four edges per DAG and parent completion before child activation."""
    rows = await conn.fetch(
        """WITH edges AS (
            SELECT c.dag_id, split_part(p.data #>> '{metadata,on}', '://', 2) AS parent,
                   split_part(c.data #>> '{metadata,on}', '://', 2) AS child,
                   (p.dag_id=c.dag_id AND pa.terminal_at <= ca.activated_at) AS in_order
            FROM marie_scheduler.job_dependencies d
            JOIN marie_scheduler.job p ON p.id=d.depends_on_id
            JOIN marie_scheduler.job c ON c.id=d.job_id
            JOIN marie_scheduler.job_attempt pa ON pa.job_id=p.id AND pa.terminal_accepted
            JOIN marie_scheduler.job_attempt ca ON ca.job_id=c.id AND ca.terminal_accepted
        ) SELECT parent, child, count(*), count(DISTINCT dag_id),
                 count(*) FILTER (WHERE in_order IS NOT TRUE)
          FROM edges GROUP BY parent, child"""
    )
    expected = {('root', 'left'), ('root', 'right'), ('left', 'join'), ('right', 'join')}
    assert {(p, c) for p, c, *_ in rows} == expected, rows
    assert all(
        total == dags == count and invalid == 0 for _, _, total, dags, invalid in rows
    ), rows
    return {
        'verified_dependency_edges': sum(row[2] for row in rows),
        'verified_joins': count,
        'dependency_order_violations': sum(row[4] for row in rows),
    }


def _latency(samples: list[float]) -> dict[str, float]:
    samples = sorted(samples)
    return {
        'p50': statistics.median(samples),
        'p95': samples[int(0.95 * (len(samples) - 1))],
        'max': samples[-1],
    }


async def _stop_gateways(processes: list) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        await asyncio.to_thread(process.join, 8)
        if process.is_alive():
            process.kill()
            await asyncio.to_thread(process.join, 3)


class TicketObservationUnavailable(RuntimeError):
    """The observer could not restore bounded coverage of the owned counters."""


class _TicketObserver:
    def __init__(self, port: int, keys: dict[str, bytes]) -> None:
        self.port = port
        self.keys = keys
        self.client = None
        self.last_observation = None
        self.missed = 0
        self.reconnects = 0
        self.max_blind = 0.0
        self.blind_seconds = 0.0
        self.status = 'observed'
        self.last_transport_status = None

    def _read(self, client) -> dict[str, int]:
        # Use one linearizable read of the production count keys per sample.
        if len(self.keys) == 1:
            name, key = next(iter(self.keys.items()))
            raw, _ = client.get(key, serializable=False)
            return {name: 0 if raw is None else int(raw)}
        reads = [client.transactions.get(key) for key in self.keys.values()]
        succeeded, rows = client.transaction(compare=[], success=reads, failure=[])
        assert succeeded
        return {
            name: int(row[0][0]) if row else 0
            for name, row in zip(self.keys, rows, strict=True)
        }

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def summary(self) -> dict:
        return {
            'method': 'linearizable_configured_counts',
            'status': self.status,
            'missed_samples': self.missed,
            'reconnect_attempts': self.reconnects,
            'max_blind_seconds': self.max_blind,
            'blind_seconds': self.blind_seconds,
            'last_transport_status': self.last_transport_status,
        }

    async def sample(self) -> dict[str, int]:
        started = time.monotonic()
        blind_since = self.last_observation or started
        last_error = None
        for attempt in range(3):
            if self.client is None:
                self.reconnects += int(attempt > 0)
                self.client = etcd3.client(host='127.0.0.1', port=self.port, timeout=3)
            try:
                counts = await asyncio.to_thread(self._read, self.client)
            except (etcd3.exceptions.ConnectionTimeoutError,
                    etcd3.exceptions.ConnectionFailedError, grpc.RpcError) as error:
                if isinstance(error, grpc.RpcError):
                    if error.code() not in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.UNAVAILABLE):
                        raise
                    self.last_transport_status = error.code().name
                else:
                    self.last_transport_status = (
                        'DEADLINE_EXCEEDED' if isinstance(error, etcd3.exceptions.ConnectionTimeoutError)
                        else 'UNAVAILABLE'
                    )
                self.missed += 1
                last_error = error
                self.close()
            else:
                self.last_observation = time.monotonic()
                if last_error is None:
                    return counts
                blind = self.last_observation - blind_since
                if blind <= 12:
                    self.status = 'recovered_with_gaps'
                    self.max_blind = max(self.max_blind, blind)
                    self.blind_seconds += blind
                    return counts
                break
            if time.monotonic() - blind_since >= 12 or attempt == 2:
                break
            await asyncio.sleep(0.1)
        blind = time.monotonic() - blind_since
        self.status = 'unavailable'
        self.max_blind = max(self.max_blind, blind)
        self.blind_seconds += blind
        raise TicketObservationUnavailable('Ticket observation outage exceeded its limit') from last_error


async def _report_failed_counts(conn, exc_type, exc, traceback) -> None:
    if exc is None:
        return
    try:
        async with asyncio.timeout(6):
            counts = await conn.fetchval(
                """SELECT json_build_object(
                    'dags', (SELECT count(*) FROM marie_scheduler.dag),
                    'completed_dags', (SELECT count(*) FROM marie_scheduler.dag WHERE state='completed'),
                    'jobs', (SELECT count(*) FROM marie_scheduler.job),
                    'retried_jobs', (SELECT count(*) FROM marie_scheduler.job WHERE retry_count>0),
                    'attempts', (SELECT count(*) FROM marie_scheduler.job_attempt),
                    'accepted_completions', (SELECT count(*) FROM marie_scheduler.job_attempt
                        WHERE terminal_accepted AND terminal_work_state='completed'),
                    'recovered_attempts', (SELECT count(*) FROM marie_scheduler.job_attempt WHERE recovery_at IS NOT NULL),
                    'dispatches', (SELECT count(*) FROM public.ha_dispatch),
                    'effects', (SELECT count(*) FROM public.ha_effect),
                    'fixture_errors', (SELECT count(*) FROM public.ha_errors))"""
            )
    except Exception as diagnostic_error:
        counts = {'unavailable': type(diagnostic_error).__name__}
    print('Capacity durable counts ' + json.dumps(counts), flush=True)


def _delete_namespace(etcd, exc_type, primary, traceback) -> None:
    try:
        etcd.delete_prefix('')
    except Exception as cleanup:
        if primary is None:
            raise
        raise BaseExceptionGroup(
            'Capacity case and etcd namespace cleanup failed', [primary, cleanup]
        ) from None


async def _run_jobs(
    submit, listener, ports, tokens, count, offered, run_id, read_tickets, grant=None
):
    loop = asyncio.get_running_loop()
    indices = iter(range(count))
    completions: dict[str, asyncio.Future] = {}
    submissions = {}
    samples = [await read_tickets()]
    stop_sampling = asyncio.Event()
    grant_at = None

    def completion(dag_id):
        if dag_id not in completions:
            completions[dag_id] = loop.create_future()
        return completions[dag_id]

    async def observe_completions():
        committed = 0
        async for note in listener.notifies():
            event = json.loads(note.payload)
            if event.get('state') in ('completed', 'failed', 'cancelled'):
                assert event['state'] == 'completed', event
                completion(event['dag_id']).set_result(loop.time())
                committed += 1
                if count >= 10_000 and committed % 1000 == 0:
                    print(f'Capacity completions {committed}/{count}', flush=True)

    async def observe_tickets():
        while not stop_sampling.is_set():
            samples.append(await read_tickets())
            try:
                await asyncio.wait_for(stop_sampling.wait(), timeout=0.05)
            except TimeoutError:
                pass

    async def send_until_done():
        for index in indices:
            start = loop.time()
            slot = index % len(ports)
            dag_id = await submit(
                ports[slot], tokens[index % len(tokens)], index, run_id
            )
            accepted = loop.time()
            assert dag_id not in submissions
            submissions[dag_id] = (index, slot, start, accepted)
            if grant is None:
                await asyncio.wait_for(completion(dag_id), timeout=90)

    async with asyncio.TaskGroup() as group:
        observer = group.create_task(observe_completions())
        group.create_task(observe_tickets())
        senders = [
            group.create_task(send_until_done()) for _ in range(min(count, offered))
        ]
        await asyncio.gather(*senders)
        if grant is not None:
            assert (
                not completions
            ), 'A job reached terminal state before the capacity grant'
            grant_at = await grant(submissions.keys())
            async with asyncio.timeout(90 + count):
                await asyncio.gather(*(completion(dag) for dag in submissions))
        stop_sampling.set()
        observer.cancel()
    assert len(submissions) == len(completions) == count
    assert samples
    return (
        submissions,
        {key: f.result() for key, f in completions.items()},
        samples,
        grant_at,
    )


@pytest.mark.timeout(480 + 6 * int(os.getenv('MARIE_SUSPENSION_HA_DAGS', '10')))
async def test_healthy_gateways_complete_single_jobs(tmp_path, monkeypatch):
    pg_port = os.getenv('MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT')
    etcd_port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    shape = os.getenv('MARIE_SUSPENSION_HA_JOB_SHAPE')
    if not (pg_port and etcd_port and shape in ('single', 'diamond')):
        pytest.skip('Enable the executor capacity workload with owned PostgreSQL and etcd ports')
    assert int(etcd_port) not in (2379, 2380) and int(pg_port) != 5432
    from scheduler_scale_submit import stress_submitter

    count = int(os.getenv('MARIE_SUSPENSION_HA_DAGS', '30'))
    nodes_per_dag = 4 if shape == 'diamond' else 1
    node_count = count * nodes_per_dag
    gateways = int(os.getenv('MARIE_SUSPENSION_HA_GATEWAYS', '2'))
    shards = int(os.getenv('MARIE_SUSPENSION_HA_QUEUE_SHARDS', '1'))
    queues = _gateway_queues(gateways, shards)
    capacity = int(os.getenv('MARIE_SUSPENSION_HA_CAPACITY', '8'))
    pool_mode = os.getenv('MARIE_SUSPENSION_HA_EXECUTOR_POOLS', 'shared')
    routing, limits = _executor_layout(queues, capacity, pool_mode)
    offered = int(os.getenv('MARIE_SUSPENSION_HA_IN_FLIGHT', '64'))
    traffic = os.getenv('MARIE_SUSPENSION_HA_TRAFFIC', 'rolling')
    assert traffic in ('rolling', 'preloaded')
    preloaded = traffic == 'preloaded'
    lifecycle_events = os.environ.get('MARIE_SUSPENSION_HA_LIFECYCLE_EVENTS') == '1'
    accepted_events = lifecycle_events and strtobool(
        os.getenv('MARIE_GATEWAY_PUBLISH_ACCEPTED_EVENT', False)
    )
    assert count >= gateways >= 2 and min(capacity, offered) >= 1
    namespace = 'capacity-' + uuid4().hex
    run_id = os.getenv('MARIE_SUSPENSION_HA_RUN_ID', namespace)
    processes, topology, ports = [], [], []
    # The scale plugin chooses the revision-aware subprocess entry point.
    monkeypatch.setattr(ha, 'run_gateway', run_gateway)
    async with owned_database() as (_, conn, config), AsyncExitStack() as stack:
        profile_sql = os.getenv('MARIE_SCHEDULER_SCALE_PROFILE_SQL') == '1'
        if profile_sql:
            await conn.execute('CREATE EXTENSION pg_stat_statements')
        await ha.install_ha_tables(conn)
        stack.push_async_exit(partial(_report_failed_counts, conn))
        scopes, tokens = ha.seed_credentials(config)
        client = await stack.enter_async_context(httpx.AsyncClient(timeout=10))
        etcd = EtcdClient('127.0.0.1', int(etcd_port), namespace=namespace, timeout=3)
        stack.callback(etcd.close)
        stack.push(partial(_delete_namespace, etcd))
        tickets = SemaphoreStore(etcd)

        def set_capacities(granted: bool) -> None:
            for executor, limit in limits.items():
                tickets.set_capacity(executor, limit if granted else 0)

        observer = _TicketObserver(
            int(etcd_port), {name: etcd._mangle_key(_count_key(name)) for name in limits}
        )
        stack.callback(observer.close)
        stack.callback(
            lambda: print('Capacity ticket sampling ' + json.dumps(observer.summary()), flush=True)
        )

        await asyncio.to_thread(set_capacities, not preloaded)
        listener = await stack.enter_async_context(
            await psycopg.AsyncConnection.connect(
                host='127.0.0.1',
                port=int(pg_port),
                user='postgres',
                dbname=config['database'],
                autocommit=True,
            )
        )
        await listener.execute('LISTEN dag_state_changed')
        stack.push_async_callback(_stop_gateways, processes)
        boot_start = time.monotonic()
        for slot in range(gateways):
            port = ha.free_port()
            name = f'gateway-{slot}'
            settings = dict(
                name=name,
                port=port,
                database=config,
                etcd_port=int(etcd_port),
                namespace=namespace,
                scopes=scopes,
                tokens=tokens,
                job_shape=shape,
                lifecycle_events=lifecycle_events,
                queue_name=queues[slot],
                executor_name=routing[queues[slot]],
                configure_rules=False,
                max_active_dags=capacity if preloaded else min(capacity, offered),
                artifacts=str(tmp_path / name),
                log=str(tmp_path / (name + '.log')),
            )
            proc, identity = await ha.start_gateway(settings, client)
            processes.append(proc)
            assert identity['lifecycle_events'] is lifecycle_events
            assert identity['event_router_running'] is lifecycle_events
            assert identity['subscribed_queues'] == [queues[slot]]
            assert identity['executor_name'] == routing[queues[slot]]
            ports.append(port)
            topology.append(dict(identity, port=port))
        assert len({g['owner'] for g in topology}) == gateways
        boot_seconds = time.monotonic() - boot_start
        submit = await stack.enter_async_context(
            stress_submitter(dict(zip(ports, queues)), in_flight=min(count, offered))
        )

        async def grant_preloaded(dag_ids):
            async def persisted():
                return node_count == await conn.fetchval(
                    """SELECT count(*) FROM marie_scheduler.job
                       WHERE state='created' AND dag_id=ANY(%s::uuid[])""",
                    list(dag_ids),
                )

            await ha.until(persisted, timeout=90 + count / 100)
            assert await asyncio.to_thread(tickets.available_count_all) == dict.fromkeys(
                limits, 0
            )
            assert (
                await conn.fetchrow(
                    """SELECT (SELECT count(*) FROM marie_scheduler.job_attempt),
                          (SELECT count(*) FROM public.ha_dispatch),
                          (SELECT count(*) FROM public.ha_effect)"""
                )
                == (0, 0, 0)
            )
            assert count == await conn.fetchval("SELECT count(*) FROM marie_scheduler.dag")
            if shape == 'diamond':
                edges = await conn.fetchval("SELECT count(*) FROM marie_scheduler.job_dependencies")
                assert edges == 4 * count
                print(
                    f'Verified preload: {count} DAGs, {node_count} created jobs, {edges} edges, '
                    '0 attempts, 0 dispatches, 0 effects',
                    flush=True,
                )
            grant_started = asyncio.get_running_loop().time()
            await asyncio.to_thread(set_capacities, True)
            replies = await asyncio.gather(
                *(
                    client.post(
                        f'http://127.0.0.1:{port}/_qualification/capacity-changed'
                    )
                    for port in ports
                )
            )
            for reply in replies:
                reply.raise_for_status()
            return grant_started

        submitted, completed, samples, grant_at = await _run_jobs(
            submit,
            listener,
            ports,
            tokens,
            count,
            offered,
            run_id,
            observer.sample,
            grant_preloaded if preloaded else None,
        )

        rows = await conn.fetch(
            """SELECT j.dag_id::text, j.id,
               (a.terminal_accepted IS TRUE AND a.terminal_work_state='completed'
                AND j.state='completed' AND g.state='completed'
                AND j.retry_count=0 AND a.recovery_at IS NULL
                AND d.attempt_id=a.run_attempt_id AND e.attempt_id=a.run_attempt_id
                AND e.session_id IS NOT DISTINCT FROM j.session_id
                AND d.endpoint=j.data #>> '{metadata,on}'
                AND d.endpoint=a.executor || '://' || split_part(d.endpoint, '://', 2)
                AND split_part(d.endpoint, '://', 2)=ANY(%s::text[])) AS accepted_effect,
               d.gateway, d.pid, extract(epoch FROM (d.at-j.created_on))::float,
               j.name, j.data->'hitl_scope'->>'organization_id',
               (sub.gateway IS NOT NULL AND a.job_name=j.name
                AND a.gateway_instance_id=d.gateway AND a.run_owner=sub.owner) AS subscribed,
               extract(epoch FROM (a.activated_at-j.created_on))::float,
               extract(epoch FROM (d.at-a.activated_at))::float,
               extract(epoch FROM (e.at-d.at))::float,
               extract(epoch FROM (a.terminal_at-e.at))::float, a.executor
               FROM marie_scheduler.job j JOIN marie_scheduler.dag g ON g.id=j.dag_id
               LEFT JOIN marie_scheduler.job_attempt a ON a.job_id=j.id AND a.dag_id=g.id
               LEFT JOIN public.ha_dispatch d ON d.job_id=j.id AND d.dag_id=g.id
               LEFT JOIN public.ha_effect e ON e.job_id=j.id
               LEFT JOIN unnest(%s::text[], %s::text[], %s::text[]) AS sub(gateway, queue, owner)
                   ON sub.gateway=a.gateway_instance_id AND sub.queue=j.name""",
            ['root', 'left', 'right', 'join'] if shape == 'diamond' else ['single'],
            [gateway['gateway'] for gateway in topology],
            [gateway['subscribed_queues'][0] for gateway in topology],
            [gateway['owner'] for gateway in topology],
        )
        assert len(rows) == len({r[1] for r in rows}) == node_count
        assert {r[0] for r in rows} == set(submitted)
        assert all(
            row[2] for row in rows
        ), 'Terminal, dispatch, or fenced effect mismatch'
        assert {(row[3], row[4]) for row in rows} <= {
            (g['gateway'], g['pid']) for g in topology
        }
        for row in rows:
            dag_id = row[0]
            queue, org, subscribed = row[6:9]
            index, slot, _, _ = submitted[dag_id]
            assert (
                subscribed
            ), f'DAG {dag_id} was dispatched outside its queue subscription'
            assert (
                queue == queues[slot]
            ), f'DAG {dag_id} was persisted to the wrong queue'
            assert org == scopes[index % len(tokens)]['organization_id']
            assert row[13] == routing[queue], f'DAG {dag_id} reached the wrong executor'
        counts = await conn.fetchrow(
            """SELECT (SELECT count(*) FROM marie_scheduler.dag),
                      (SELECT count(*) FROM marie_scheduler.job_attempt),
                      (SELECT count(*) FROM public.ha_dispatch),
                      (SELECT count(*) FROM public.ha_effect),
                      (SELECT count(*) FROM public.ha_errors)"""
        )
        assert tuple(counts) == (count, node_count, node_count, node_count, 0)
        graph = await _audit_diamond(conn, count) if shape == 'diamond' else {}
        assert all(
            sample.keys() == limits.keys()
            and all(0 <= used <= limits[name] for name, used in sample.items())
            for sample in samples
        ), 'Executor counters exceeded their assigned capacity'
        total_samples = [sum(sample.values()) for sample in samples]

        async def drained():
            health = await asyncio.gather(
                *(
                    client.get(f'http://127.0.0.1:{port}/_qualification/health')
                    for port in ports
                )
            )
            for i, reply in enumerate(health):
                reply.raise_for_status()
                assert reply.json()['event_router_running'] is lifecycle_events
                assert (
                    processes[i].is_alive() and reply.json()['pid'] == processes[i].pid
                )
            return (
                all(reply.json()['active_dags'] == 0 for reply in health)
                and not await conn.fetchval(
                    """SELECT count(*) FROM marie_scheduler.job
                       WHERE lease_owner IS NOT NULL OR run_owner IS NOT NULL"""
                )
                and not any((await asyncio.to_thread(tickets.list_holders_all)).values())
                and await asyncio.to_thread(tickets.available_count_all) == limits
            )

        await ha.until(drained, timeout=40)
        final_holders = {
            name: len(holders)
            for name, holders in (await asyncio.to_thread(tickets.list_holders_all)).items()
        }
        final_available = await asyncio.to_thread(tickets.available_count_all)
        assert final_holders == dict.fromkeys(limits, 0)
        assert final_available == limits
        phase_counts = await _verify_lifecycle_events(
            conn, count, enabled=lifecycle_events, accepted=accepted_events, nodes_per_dag=nodes_per_dag
        )
        ordered = sorted(submitted.values())
        starts = [s[2] for s in ordered]
        acks = [s[3] for s in ordered]
        last_accepted = max(acks)
        done_times = sorted(completed.values())
        begin = min(starts)
        workload_seconds = done_times[-1] - begin
        # Exclude the initial fill and final drain from the sustained service sample.
        steady = [
            t for t in done_times if starts[min(count, offered) - 1] <= t <= starts[-1]
        ]
        preload_metrics = {}
        if grant_at is not None:
            drain_seconds = done_times[-1] - grant_at
            assert last_accepted <= grant_at <= done_times[0] and drain_seconds > 0
            preload_metrics.update(
                preloaded_jobs=node_count,
                preloaded_dags=count,
                pregrant_dependency_edges=4 * count if shape == 'diamond' else 0,
                pregrant_dispatches=0,
                pregrant_attempts=0,
                pregrant_effects=0,
                preload_http_seconds=last_accepted - begin,
                preload_seconds=grant_at - begin,
                preload_jobs_per_second=node_count / (grant_at - begin),
                drain_seconds=drain_seconds,
                drain_jobs_per_second=node_count / drain_seconds,
                drain_dags_per_second=count / drain_seconds,
                grant_to_completion_latency_seconds=_latency(
                    [t - grant_at for t in done_times]
                ),
            )
        report = {
            **preload_metrics,
            'workload_type': 'capacity',
            'job_shape': shape,
            **graph,
            'traffic': traffic,
            'run_id': run_id,
            'gateways': gateways,
            'topology': topology,
            'dags': count,
            'jobs': node_count,
            'capacity_limit': capacity,
            'lifecycle_events': lifecycle_events,
            'publish_accepted_event': accepted_events,
            'lifecycle_occurrences_by_phase': phase_counts,
            'queue_shards': shards,
            'executor_pool_mode': pool_mode,
            'executor_for_queue': routing,
            'executor_slot_limits': limits,
            'dispatches_by_executor': dict(Counter(row[13] for row in rows)),
            'peak_tickets_by_executor': {
                name: max(sample[name] for sample in samples) for name in limits
            },
            'final_holders_by_executor': final_holders,
            'final_available_by_executor': final_available,
            'dispatches_by_queue': dict(Counter(row[6] for row in rows)),
            'subscription_verified_jobs': sum(row[8] for row in rows),
            'durable_phase_seconds': {
                name: _latency([row[column] for row in rows])
                for column, name in enumerate(
                    ('enqueue_to_activation', 'activation_to_dispatch',
                     'dispatch_to_effect', 'effect_to_terminal'), start=9
                )
            },
            'offered_in_flight': offered,
            'initial_boot_seconds': boot_seconds,
            'workload_seconds': workload_seconds,
            'elapsed_seconds': time.monotonic() - boot_start,
            'workflows_per_second': count / workload_seconds,
            'nodes_per_second': node_count / workload_seconds,
            'acceptance_per_second': count / (last_accepted - begin),
            'steady_workflows_per_second': (
                (len(steady) - 1) / (steady[-1] - steady[0])
                if len(steady) > 1 and steady[-1] > steady[0]
                else None
            ),
            'steady_completions': len(steady),
            'steady_seconds': steady[-1] - steady[0] if steady else 0,
            'submission_latency_seconds': _latency(
                [ack - start for _, _, start, ack in ordered]
            ),
            'enqueue_to_dispatch_latency_seconds': _latency([r[5] for r in rows]),
            'submit_to_completion_latency_seconds': _latency(
                [t - submitted[dag][2] for dag, t in completed.items()]
            ),
            'submissions_by_gateway': dict(Counter(f'gateway-{s[1]}' for s in ordered)),
            'dispatches_by_gateway': dict(Counter(r[3] for r in rows)),
            'accepted_dags': count,
            'completed_dags': len(completed),
            'accepted_jobs': node_count,
            'completed_jobs': len(rows),
            'effects': counts[3],
            'accepted_terminal_attempts': counts[1],
            'killed_attempts': [],
            'recovered_attempts': [],
            'retry_count': 0,
            'backlog_at_last_acceptance': sum(t > last_accepted for t in done_times),
            'final_backlog': 0,
            'final_tickets': 0,
            'final_run_or_queue_leases': 0,
            'final_available_capacity': capacity,
            'final_active_dags_per_gateway': 0,
            'peak_observed_tickets': max(total_samples),
            'capacity_samples': len(samples),
            'ticket_observation': observer.summary(),
            'oversubscription_samples': sum(x > capacity for x in total_samples),
            'boundaries': __doc__,
        }
        if profile_sql:
            report['sql_profile'] = await ha.sql_profile(conn)
        destination = Path(
            os.getenv('MARIE_SUSPENSION_HA_REPORT', str(tmp_path / 'ha-report.json'))
        )
        destination.write_text(json.dumps(report, indent=2))
