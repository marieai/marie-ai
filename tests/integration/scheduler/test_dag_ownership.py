from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from uuid import uuid4

from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag

from marie.scheduler.repository import JobRepository


async def test_one_dag_owner_fences_leases_dispatch_and_takeover() -> None:
    async with owned_database() as (seed, conn, config), AsyncExitStack() as stack:
        dag_id, jobs = await seed_dag(seed, conn, 'extract', children=4)
        peers = [
            JobRepository(
                config,
                dag_owner=name,
                dag_ttl_seconds=60,
            )
            for name in ('one', 'two')
        ]
        for peer in peers:
            await peer.initialize()
            stack.push_async_callback(peer.close)
        queue = frozenset({'extract'})
        assert not await peers[0].mark_dag_as_active(
            dag_id, subscribed_queues=frozenset({'other'})
        )
        wins = await asyncio.gather(
            *(
                peer.mark_dag_as_active(dag_id, subscribed_queues=queue)
                for peer in peers
            )
        )
        assert sorted(wins) == [False, True]
        first, second = peers[wins.index(True)], peers[wins.index(False)]
        assert first.dag_epochs[dag_id] == 1
        a, b = first.dag_owner, second.dag_owner

        async def queued_owners() -> list[tuple]:
            return await conn.fetch(
                """
                SELECT d.run_owner, count(*), count(j.run_owner)
                FROM marie_scheduler.job j JOIN marie_scheduler.dag d ON d.id=j.dag_id
                WHERE j.dag_id=%s AND j.state='created'
                GROUP BY d.run_owner""",
                dag_id,
            )

        assert await queued_owners() == [(a, 4, 0)]
        # A job added after admission inherits the same assignment immediately.
        late_job = await conn.fetchval(
            "INSERT INTO marie_scheduler.job (name,dag_id) VALUES ('extract',%s) RETURNING id::text",
            dag_id,
        )
        assert await queued_owners() == [(a, 5, 0)]
        assert not await second.lease_jobs([*jobs, late_job], b, 60, 'extract')
        assert not await second.discover_admission_candidates(
            subscribed_queues=queue, limit=1, sla_interval_seconds=60
        )
        root, left, right, join = jobs
        assert await first.lease_jobs([root, left, right], a, 60, 'extract') == {
            root,
            left,
            right,
        }
        root_attempt = (await first.activate_from_lease([root], a, 60, 'gateway-a'))[
            root
        ]
        admission = await first.dispatch_admission(root, a, root_attempt)
        assert admission and not admission.requires_claim
        await conn.execute(
            '''UPDATE marie_scheduler.job SET data=jsonb_set(data, '{metadata,op_params}',
                '{"workload":"repository-agent"}') WHERE id=%s''',
            root,
        )
        assert (await first.dispatch_admission(root, a, root_attempt)).requires_claim
        await conn.execute(
            "UPDATE marie_scheduler.job SET data=data #- '{metadata,op_params}' WHERE id=%s", root
        )
        await conn.execute(
            """UPDATE marie_scheduler.job SET data=jsonb_set(data, '{metadata,ref_type}', '"agent_turn"')
               WHERE id=%s""",
            root,
        )
        assert (await first.dispatch_admission(root, a, root_attempt)).requires_claim
        await conn.execute(
            """UPDATE marie_scheduler.job SET data=data #- '{metadata,ref_type}',
               organization_id=gen_random_uuid() WHERE id=%s""",
            root,
        )
        assert await admission.reserve(0, uuid4(), 'test')
        assert (await first.dispatch_admission(root, a, root_attempt)).requires_claim
        assert await conn.fetchrow(
            """SELECT d.run_owner, j.run_owner, a.run_owner FROM marie_scheduler.job j
               JOIN marie_scheduler.dag d ON d.id=j.dag_id
               JOIN marie_scheduler.job_attempt a ON a.run_attempt_id=j.run_attempt_id
               WHERE j.id=%s""",
            root,
        ) == (a, a, a)

        # A paused process misses its heartbeat while holding an active root and two queued leases.
        await conn.execute(
            "UPDATE marie_scheduler.dag SET run_lease_expires_at=clock_timestamp() WHERE id=%s",
            dag_id,
        )
        assert not await first.renew_dag_claims({dag_id: 1}, queue)
        assert not await first.activate_from_lease([left], a, 60)
        assert not await first.dispatch_admission(root, a, root_attempt)
        assert not await second.mark_dag_as_active(dag_id, subscribed_queues=queue)
        # The durable attempt recovery path must retire the old active root before handoff.
        await conn.execute(
            "UPDATE marie_scheduler.job SET run_lease_expires_at=now()-interval '1 second' WHERE id=%s",
            root,
        )
        assert not await first.extend_run_lease([root], a, root_attempt, 60)
        assert [
            row.id
            for row in await second.recover_expired_run_leases(subscribed_queues=queue)
        ] == [root]
        assert await second.mark_dag_as_active(dag_id, subscribed_queues=queue)
        assert second.dag_epochs[dag_id] == 2
        assert not await first.activate_from_lease([right], a, 60)
        assert not await first.lease_jobs([join], a, 60, 'extract')
        assert not await first.renew_dag_claims({dag_id: 1}, queue)
        assert await second.renew_dag_claims({dag_id: 2}, queue) == {dag_id}
        assert await second.lease_jobs([left, right, join], b, 60, 'extract') == {
            left,
            right,
            join,
        }
        attempts = await second.activate_from_lease(
            [left, right, join], b, 60, 'gateway-b'
        )
        assert set(attempts) == {left, right, join}
        assert not await first.dispatch_admission(join, a, attempts[join])
        assert await second.dispatch_admission(join, b, attempts[join])
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.job_attempt WHERE dag_id=%s AND dag_owner_epoch=2 AND run_owner=%s",
                dag_id,
                b,
            )
            == 3
        )


async def test_suspended_affinity_reset_and_orphan_resolution() -> None:
    async with owned_database() as (seed, conn, config):
        owner = JobRepository(config, pool=seed._pool, dag_owner='one')
        peer = JobRepository(config, pool=seed._pool, dag_owner='two')
        queue = frozenset({'extract'})
        dag_id, _ = await seed_dag(seed, conn, 'extract')
        assert await owner.mark_dag_as_active(dag_id, subscribed_queues=queue)
        await conn.execute(
            "UPDATE marie_scheduler.dag SET state='suspended' WHERE id=%s", dag_id
        )
        await owner.renew_dag_claims({}, queue)
        async with conn.transaction():
            await conn.execute("SET LOCAL marie.suspension_resume = 'on'")
            await conn.execute(
                "UPDATE marie_scheduler.dag SET state='created' WHERE id=%s", dag_id
            )
        assert not await peer.mark_dag_as_active(dag_id, subscribed_queues=queue)
        assert await owner.mark_dag_as_active(dag_id, subscribed_queues=queue)
        assert owner.dag_epochs[dag_id] == 1
        await conn.execute(
            "UPDATE marie_scheduler.dag SET state='created' WHERE id=%s", dag_id
        )
        assert await peer.mark_dag_as_active(dag_id, subscribed_queues=queue)
        assert peer.dag_epochs[dag_id] == 2
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='completed' WHERE dag_id=%s", dag_id
        )
        assert await owner.resolve_dag_state(dag_id) == 'active'
        await conn.execute(
            "UPDATE marie_scheduler.dag SET run_lease_expires_at=clock_timestamp() WHERE id=%s",
            dag_id,
        )
        await owner.resolve_abandoned_dags(frozenset({'other'}))
        assert await owner.resolve_dag_state(dag_id) == 'active'
        await owner.resolve_abandoned_dags(queue)
        assert (
            await conn.fetchrow(
                "SELECT state,run_owner,owner_epoch FROM marie_scheduler.dag WHERE id=%s",
                dag_id,
            )
        ) == ('completed', 'one', 3)
