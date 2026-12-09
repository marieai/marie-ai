from __future__ import annotations

import hashlib

from psycopg.types.json import Jsonb

from tests.integration.scheduler._queue_consumer_harness import production_database
from tests.integration.scheduler.test_durable_suspension import (
    request,
    seed_active,
    wake,
)


async def test_node_reconciles_only_positively_reaped_owned_suspensions() -> None:
    from deploy.firecracker.service import reconcile_suspension_cleanup
    from marie.scheduler.suspension import SuspensionStore

    async with production_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        profile = 'retired-profile-digest'
        await conn.execute(
            'UPDATE marie_scheduler.job_attempt SET metadata=%s WHERE run_attempt_id=%s',
            Jsonb({'firecracker': {'node': 'node-a', 'profile': profile}}),
            attempt,
        )
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.resume(wait['id'], event=wake(), **scope)
        key = hashlib.sha256(f'{job}/{attempt}'.encode()).hexdigest()
        observed = []

        def reaped(candidate: str) -> bool:
            observed.append(candidate)
            return candidate == key

        assert (
            await reconcile_suspension_cleanup(
                repo._pool, node='node-b', cleaned=reaped
            )
            == 0
        )
        assert not observed
        assert (
            await reconcile_suspension_cleanup(
                repo._pool, node='node-a', cleaned=lambda _: False
            )
            == 0
        )
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'suspended'
        )
        assert (
            await reconcile_suspension_cleanup(
                repo._pool, node='node-a', cleaned=reaped
            )
            == 1
        )
        assert observed == [key]
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'created'
        )
        assert (
            await reconcile_suspension_cleanup(
                repo._pool, node='node-a', cleaned=reaped
            )
            == 0
        )
