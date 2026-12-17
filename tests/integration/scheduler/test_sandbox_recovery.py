from __future__ import annotations

import pytest

from marie.executor.agent.sandbox_provider import Observation
from marie.executor.agent.sandbox_recovery import Lifecycle
from tests.integration.scheduler.test_sandbox_allocations import DATA, claim, prepare
from tests.integration.scheduler.test_sandbox_allocations import db as db


class FixtureProvider:
    def __init__(self, available=True):
        self.started = 0
        self.free = available
        self.stopped = 0
        self.outcome = Observation.DISPOSED

    async def available(self):
        return self.free

    async def start(self, item):
        self.started += 1
        await item.remember({'settled': True})

    async def invoke(self, item, payload):
        return b'{"text":"42"}'

    async def dispose(self, item):
        self.stopped += 1
        return self.outcome


async def test_inserted_resource_matches_reload_and_rejects_stale_version(db) -> None:
    pool, store = db
    c, binding = await prepare(db)
    lifecycle = Lifecycle(pool, store.schema)
    async with pool.acquire() as tx, tx.transaction():
        winner, row = await store.claim_and_record(tx, c, binding)
    item = lifecycle.restore(row, winner)
    recovered = await lifecycle.load(winner)
    assert item.claim == recovered.claim == winner
    assert item.binding == recovered.binding == binding
    assert item.deadline == recovered.deadline
    with pytest.raises(ValueError, match='Inconsistent'):
        lifecycle.restore({**row, 'job_id': 'wrong'}, winner)

    assert await lifecycle.check(winner, 'launching') == DATA['metadata']
    async with pool.acquire() as tx, tx.transaction():
        assert not await store.advance(tx, c.run_attempt_id, row['version'], 'ready')
    await lifecycle.check(winner, 'ready')
    with pytest.raises(PermissionError, match='Spent'):
        await lifecycle.check(winner, 'ready')


async def test_late_create_after_cancel(db):
    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    item = await run.load(winner)
    provider = FixtureProvider()
    await run.check(winner, 'launching')
    assert not await run.cleanup(c.run_attempt_id, provider=provider)
    assert provider.stopped == 0
    await pool.execute(f'UPDATE {store.schema}.job SET run_lease_expires_at=now()')
    provider.outcome = Observation.ABSENT
    assert not await run.cleanup(c.run_attempt_id, provider=provider)
    await pool.execute(
        f'UPDATE {store.schema}.execution_resource SET settlement_bound=now()'
    )
    assert not await run.cleanup(c.run_attempt_id, provider=provider)
    with pytest.raises(PermissionError):
        await item.remember({'invoke_started': True})
    await item.remember({'instance_id': 'late-1', 'settled': True})
    assert await run.cleanup(c.run_attempt_id, provider=provider)
    assert not await run.cleanup(c.run_attempt_id, provider=provider)
    assert provider.stopped == 3


async def test_orphan_after_history_purge(db):
    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    await pool.execute(f'DELETE FROM {store.schema}.job_attempt')
    assert await run.cleanup(c.run_attempt_id, provider=FixtureProvider())
    assert not await store.revalidate(pool, winner)


async def test_fallback_cannot_clear_unstarted_allocation(db):
    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    with pytest.raises(PermissionError):
        await run.cleanup(
            c.run_attempt_id, worker=winner, provider=FixtureProvider(), fallback=True
        )
    assert (
        await pool.fetchval(f'SELECT cleanup FROM {store.schema}.execution_resource')
        == 'pending'
    )


async def test_supervisor_recovery_after_worker_loss(db):
    import asyncio

    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    provider = FixtureProvider()
    await run.run_claimed(await run.load(winner), provider, b'{}')
    await pool.execute(f'UPDATE {store.schema}.job SET run_lease_expires_at=now()')
    reaper = asyncio.create_task(run.recover(node=c.host_id, provider=provider))
    try:
        async with asyncio.timeout(4):
            while not await pool.fetchval(
                f"SELECT cleanup='confirmed' FROM {store.schema}.execution_resource"
            ):
                await asyncio.sleep(0.05)
        assert provider.stopped == 1
        assert not await store.revalidate(pool, winner)
    finally:
        reaper.cancel()
        await asyncio.gather(reaper, return_exceptions=True)


async def test_uncertain_cleanup_remains_visible_independently_of_other_workers(
    db,
) -> None:
    pool, store = db
    c, b = await prepare(db)
    other, other_binding = await prepare(db)
    owner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    provider = FixtureProvider()
    await run.run_claimed(await run.load(owner), provider, b'{}')
    provider.outcome = Observation.UNKNOWN
    assert not await run.cleanup(c.run_attempt_id, worker=owner, provider=provider)
    second = await claim(db, other, other_binding)
    assert (
        await pool.fetchval(
            f"SELECT count(*) FROM {store.schema}.execution_resource WHERE cleanup='pending'"
        )
        == 2
    )
    provider.outcome = Observation.DISPOSED
    assert await run.cleanup(c.run_attempt_id, provider=provider)
    assert not await run.cleanup(c.run_attempt_id, provider=provider)
    assert await run.cleanup(other.run_attempt_id, worker=second, provider=provider)
    assert (provider.started, provider.stopped) == (1, 2)


async def test_cancel_before_send(db) -> None:
    pool, store = db
    c, b = await prepare(db)
    owner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    provider = FixtureProvider()
    await pool.execute(
        f"UPDATE {store.schema}.job SET sandbox=sandbox || jsonb_build_object('revoked',true)"
    )
    with pytest.raises(PermissionError):
        await run.run_claimed(await run.load(owner), provider, b'{}')
    assert await run.cleanup(c.run_attempt_id, provider=provider)
    assert (provider.started, provider.stopped) == (0, 0)


async def test_idle_cloud_replica_recovers_matching_release_across_organizations(
    db, monkeypatch
):
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from marie.executor.agent import sandbox_worker
    from marie.executor.agent.sandbox_contracts import load_deployment, resolve_binding

    pool, store = db
    config = load_deployment(Path('tests/fixtures/sandbox/application.yml').read_text())
    provider = FixtureProvider()
    monkeypatch.setattr(sandbox_worker, 'configured_provider', lambda _, **kwargs: provider)
    run = Lifecycle(pool, store.schema)
    jobs = []
    other_image = config.model_copy(update={'image_digest': '9' * 64})
    for deployment in (config, config, other_image):
        c, _ = await prepare(db, target=False)
        binding = resolve_binding(
            deployment, c.route, 'python', organization_id=c.organization_id
        )
        await pool.execute(
            f'UPDATE {store.schema}.job SET sandbox=NULL WHERE id=%s', c.job_id
        )
        assert await store.reserve(
            pool,
            c.job_id,
            c.run_attempt_id,
            c.run_owner,
            0,
            c.worker_incarnation,
            'proof',
        )
        item = await run.load(await claim(db, c, binding))
        await run.run_claimed(item, provider, b'{}')
        jobs.append(c)
    await pool.execute(f'UPDATE {store.schema}.job SET run_lease_expires_at=now()')
    assert jobs[0].organization_id != jobs[1].organization_id
    replica = sandbox_worker.AttemptWorker(
        config.model_copy(
            update={
                'schema_name': store.schema,
                'database_dsn_env': None,
            }
        ),
        'application',
    )
    storage = SimpleNamespace(connection_pool=AsyncMock(return_value=pool))
    replica.start_recovery(
        SimpleNamespace(_job_info_client=SimpleNamespace(storage=storage))
    )
    try:
        async with asyncio.timeout(5):
            while not await pool.fetchval(
                f"SELECT count(*) >= 2 FROM {store.schema}.execution_resource WHERE cleanup='confirmed'",
            ):
                await asyncio.sleep(0.02)
    finally:
        await replica.aclose()
    assert provider.stopped == 2
    assert await pool.fetchval(
        f"SELECT cleanup='pending' FROM {store.schema}.execution_resource WHERE job_id=%s",
        jobs[2].job_id,
    )
