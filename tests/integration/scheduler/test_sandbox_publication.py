from __future__ import annotations

import pytest

from marie.executor.agent.sandbox_recovery import Lifecycle
from tests.integration.scheduler.test_sandbox_allocations import claim, prepare
from tests.integration.scheduler.test_sandbox_allocations import db as db
from tests.integration.scheduler.test_sandbox_recovery import FixtureProvider


async def test_commit_then_worker_dies(db):
    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    item = await run.load(winner)
    provider = FixtureProvider()
    assert await run.run_claimed(item, provider, b'{}') == b'{"text":"42"}'
    with pytest.raises(PermissionError):
        await run.run_claimed(item, provider, b'{}')
    assert provider.started == 1
    output = {'text': '42'}
    async with pool.acquire() as tx, tx.transaction():
        assert await store.commit_result(tx, winner, output)
    await pool.execute(f'UPDATE {store.schema}.job SET run_lease_expires_at=now()')
    assert await run.cleanup(c.run_attempt_id, provider=provider)
    async with pool.acquire() as tx, tx.transaction():
        assert await store.commit_result(tx, winner, output)
        assert not await store.commit_result(tx, winner, {'text': 'changed'})
        assert await store.reserve_materialization(tx, winner)
        assert not await store.reserve_materialization(tx, winner)
        assert (
            await tx.fetchval(
                f"SELECT output FROM {store.schema}.job WHERE id=%s", c.job_id
            )
            == output
        )


@pytest.mark.parametrize(
    'revocation',
    [
        "job SET sandbox=sandbox || jsonb_build_object('revoked',true)",
        "job SET sandbox=sandbox || jsonb_build_object('pin','other')",
        "job SET data=jsonb_set(data,'{metadata,op_params,task}',to_jsonb('other'::text))",
    ],
)
async def test_revocation_during_staging(db, revocation):
    pool, store = db
    c, b = await prepare(db)
    winner = await claim(db, c, b)
    run = Lifecycle(pool, store.schema)
    await run.run_claimed(await run.load(winner), FixtureProvider(), b'{}')
    await pool.execute(f'UPDATE {store.schema}.{revocation}')
    async with pool.acquire() as tx, tx.transaction():
        assert not await store.commit_result(tx, winner, {'text': '42'})
        assert not await store.reserve_materialization(tx, winner)
