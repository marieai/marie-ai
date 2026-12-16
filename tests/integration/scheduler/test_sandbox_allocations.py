from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

from marie.executor.agent.sandbox_allocation import SandboxStore, sandbox_pin, snapshot
from marie.executor.agent.sandbox_contracts import Binding, ClaimInput

SQL = Path(__file__).resolve().parents[3] / 'config/psql/schema'
ROUTE = 'agent_executor://agent/execute'
TASK = {'task': 'answer', 'workload': 'python'}
DATA = {'metadata': {'on': ROUTE, 'op_params': TASK}}


def test_bundle_parity():
    for revision in ('005', '006', '088', '130', '132', '133', '134', '135', '136'):
        (path,) = SQL.glob(revision + '*.sql')
        assert (
            path.read_bytes()
            == (
                SQL.parents[2]
                / 'deploy/helm/charts/marie/charts/server/files/psql/schema'
                / path.name
            ).read_bytes()
        )


@pytest.fixture
async def db():
    port = os.getenv('MARIE_SANDBOX_TEST_PG_PORT')
    if not port:
        pytest.skip('requires a disposable PostgreSQL port')
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(f'postgresql://postgres@127.0.0.1:{int(port)}/postgres')
    s = 'sb_' + uuid4().hex
    try:
        for rev in ('001', '002', '005', '065', '130', '130'):
            (script,) = SQL.glob(rev + '_*.sql')
            await pool.execute(script.read_text().replace('{schema}', s))
        yield pool, SandboxStore(s)
    finally:
        await pool.execute(f'DROP SCHEMA {s} CASCADE')
        await pool.close()


async def prepare(db, target=True, *, organization_id=None, data=None):
    pool, store = db
    s = store.schema
    org, job, attempt, worker, dag = (uuid4() for _ in range(5))
    org = organization_id or org
    data = DATA if data is None else data
    b = Binding(
        organization_id=org,
        route=ROUTE,
        runtime={
            'provider': 'self_hosted',
            'profile': 'box',
            'profile_digest': 'a' * 64,
        },
        image_digest='b' * 64,
        timeout_seconds=30,
        max_input_bytes=1024,
        max_output_bytes=1024,
        target={
            'contract': 'application',
            'workload': 'python',
            'profile_digest': 'c' * 64,
            'policy': 'box',
        },
    )
    _, identity = snapshot(data)
    async with pool.acquire() as tx, tx.transaction():
        await tx.execute(
            f"""INSERT INTO {s}.job(id,dag_id,name,state,run_owner,run_attempt_id,run_lease_expires_at,data,organization_id,sandbox)
            VALUES (%s,%s,'agent','active','owner',%s,now()+interval '1 minute',%s::jsonb,%s,%s::jsonb)""",
            job,
            dag,
            attempt,
            json.dumps(data),
            org,
            json.dumps(sandbox_pin(identity, b.digest)),
        )
        await tx.execute(
            f"""INSERT INTO {s}.job_attempt(job_id,dag_id,job_name,run_attempt_id,run_owner,scheduler_lease_owner,executor)
            VALUES (%s,%s,'agent',%s,'owner','owner','agent_executor')""",
            job,
            dag,
            attempt,
        )
        if target:
            assert await store.target(tx, job, attempt, 'owner', 0, worker)
    return ClaimInput(
        job_id=job,
        run_attempt_id=attempt,
        run_owner='owner',
        organization_id=org,
        route=ROUTE,
        dispatch_epoch=1,
        worker_incarnation=worker,
        host_id='host',
        input_digest=identity,
    ), b


async def test_upgrade_history_records_authenticated_organization(db) -> None:
    pool, store = db
    schema = store.schema
    for path in ('006_job_history.sql', 'lease/012_job_update_trigger_function.sql'):
        await pool.execute((SQL / path).read_text().replace('{schema}', schema))
    await pool.execute(f"""ALTER TABLE {schema}.job_history DROP COLUMN organization_id;
        CREATE TRIGGER audit_insert AFTER INSERT ON {schema}.job
        FOR EACH ROW EXECUTE FUNCTION {schema}.job_update_trigger_function()""")
    migration = (SQL / '136_job_history_organization.sql').read_text()
    for _ in range(2):
        await pool.execute(migration.replace('{schema}', schema))
    claim, _ = await prepare(db)
    assert await pool.fetchval(
        f'SELECT organization_id FROM {schema}.job_history WHERE id=%s',
        claim.job_id,
    ) == claim.organization_id


async def test_upgrade_legacy_owner_once(db):
    pool, store = db
    c, _ = await prepare(db)
    s = store.schema
    (script,) = SQL.glob('130_*.sql')
    upgrade = script.read_text().replace('{schema}', s)
    await pool.execute(f"""ALTER TABLE {s}.job RENAME COLUMN sandbox TO execution;
        UPDATE {s}.job SET execution=execution || jsonb_build_object('organization_id',organization_id);
        ALTER TABLE {s}.job DROP COLUMN organization_id""")
    await pool.execute(upgrade)
    await pool.execute(upgrade)
    assert await pool.fetchval(
        f"""SELECT organization_id=%s AND sandbox ? 'pin' AND NOT sandbox ? 'organization_id'
            FROM {s}.job WHERE id=%s""",
        c.organization_id,
        c.job_id,
    )


async def test_reject_legacy_owner_conflict(db):
    pool, store = db
    await prepare(db)
    s = store.schema
    await pool.execute(f"""ALTER TABLE {s}.job RENAME COLUMN sandbox TO execution;
        UPDATE {s}.job SET execution=execution || jsonb_build_object('organization_id', gen_random_uuid())""")
    (script,) = SQL.glob('130_*.sql')
    with pytest.raises(Exception, match='Conflicting organization'):
        await pool.execute(script.read_text().replace('{schema}', s))


async def claim(db, c, b):
    pool, store = db
    async with pool.acquire() as tx, tx.transaction():
        winner, _ = await store.claim_and_record(tx, c, b)
        return winner


async def test_malformed_job_refuses_claim_and_revalidation(db) -> None:
    pool, store = db
    c, binding = await prepare(db)
    await pool.execute(f"UPDATE {store.schema}.job SET data='{{}}'")
    with pytest.raises(PermissionError):
        await claim(db, c, binding)
    assert not await pool.fetchval(
        f'SELECT count(*) FROM {store.schema}.execution_resource'
    )
    await pool.execute(
        f"UPDATE {store.schema}.job SET data=%s::jsonb", json.dumps(DATA)
    )
    winner = await claim(db, c, binding)
    await pool.execute(f"UPDATE {store.schema}.job SET data='{{}}'")
    assert await store.revalidate(pool, winner) is None


async def test_two_workers_one_attempt(db):
    pool, store = db
    c, b = await prepare(db)

    results = await asyncio.gather(
        claim(db, c, b), claim(db, c, b), return_exceptions=True
    )
    assert sum(isinstance(r, PermissionError) for r in results) == 1
    winner = next(r for r in results if not isinstance(r, Exception))
    async with pool.acquire() as tx, tx.transaction():
        assert await store.revalidate(tx, winner)
        await tx.execute(
            f"UPDATE {store.schema}.job SET sandbox=sandbox || jsonb_build_object('revoked',true)"
        )
        assert not await store.revalidate(tx, winner)


async def test_reaper_survives_attempt_purge(db):
    pool, store = db
    c, b = await prepare(db)
    await claim(db, c, b)
    await pool.execute(f'DELETE FROM {store.schema}.job_attempt')
    assert (
        await pool.fetchval(f'SELECT count(*) FROM {store.schema}.execution_resource')
        == 1
    )


async def test_only_one_new_resource_table_and_no_activation_trigger(db) -> None:
    pool, store = db
    assert await pool.fetchval(
        """SELECT array_agg(tablename ORDER BY tablename) FROM pg_tables
           WHERE schemaname=%s AND (tablename LIKE 'sandbox_%%' OR tablename='execution_resource')""",
        store.schema,
    ) == ['execution_resource']
    assert not await pool.fetchval(
        "SELECT true FROM pg_trigger WHERE tgrelid=%s::regclass AND tgname='sandbox_activation'",
        store.schema + '.job_attempt',
    )


async def test_worker_with_different_image_cannot_claim(db) -> None:
    c, binding = await prepare(db)
    with pytest.raises(PermissionError):
        await claim(db, c, binding.model_copy(update={'image_digest': 'f' * 64}))
    assert await claim(db, c, binding)


async def test_upgrade_requires_drained_prototype(db) -> None:
    pool, store = db
    s = store.schema
    migration = (SQL / '130_execution_resource.sql').read_text().replace('{schema}', s)
    await pool.execute(f"""CREATE TABLE {s}.sandbox_route(accepting boolean);
        CREATE TABLE {s}.sandbox_allocation(cleanup text);
        CREATE TABLE {s}.sandbox_input(job_id uuid);
        INSERT INTO {s}.sandbox_route VALUES (false);
        INSERT INTO {s}.sandbox_allocation VALUES ('pending');""")
    from psycopg.errors import RaiseException

    with pytest.raises(RaiseException, match='Drain sandbox'):
        await pool.execute(migration)
    await pool.execute(f"UPDATE {s}.sandbox_allocation SET cleanup='confirmed'")
    await pool.execute(migration)
    await pool.execute(f"""CREATE TABLE {s}.sandbox_effect(state text);
        INSERT INTO {s}.sandbox_effect VALUES ('unknown');""")
    with pytest.raises(RaiseException, match='Reconcile'):
        await pool.execute(migration)
    await pool.execute(f"UPDATE {s}.sandbox_effect SET state='confirmed'")
    await pool.execute(migration)
    assert (
        await pool.fetchval(f'SELECT cleanup FROM {s}.sandbox_allocation')
        == 'confirmed'
    )


async def test_first_claim_pins_release_and_prevents_downgrade(db):
    pool, store = db
    c, binding = await prepare(db, target=False)
    await pool.execute(f'UPDATE {store.schema}.job SET sandbox=NULL')
    async with pool.acquire() as tx, tx.transaction():
        assert await store.target(
            tx, c.job_id, c.run_attempt_id, 'owner', 0, c.worker_incarnation
        )
    assert await pool.fetchval(f'SELECT sandbox FROM {store.schema}.job') == {}
    changed = c.model_copy(update={'input_digest': '0' * 64})
    with pytest.raises(PermissionError):
        await claim(db, changed, binding)
    assert await pool.fetchval(f'SELECT sandbox FROM {store.schema}.job') == {}
    await claim(db, c, binding)
    assert await pool.fetchval(
        f'SELECT sandbox FROM {store.schema}.job'
    ) == sandbox_pin(c.input_digest, binding.digest)
    async with pool.acquire() as tx, tx.transaction():
        retry = uuid4()
        await tx.execute(f'UPDATE {store.schema}.job SET run_attempt_id=%s', retry)
        await tx.execute(f"""INSERT INTO {store.schema}.job_attempt(job_id,dag_id,job_name,run_attempt_id,run_owner,scheduler_lease_owner,executor)
             SELECT id,dag_id,name,run_attempt_id,run_owner,run_owner,'agent_executor' FROM {store.schema}.job""")
        assert await store.target(tx, c.job_id, retry, 'owner', 0, c.worker_incarnation)
    new = c.model_copy(update={'run_attempt_id': retry})
    with pytest.raises(PermissionError):
        await claim(db, new, binding.model_copy(update={'image_digest': '1' * 64}))
    await claim(db, new, binding)
