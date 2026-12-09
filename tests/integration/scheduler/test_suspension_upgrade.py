from __future__ import annotations

from pathlib import Path

import pytest

from marie.scheduler.suspension import SuspensionStore
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
    wake,
)


async def test_install_suspension_for_existing_jobs_without_table_rewrite() -> None:
    schema = Path(__file__).resolve().parents[3] / 'config/psql/schema'
    async with owned_database(install_schema=False) as (repo, conn, _):
        for path in sorted(schema.glob('[0-9][0-9][0-9]_*.sql')):
            if path.name == '119_job_suspension.sql':
                break
            text = path.read_text().replace('{schema}', 'marie_scheduler')
            async with conn.transaction():
                await conn.execute(text)
        _, [job] = await seed_dag(repo, conn, 'upgrade')
        before = await conn.fetchval(
            "SELECT pg_relation_filenode('marie_scheduler.job')"
        )
        await repo.create_tables()
        assert (
            await conn.fetchval("SELECT pg_relation_filenode('marie_scheduler.job')")
            == before
        )
        assert (
            await conn.fetchval(
                'SELECT session_id FROM marie_scheduler.job WHERE id=%s', job
            )
            is None
        )
        await activate(conn, job)
        session = await conn.fetchval(
            'SELECT session_id FROM marie_scheduler.job WHERE id=%s', job
        )
        assert session is not None
        await repo.create_tables()
        assert (
            await conn.fetchval(
                'SELECT session_id FROM marie_scheduler.job WHERE id=%s', job
            )
            == session
        )


async def test_purge_removes_terminal_suspension_history() -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, _, attempt, _ = await seed_active(repo, conn)
        wait = await SuspensionStore(repo._pool).suspend(**request(job, attempt))
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='cancelled',completed_on=now()-interval '2 days' WHERE dag_id=%s",
            dag,
        )
        await conn.execute(
            "UPDATE marie_scheduler.dag SET state='cancelled',completed_on=now()-interval '2 days' WHERE id=%s",
            dag,
        )
        assert await conn.fetchrow(
            'SELECT * FROM marie_scheduler.purge_dags_older_than(24)'
        ) == (1, 2)
        assert not await conn.fetchval(
            'SELECT true FROM marie_scheduler.job_suspension WHERE id=%s', wait['id']
        )


async def test_scheduler_can_execute_and_resume_without_invoice_storage() -> None:
    async with owned_database() as (repo, conn, _):
        await repo.validate_durable_scheduler_schema()
        assert (
            await conn.fetchval("SELECT to_regclass('marie_scheduler.job_tool_effect')")
            is None
        )
        assert (
            await conn.fetchval(
                "SELECT to_regclass('marie_workflow_examples.invoice_note')"
            )
            is None
        )
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        job_data, prior = await store.execution(
            job, run_owner='owner', run_attempt_id=str(attempt)
        )
        assert job_data['id'] == job and prior is None
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await store.resume(wait['id'], event=wake(), **scope)
        current = await activate(conn, job)
        _, prior = await store.execution(
            job, run_owner='owner', run_attempt_id=str(current)
        )
        assert prior['id'] == wait['id']


@pytest.mark.parametrize(
    'change',
    [
        'DROP TABLE marie_scheduler.job_suspension CASCADE',
        'ALTER TABLE marie_scheduler.job DROP COLUMN current_suspension_id CASCADE',
    ],
)
async def test_preflight_rejects_incomplete_suspension_schema(change: str) -> None:
    from marie.excepts import RuntimeFailToStart

    async with owned_database() as (repo, conn, _):
        await repo.validate_durable_scheduler_schema()
        await conn.execute(change)
        with pytest.raises(RuntimeFailToStart, match='suspension'):
            await repo.validate_durable_scheduler_schema()


async def test_expired_wait_cancels_pending_dag_jobs_and_can_be_purged() -> None:
    async with owned_database() as (repo, conn, _):
        job, dag, child, attempt, _ = await seed_active(repo, conn)
        _, [unrelated] = await seed_dag(repo, conn, 'unrelated')
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await conn.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=now()-interval '1 second' WHERE id=%s",
            wait['id'],
        )
        assert await store.expire() == 1
        assert await store.expire() == 0
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', child
            )
            == 'cancelled'
        )
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', unrelated
            )
            == 'created'
        )
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.dag WHERE id=%s', dag
            )
            == 'failed'
        )
        await conn.execute(
            "UPDATE marie_scheduler.dag SET completed_on=now()-interval '2 days' WHERE id=%s",
            dag,
        )
        assert await conn.fetchrow(
            'SELECT * FROM marie_scheduler.purge_dags_older_than(24)'
        ) == (1, 2)
        assert not await conn.fetchval(
            'SELECT true FROM marie_scheduler.job_suspension WHERE id=%s', wait['id']
        )


async def test_reinstall_preserves_live_wait_and_reset_job() -> None:
    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        second_job, _, _, old_attempt, _ = await seed_active(repo, conn)
        old_wait = await store.suspend(**request(second_job, old_attempt))
        await store.confirm_cleanup(old_wait['id'], run_attempt_id=str(old_attempt))
        await conn.execute('SELECT marie_scheduler.reset_job(%s)', second_job)

        await repo.create_tables()
        records = await conn.fetch(
            'SELECT id::text,current_suspension_id::text FROM marie_scheduler.job WHERE id=ANY(%s::uuid[])',
            [job, second_job],
        )
        assert dict(records) == {job: wait['id'], second_job: None}
        await store.resume(
            wait['id'], event=wake(), organization_id=scope['organization_id']
        )
        current = await activate(conn, job)
        _, sealed = await store.load(
            wait['id'],
            organization_id=scope['organization_id'],
            run_owner='owner',
            run_attempt_id=str(current),
        )
        assert sealed == b'encrypted-native-session'
