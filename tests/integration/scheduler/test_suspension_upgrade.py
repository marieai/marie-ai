from __future__ import annotations

from pathlib import Path

import pytest

from marie.scheduler.suspension import SuspensionStore
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
)


async def test_upgrade_existing_jobs_without_table_rewrite_and_repeat_bundle() -> None:
    schema = Path(__file__).resolve().parents[3] / 'config/psql/schema'
    async with owned_database(install_schema=False) as (repo, conn, _):
        for path in sorted(schema.glob('[0-9][0-9][0-9]_*.sql')):
            if int(path.name[:3]) > 117:
                break
            text = path.read_text().replace('{schema}', 'marie_scheduler')
            if path.name == '002_enums.sql':
                text = text.replace(
                    "ALTER TYPE marie_scheduler.job_state ADD VALUE IF NOT EXISTS 'suspended';",
                    '',
                )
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


@pytest.mark.parametrize(
    'change',
    [
        'DROP TABLE marie_scheduler.job_tool_effect',
        'ALTER TABLE marie_scheduler.job_suspension DROP COLUMN legacy_checkpoint_context',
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


async def test_upgrade_reconnects_only_live_legacy_checkpoint_and_is_repeatable() -> (
    None
):
    from uuid import uuid4

    from tests.integration.scheduler.test_durable_suspension import wake

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        second_job, _, _, old_attempt, _ = await seed_active(repo, conn)
        old_wait = await store.suspend(**request(second_job, old_attempt))
        await store.confirm_cleanup(old_wait['id'], run_attempt_id=str(old_attempt))
        await conn.execute('SELECT marie_scheduler.reset_job(%s)', second_job)

        # Recreate the column layout and retained values of the previous release.
        workspace = uuid4()
        await conn.execute(
            """
            DROP TRIGGER durable_suspension_invalidation ON marie_scheduler.job;
            ALTER TABLE marie_scheduler.job DROP COLUMN current_suspension_id,
                ADD COLUMN suspension_generation integer NOT NULL DEFAULT 0;
            ALTER TABLE marie_scheduler.job_suspension DROP COLUMN legacy_checkpoint_context,
                DROP CONSTRAINT job_suspension_organization_id_fkey,
                ADD COLUMN tenant_id uuid, ADD COLUMN workspace_id uuid, ADD COLUMN generation integer;
            UPDATE marie_scheduler.job SET suspension_generation=1 WHERE id IN
                (SELECT job_id FROM marie_scheduler.job_suspension);
            UPDATE marie_scheduler.job_suspension s SET generation=1,
                tenant_id=(j.data#>>'{hitl_scope,tenant_id}')::uuid
                FROM marie_scheduler.job j WHERE j.id=s.job_id;
            ALTER TABLE marie_scheduler.job_suspension
                ALTER COLUMN generation SET NOT NULL, ALTER COLUMN tenant_id SET NOT NULL,
                ADD UNIQUE(job_id,generation),
                ADD FOREIGN KEY(tenant_id,organization_id) REFERENCES marie_runtime.tenant(id,organization_id);
        """
        )
        await conn.execute(
            'UPDATE marie_scheduler.job_suspension SET workspace_id=%s WHERE id=%s',
            workspace,
            wait['id'],
        )
        await repo.create_tables()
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
        record, sealed = await store.load(
            wait['id'],
            organization_id=scope['organization_id'],
            run_owner='owner',
            run_attempt_id=str(current),
        )
        assert sealed == b'encrypted-native-session'
        assert record['legacy_checkpoint_context'] == {
            'generation': 1,
            'tenant_id': scope['tenant_id'],
            'workspace_id': str(workspace),
        }
