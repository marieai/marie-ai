from pathlib import Path

from tests.integration.scheduler._queue_consumer_harness import owned_database

SCHEMA = Path(__file__).resolve().parents[3] / 'config/psql/schema'


async def test_workflow_views_install_and_replay_as_plain_sql() -> None:
    async with owned_database() as (_, conn, _):
        assert await conn.fetchval("SELECT to_regnamespace('workflow_query')") is None
        await conn.execute((SCHEMA / '141_workflow_selection.sql').read_text())
        sources = await conn.fetch(
            """SELECT view_name, table_schema, table_name
               FROM information_schema.view_table_usage
               WHERE view_schema = 'marie_runtime'
                 AND view_name IN ('workflow_dags', 'workflow_jobs')
               ORDER BY view_name, table_name"""
        )
        assert sources == [
            ('workflow_dags', 'marie_scheduler', 'dag'),
            ('workflow_jobs', 'marie_scheduler', 'dag'),
            ('workflow_jobs', 'marie_scheduler', 'job'),
            ('workflow_jobs', 'marie_scheduler', 'job_search_document'),
        ]
        async with conn.transaction():
            await conn.execute('SET LOCAL ROLE marie_workflow_reader')
            assert (
                await conn.fetchval('SELECT count(*) FROM marie_runtime.workflow_dags')
                == 0
            )
            assert (
                await conn.fetchval('SELECT count(*) FROM marie_runtime.workflow_jobs')
                == 0
            )
            assert not await conn.fetchval(
                """SELECT EXISTS (
                    SELECT FROM pg_class
                    WHERE relnamespace IN ('marie_runtime'::regnamespace, 'marie_scheduler'::regnamespace)
                      AND relkind IN ('r', 'p', 'v', 'm')
                      AND oid NOT IN ('marie_runtime.workflow_dags'::regclass,
                                      'marie_runtime.workflow_jobs'::regclass)
                      AND has_table_privilege(oid, 'SELECT')
                )"""
            )


async def test_upgrade_from_revision_138_installs_runtime_views() -> None:
    async with owned_database() as (repo, conn, _):
        await conn.execute("""
            UPDATE marie_scheduler.version SET version = 138;
            DROP VIEW marie_runtime.workflow_dags, marie_runtime.workflow_jobs;
        """)
        assert not await repo.is_installed()
        await repo.create_tables()
        assert await repo.is_installed()
        assert await conn.fetchval("""
            SELECT to_regclass('marie_runtime.workflow_dags') IS NOT NULL
               AND to_regclass('marie_runtime.workflow_jobs') IS NOT NULL
               AND to_regnamespace('workflow_query') IS NULL
        """)
