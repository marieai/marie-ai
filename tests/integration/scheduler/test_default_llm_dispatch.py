import asyncio
import os
from pathlib import Path

import pytest
from marie.engine.llm_queue.config import LlmQueueRuntimeConfig
from marie.engine.llm_queue.scheduler_config import DatabaseSchedulerConfigSource

from marie.excepts import RuntimeFailToStart
from marie.scheduler.fixtures import create_sql_from_file
from marie.serve.runtimes.gateway.marie.llm_dispatch_runtime import (
    GatewayLlmDispatchRuntime,
)
from marie.serve.runtimes.gateway.marie.llm_scheduler_config import (
    PostgresSchedulerConfigRepository,
)
from tests.integration.scheduler._queue_consumer_harness import owned_database

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "config/psql/schema"
LEGACY_DEFAULT_ROW = (
    "INSERT INTO {schema}.llm_queue_fabric_config (fabric_group_id) "
    "VALUES ('default') ON CONFLICT (fabric_group_id) DO NOTHING;"
)


@pytest.fixture
def legacy_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for entry in SCHEMA_DIR.iterdir():
        if entry.name != "bootstrap":
            (tmp_path / entry.name).symlink_to(entry)
    (tmp_path / "070_llm_queue_default_fabric_seed.sql").write_text(LEGACY_DEFAULT_ROW)
    monkeypatch.setenv("MARIE_SCHEMA_DIR", str(tmp_path))
    return tmp_path


async def test_missing_first_install_seed_fails_before_schema_changes(
    legacy_mount: Path,
) -> None:
    async with owned_database(install_schema=False) as (repo, conn, _config):
        with pytest.raises(
            RuntimeFailToStart, match=r"bootstrap/default_llm_dispatch\.sql"
        ):
            await repo.create_tables()
        assert (
            await conn.fetchval("SELECT to_regclass('marie_scheduler.version')") is None
        )


@pytest.mark.parametrize("with_operator_pool", [False, True])
async def test_first_install_with_legacy_fabric_row(
    legacy_mount: Path, with_operator_pool: bool
) -> None:
    (legacy_mount / "bootstrap").symlink_to(SCHEMA_DIR / "bootstrap")
    if with_operator_pool:
        (legacy_mount / "071_operator_pool_test.sql").write_text(
            "INSERT INTO {schema}.llm_queue_pool (fabric_group_id, pool_id) "
            "VALUES ('default', 'operator-pool');"
        )
    async with owned_database() as (repo, conn, _config):
        assert await repo.is_installed()
        pool_ids = await conn.fetchval(
            "SELECT array_agg(pool_id ORDER BY pool_id) FROM marie_scheduler.llm_queue_pool "
            "WHERE fabric_group_id='default'"
        )
        assert pool_ids == (
            ['operator-pool']
            if with_operator_pool
            else ['default', 'document-large', 'document-medium', 'document-small']
        )
        assert await conn.fetchval(
            "SELECT metadata ? 'llm_dispatch' FROM marie_scheduler.llm_queue_fabric_config "
            "WHERE fabric_group_id='default'"
        ) is (not with_operator_pool)


async def test_schema_replay_preserves_an_installed_fabric_without_pools() -> None:
    async with owned_database() as (repo, conn, _config):
        assert (
            await conn.fetchval("SELECT count(*) FROM marie_scheduler.llm_queue_pool")
            == 4
        )
        assert not await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM marie_runtime.organization) "
            "OR EXISTS (SELECT 1 FROM marie_runtime.tenant)"
        )
        # Represent a completed older installation with the original empty FIFO seed.
        await conn.execute(
            "DELETE FROM marie_scheduler.llm_queue_pool WHERE fabric_group_id = 'default'"
        )
        await conn.execute(
            "UPDATE marie_scheduler.llm_queue_fabric_config SET policy = 'fifo', "
            "total_concurrent_dispatch = 0, metadata = '{}' WHERE fabric_group_id = 'default'"
        )
        await repo.create_tables()
        assert (
            await conn.fetchval("SELECT count(*) FROM marie_scheduler.llm_queue_pool")
            == 0
        )
        assert (
            await conn.fetchval(
                "SELECT total_concurrent_dispatch FROM marie_scheduler.llm_queue_fabric_config WHERE fabric_group_id = 'default'"
            )
            == 0
        )


async def test_interrupted_first_install_rolls_back_seed_and_retries(
    monkeypatch,
) -> None:
    async with owned_database(install_schema=False) as (repo, conn, _config):
        execute = conn.execute

        async def fail_version_write(query: str, *args: object) -> str:
            if query.startswith("INSERT INTO marie_scheduler.version"):
                raise RuntimeError("interrupted before installation commit")
            return await execute(query, *args)

        with monkeypatch.context() as patch:
            patch.setattr(conn, "execute", fail_version_write)
            with pytest.raises(
                RuntimeError, match="interrupted before installation commit"
            ):
                await repo.create_tables()
        assert not await repo.is_installed()
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.llm_queue_fabric_config"
            )
            == 0
        )
        assert (
            await conn.fetchval("SELECT count(*) FROM marie_scheduler.llm_queue_pool")
            == 0
        )

        await repo.create_tables()
        assert await repo.is_installed()
        assert (
            await conn.fetchval("SELECT count(*) FROM marie_scheduler.llm_queue_pool")
            == 4
        )


@pytest.mark.parametrize("legacy_partial", [False, True], ids=["fresh", "interrupted"])
async def test_first_schema_install_starts_the_documented_local_dispatch_policy(
    monkeypatch: pytest.MonkeyPatch,
    legacy_partial: bool,
) -> None:
    queue_url = os.getenv('MARIE_LLM_DISPATCH_FRESH_TEST_VALKEY_URL')
    if not queue_url:
        pytest.skip(
            'Requires a dedicated disposable Valkey instance for the default fabric'
        )
    monkeypatch.setenv('LLM_QUEUE_FABRIC_GROUP_ID', 'default')
    async with owned_database(install_schema=False) as (repo, conn, config):
        if legacy_partial:
            # These files had already committed when the older installer failed
            # to open its first-install seed. Its version table was still empty.
            for name in (
                "001_schema.sql",
                "003_version.sql",
                "066_llm_queue_scheduler.sql",
            ):
                await conn.execute(
                    create_sql_from_file("marie_scheduler", str(SCHEMA_DIR / name))
                )
            await conn.execute(
                LEGACY_DEFAULT_ROW.replace("{schema}", "marie_scheduler")
            )
        await repo.create_tables()
        repository = PostgresSchedulerConfigRepository(config)
        runtime = GatewayLlmDispatchRuntime(
            config={'llm_dispatch': {'policy_source': 'database'}},
            queue_config=LlmQueueRuntimeConfig(
                enabled=True, fabric_group_id='default', queue_url=queue_url
            ),
            scheduler_config_source=DatabaseSchedulerConfigSource(
                repository, 'default'
            ),
        )
        try:
            assert (
                await conn.fetchval(
                    'SELECT count(*) FROM marie_scheduler.llm_queue_policy_generation'
                )
                == 0
            )
            await runtime.start()
            policy = repository.load_runtime_dispatch_policy('default')
            assert policy['policy_generation'] == 1
            assert (policy['policy'], policy['total_concurrent_dispatch']) == ('drr', 4)
            (group,) = policy['endpoint_groups']
            (replica,) = group['replicas']
            assert group['group_id'] == 'primary' and group['revision'] == 'r1'
            assert replica['base_url'] == 'http://127.0.0.1:4010/v1'
            assert replica['allow_loopback'] and 'credential_env' not in replica
            admission = repository.load_active_admission_policy('default')
            for pages, expected in [
                (None, 'default'),
                (1, 'document-small'),
                (4, 'document-small'),
                (5, 'document-medium'),
                (16, 'document-medium'),
                (17, 'document-large'),
            ]:
                facts = (
                    {} if pages is None else {'document.effective_page_count': pages}
                )
                assert admission.match(facts).pool_id == expected

            pools = {'default', 'document-small', 'document-medium', 'document-large'}
            async with asyncio.timeout(5):
                while not all(
                    runtime._queue_client.resolve_route(pool) for pool in pools
                ):
                    await asyncio.sleep(0.02)
            assert runtime.health()['running']
            await runtime.stop()
            await runtime.start()
            assert (
                repository.load_runtime_dispatch_policy('default')['policy_generation']
                == 1
            )
        finally:
            await runtime.stop()
            repository.postgreSQL_pool.close()
