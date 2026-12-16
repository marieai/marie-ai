import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import psycopg
import pytest
from marie.excepts import RuntimeFailToStart
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.psql import PostgreSQLJobScheduler
from marie.scheduler.services.job_lease_reconciler import JobLeaseReconciler
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag

from marie.scheduler.repository import JobRepository, async_job_repository
from marie.scheduler.repository.plans import cancel_jobs
from marie.scheduler.services.dag_management_service import DAGManagementService


async def test_peer_lease_collapses_claims_and_allows_early_takeover() -> None:
    async with owned_database() as (repo, conn, _):
        _, (held, sibling) = await seed_dag(repo, conn, "extract", children=2)
        _, (other,) = await seed_dag(repo, conn, "classify")
        assert await repo.lease_jobs([held], "owner", 60, "extract") == {held}
        original = await conn.fetchrow(
            "SELECT start_after,lease_expires_at,lease_epoch FROM marie_scheduler.job WHERE id=%s",
            held,
        )
        peer = object.__new__(PostgreSQLJobScheduler)
        peer.repository = repo
        peer.lease_owner = "peer"
        peer.lease_ttl_seconds = 60
        peer.subscribed_queues = None
        peer._job_cache = {}
        peer.frontier = MemoryFrontier()
        peer.logger = Mock()
        peer.dag_service = Mock()
        peer.lease_reconciler = peer._build_lease_reconciler()
        now = 1000.0
        peer.frontier._now = lambda: now
        jobs = await repo.get_jobs_by_ids([held, sibling, other])
        await peer.frontier.add_dag(None, list(jobs.values()))

        claims = 0
        for _ in range(12):
            taken = await peer.frontier.take([held])
            if taken:
                claims += 1
                assert await peer._lease_jobs_db("extract", [held]) == set()
                await peer.lease_reconciler.reconcile_shortfall(taken, set())
        assert claims == 1
        assert {wi.id for wi in await peer.frontier.peek_ready(3)} == {sibling, other}
        assert (
            await conn.fetchrow(
                "SELECT start_after,lease_expires_at,lease_epoch FROM marie_scheduler.job WHERE id=%s",
                held,
            )
            == original
        )
        assert jobs[held].start_after == original[0]
        await repo.release_lease([held], "owner")
        now += 0.025
        await peer.frontier.reap_expired_soft_leases()
        assert await peer.frontier.take([held]) == [jobs[held]]
        assert await peer._lease_jobs_db("extract", [held]) == {held}


async def test_missing_job_releases_only_its_dags_leased_sibling() -> None:
    async with owned_database() as (seed, conn, config):
        queue = frozenset({"extract"})
        owner = "gateway-a"
        repo = JobRepository(config, pool=seed._pool, dag_owner=owner)
        evicted, (missing, sibling) = await seed_dag(seed, conn, "extract", children=2)
        retained, (other,) = await seed_dag(seed, conn, "extract")
        for dag_id in (evicted, retained):
            assert await repo.mark_dag_as_active(dag_id, subscribed_queues=queue)

        ids = [missing, sibling, other]
        cache = await repo.get_jobs_by_ids(ids)
        frontier = MemoryFrontier()
        await frontier.add_dag(None, list(cache.values()))
        selected = await frontier.take(ids)
        assert {wi.id for wi in selected} == set(ids)
        dag_service = DAGManagementService(
            repo,
            frontier,
            active_dags={},
            job_cache=cache,
            subscribed_queues=queue,
            owned_admission=True,
        )
        reconciler = JobLeaseReconciler(
            repository=repo,
            frontier=frontier,
            job_cache=cache,
            dag_service=dag_service,
            lease_owner=owner,
            notify=AsyncMock(return_value=True),
            logger=dag_service.logger,
        )

        await conn.execute("DELETE FROM marie_scheduler.job WHERE id=%s", missing)
        granted = await repo.lease_jobs(ids, owner, 60, "extract")
        assert granted == {sibling, other}
        assert await reconciler.reconcile_shortfall(selected, granted) == 1

        leases = await conn.fetch(
            "SELECT id::text, lease_owner FROM marie_scheduler.job"
        )
        assert dict(leases) == {sibling: None, other: owner}
        assert granted == {other}
        assert set(cache) == {other}
        assert set(repo.dag_epochs) == {retained}
        assert await frontier.get_jobs_by_dag_id(evicted) == []


@pytest.mark.parametrize("executor", [True, False], ids=["executor", "control_flow"])
@pytest.mark.parametrize(
    "conflict", ["cancel", "replace_owner", "expire_while_locked", "defer_while_locked"]
)
async def test_activation_rechecks_lease_after_waiting(
    executor: bool, conflict: str
) -> None:
    async with owned_database() as (repo, conn, config):
        _, jobs = await seed_dag(repo, conn, "extract")
        job_id = jobs[0]
        activating_pid = await conn.fetchval("SELECT pg_backend_pid()")
        async with await psycopg.AsyncConnection.connect(
            host=config["hostname"],
            port=config["port"],
            dbname=config["database"],
            user=config["username"],
            autocommit=True,
        ) as raw:
            blocker = AsyncPostgresConnection(raw)
            ttl = 2 if conflict == "expire_while_locked" else 60
            assert await repo.lease_jobs(jobs, "owner", ttl, "extract") == {job_id}
            completed_on = None
            async with asyncio.TaskGroup() as tasks:
                async with blocker.transaction():
                    if conflict == "cancel":
                        assert (
                            await blocker.fetchval(
                                cancel_jobs("marie_scheduler", "extract", jobs)
                            )
                            == 1
                        )
                        completed_on = await blocker.fetchval(
                            "SELECT completed_on FROM marie_scheduler.job WHERE id=%s",
                            job_id,
                        )
                        assert completed_on is not None
                    elif conflict == "replace_owner":
                        await blocker.execute(
                            "UPDATE marie_scheduler.job SET lease_owner='successor' WHERE id=%s",
                            job_id,
                        )
                    elif conflict == "defer_while_locked":
                        await blocker.execute(
                            """UPDATE marie_scheduler.job
                               SET start_after=clock_timestamp() + interval '1 minute'
                               WHERE id=%s""",
                            job_id,
                        )
                    else:
                        await blocker.execute(
                            "SELECT id FROM marie_scheduler.job WHERE id=%s FOR UPDATE",
                            job_id,
                        )
                    activation = tasks.create_task(
                        repo.activate_from_lease(
                            jobs,
                            "owner",
                            60,
                            "gateway",
                            run_attempt_ids=(
                                {job_id: str(uuid4())} if executor else None
                            ),
                        )
                    )
                    async with asyncio.timeout(5):
                        while not await blocker.fetchval(
                            "SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))",
                            activating_pid,
                        ):
                            await asyncio.sleep(0.01)
                    if conflict == "expire_while_locked":
                        await blocker.execute(
                            """SELECT pg_sleep(GREATEST(0, EXTRACT(EPOCH FROM
                                   lease_expires_at - clock_timestamp())))
                               FROM marie_scheduler.job WHERE id=%s""",
                            job_id,
                        )

            assert activation.result() == {}
            state = "cancelled" if conflict == "cancel" else "created"
            lease_owner = {
                "cancel": None,
                "replace_owner": "successor",
                "expire_while_locked": "owner",
                "defer_while_locked": "owner",
            }
            job = await conn.fetchrow(
                """SELECT state::text, completed_on, lease_owner, run_owner, run_attempt_id
                   FROM marie_scheduler.job WHERE id=%s""",
                job_id,
            )
            assert job == (state, completed_on, lease_owner[conflict], None, None)
            attempts = await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.job_attempt WHERE job_id=%s",
                job_id,
            )
            assert attempts == 0


@pytest.mark.parametrize("state", ["created", "retry"])
async def test_peer_cannot_claim_deferred_job_before_due(state: str) -> None:
    async with owned_database() as (repo, conn, _):
        _, jobs = await seed_dag(repo, conn, "extract", children=2)
        deferred, due = jobs
        await conn.execute(
            "UPDATE marie_scheduler.job SET state=%s WHERE id=%s", state, deferred
        )
        assert await repo.lease_jobs([deferred], "first", 60, "extract") == {deferred}
        assert await repo.defer_leased_job(
            job_id=deferred, owner="first", delay_seconds=60
        )

        assert await repo.lease_jobs(jobs, "peer", 60, "extract") == {due}
        row = await conn.fetchrow(
            """SELECT lease_owner, lease_expires_at, lease_epoch, start_after > clock_timestamp()
               FROM marie_scheduler.job WHERE id=%s""",
            deferred,
        )
        assert row == (None, None, 1, True)

        await conn.execute(
            "UPDATE marie_scheduler.job SET start_after=clock_timestamp() WHERE id=%s",
            deferred,
        )
        assert await repo.lease_jobs([deferred], "peer", 60, "extract") == {deferred}


@pytest.mark.parametrize("executor", [True, False], ids=["executor", "control_flow"])
async def test_activation_audits_only_eligible_jobs(executor: bool) -> None:
    async with owned_database() as (repo, conn, _):
        _, jobs = await seed_dag(repo, conn, "extract", children=5)
        created, retry, expired, foreign, terminal = jobs
        assert await repo.lease_jobs(jobs, "owner", 60, "extract") == set(jobs)
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='retry' WHERE id=%s", retry
        )
        await conn.execute(
            "UPDATE marie_scheduler.job SET lease_expires_at=clock_timestamp() WHERE id=%s",
            expired,
        )
        await conn.execute(
            "UPDATE marie_scheduler.job SET lease_owner='other' WHERE id=%s", foreign
        )
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", terminal
        )
        supplied = {job_id: str(uuid4()) for job_id in jobs} if executor else None
        activated = await repo.activate_from_lease(
            jobs, "owner", 60, "gateway", supplied
        )

        assert set(activated) == {created, retry}
        assert len({UUID(attempt) for attempt in activated.values()}) == 2
        if supplied is not None:
            assert activated == {job: supplied[job] for job in (created, retry)}
        audits = await conn.fetch(
            """SELECT job_id::text, run_attempt_id::text FROM marie_scheduler.job_attempt
               WHERE attempt_state='activated'"""
        )
        active = await conn.fetch(
            """SELECT id::text, run_attempt_id::text FROM marie_scheduler.job
               WHERE state='active' AND run_owner='owner'"""
        )
        assert dict(audits) == dict(active) == activated


async def test_fresh_database_installs_current_activation_signatures() -> None:
    async with owned_database() as (repo, conn, _):
        signatures = await conn.fetch(
            """SELECT oidvectortypes(proargtypes) FROM pg_proc
               WHERE pronamespace = 'marie_scheduler'::regnamespace
                 AND proname = 'activate_from_lease'"""
        )
        assert {row[0] for row in signatures} == {
            "uuid[], uuid[], text, interval, text",
            "uuid[], text, interval, text",
        }
        await repo.validate_durable_scheduler_schema()


async def test_fresh_install_records_only_current_schema_version() -> None:
    async with owned_database() as (repo, conn, config):
        index = await conn.fetchrow(
            "SELECT to_regclass('marie_scheduler.job_u_routing_pending_idx') IS NOT NULL"
        )
        assert index[0]
        versions = await conn.fetch("SELECT version FROM marie_scheduler.version")
        assert versions == [(async_job_repository.SCHEDULER_SCHEMA_VERSION,)]
        restarted = JobRepository(config=config, pool=repo._pool)
        assert await restarted.is_installed()


async def test_failed_fresh_install_leaves_no_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_sql = async_job_repository.create_sql_from_file

    def fail_last_migration(schema: str, path: str) -> str:
        if path.endswith("monitoring/throughput_analysis.sql"):
            return "SELECT 1 / 0"
        return load_sql(schema, path)

    monkeypatch.setattr(
        async_job_repository, "create_sql_from_file", fail_last_migration
    )
    async with owned_database(install_schema=False) as (repo, conn, _):
        with pytest.raises(RuntimeFailToStart, match="throughput_analysis.sql"):
            await repo.create_tables()
        assert await conn.fetch("SELECT version FROM marie_scheduler.version") == []
