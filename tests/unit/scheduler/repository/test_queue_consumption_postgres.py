import asyncio
from collections.abc import AsyncIterator
from uuid import uuid4

import psycopg
import pytest
import pytest_asyncio

from marie.query_planner.base import QueryPlan
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.repository.plans import mark_as_active_dags
from marie.scheduler.services.dag_management_service import DAGManagementService
from tests.integration.scheduler._queue_consumer_harness import (
    owned_database,
    production_database,
    seed_dag,
)


@pytest_asyncio.fixture
async def database() -> AsyncIterator[tuple]:
    async with owned_database() as value:
        yield value


async def test_gateway_requires_one_designated_default_organization(database) -> None:
    repo, conn, _ = database
    for name in ('first', 'second'):
        await conn.execute(
            'INSERT INTO marie_runtime.organization(name,slug,owner_id) VALUES(%s,%s,%s)',
            name, name, uuid4(),
        )
    with pytest.raises(ValueError, match='exactly one default organization'):
        await repo.get_default_job_organization()
    default = await conn.fetchval(
        "UPDATE marie_runtime.organization SET is_default=true WHERE slug='second' RETURNING id"
    )
    assert await repo.get_default_job_organization() == default
    await conn.execute("UPDATE marie_runtime.organization SET is_default=true WHERE slug='first'")
    with pytest.raises(ValueError, match='exactly one default organization'):
        await repo.get_default_job_organization()


@pytest.mark.parametrize("change", ["cancel", "reassign_queue", "reset"])
@pytest.mark.parametrize("autocommit", [False, True])
async def test_competing_admissions_write_once_and_recheck_after_blocking(
    change: str, autocommit: bool,
) -> None:
    async with production_database() as (repo, conn, _):
        if autocommit:
            await repo._pool.close()
            await repo.initialize()
        dag_id, _ = await seed_dag(repo, conn, "extract")
        await conn.execute(
            """
            CREATE TABLE public.activation_updates(id uuid);
            CREATE FUNCTION public.record_activation_update() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN INSERT INTO public.activation_updates VALUES (NEW.id); RETURN NULL; END $$;
            CREATE TRIGGER count_updates AFTER UPDATE ON marie_scheduler.dag
                FOR EACH ROW EXECUTE FUNCTION public.record_activation_update()
        """
        )
        scope = frozenset({"extract", "worker%'$2"})
        results = await asyncio.gather(
            *(
                repo.mark_dag_as_active(dag_id, subscribed_queues=scope)
                for _ in range(8)
            )
        )
        assert all(results)
        assert (
            await conn.fetchval("SELECT count(*) FROM public.activation_updates") == 1
        )
        assert not await repo.mark_dag_as_active(
            dag_id, subscribed_queues=frozenset({"other"})
        )
        assert await conn.fetchval(
            "SELECT started_on IS NOT NULL FROM marie_scheduler.dag WHERE id=%s", dag_id
        )
        # Keep one gateway's admission transaction open while a peer validates.
        query = mark_as_active_dags(
            "marie_scheduler", [dag_id], subscribed_queues=scope, confirm_started=True
        )
        async with conn.transaction():
            assert await conn.fetchval(query)
            async with repo._pool.acquire() as peer, peer.transaction():
                await peer.execute("SET LOCAL lock_timeout = '500ms'")
                assert await peer.fetchval(query)
        async with conn.transaction():
            if change == "cancel":
                await conn.execute(
                    "UPDATE marie_scheduler.dag SET state='cancelled' WHERE id=%s",
                    dag_id,
                )
            elif change == "reassign_queue":
                await conn.execute(
                    "UPDATE marie_scheduler.dag SET submission_name='other' WHERE id=%s",
                    dag_id,
                )
            else:
                await conn.execute(
                    "UPDATE marie_scheduler.dag SET state='created',started_on=NULL WHERE id=%s",
                    dag_id,
                )
            pending = [
                asyncio.create_task(repo.mark_dag_as_active(dag_id, subscribed_queues=scope))
                for _ in range(2)
            ]
            async with asyncio.timeout(5):
                while await repo._pool.fetchval(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() "
                    "AND wait_event_type='Lock'"
                ) != len(pending):
                    await asyncio.sleep(0.01)
        assert await asyncio.gather(*pending) == [change == "reset"] * len(pending)
        updates = await conn.fetchval("SELECT count(*) FROM public.activation_updates")
        assert updates == (3 if change == "reset" else 2)


async def test_nested_activation_preserves_callers_transaction(database) -> None:
    repo, conn, _ = database
    dag_id, _ = await seed_dag(repo, conn, "extract")
    assert conn.idle_autocommit
    async with conn.transaction():
        assert not conn.idle_autocommit
        assert not await repo.mark_dag_as_active(dag_id, subscribed_queues=frozenset({"other"}))
        assert await repo.mark_dag_as_active(dag_id, subscribed_queues=None)
        raise psycopg.Rollback()
    assert await conn.fetchval(
        "SELECT state::text FROM marie_scheduler.dag WHERE id=%s", dag_id
    ) == "created"


async def test_legacy_active_dag_repairs_timestamp_and_publishes_missing_started_event(
    database,
) -> None:
    repo, conn, _ = database
    dag_id, _ = await seed_dag(repo, conn, "extract")
    org = uuid4()
    await conn.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Lifecycle',%s,%s)",
        org,
        str(org),
        uuid4(),
    )
    await conn.execute(
        "UPDATE marie_scheduler.dag SET state='active',event_organization_id=%s WHERE id=%s",
        org,
        dag_id,
    )
    scope = frozenset({"extract"})
    assert await repo.mark_dag_as_active(dag_id, subscribed_queues=scope)
    original = await conn.fetchrow(
        "SELECT started_on,ctid::text FROM marie_scheduler.dag WHERE id=%s", dag_id
    )
    assert original[0] is not None
    repo.event_bus_enabled = True
    for _ in range(2):
        assert await repo.mark_dag_as_active(dag_id, subscribed_queues=scope)
    assert (
        await conn.fetchrow(
            "SELECT started_on,ctid::text FROM marie_scheduler.dag WHERE id=%s", dag_id
        )
        == original
    )
    assert (
        await conn.fetchval(
            "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE organization_id=%s AND ce_id=%s",
            org,
            dag_id + "/started",
        )
        == 1
    )
    await conn.execute(
        "UPDATE marie_scheduler.dag SET event_depth=1,state='created',started_on=NULL WHERE id=%s",
        dag_id,
    )
    with pytest.raises(
        psycopg.errors.UniqueViolation, match="Conflicting scheduler lifecycle"
    ):
        await repo.mark_dag_as_active(dag_id, subscribed_queues=scope)
    assert await conn.fetchrow(
        "SELECT state::text,started_on FROM marie_scheduler.dag WHERE id=%s", dag_id
    ) == ("created", None)


@pytest.mark.parametrize("final_state", ["completed", "failed"])
async def test_peer_resolution_observes_committed_child_state(final_state: str) -> None:
    async with production_database() as (repo, conn, _):
        dag_id, _ = await seed_dag(repo, conn, "extract")
        resolve = "SELECT marie_scheduler.resolve_dag_state(%s)"
        async with conn.transaction():
            await conn.execute(
                "SELECT id FROM marie_scheduler.dag WHERE id=%s FOR NO KEY UPDATE", dag_id
            )
            peer = asyncio.create_task(repo.resolve_dag_state(dag_id))
            async with asyncio.timeout(5):
                while not await repo._pool.fetchval(
                    "SELECT EXISTS (SELECT FROM pg_stat_activity WHERE datname=current_database() "
                    "AND wait_event_type='Lock' AND query LIKE '%resolve_dag_state%')"
                ):
                    await asyncio.sleep(0.01)
            await conn.execute(
                "UPDATE marie_scheduler.job SET state=%s WHERE dag_id=%s", final_state, dag_id
            )
            assert await conn.fetchval(resolve, dag_id) == final_state
            row_version = await conn.fetchval(
                "SELECT ctid::text FROM marie_scheduler.dag WHERE id=%s", dag_id
            )
        assert await peer == final_state
        assert await conn.fetchrow(
            "SELECT state, completed_on IS NOT NULL, ctid::text FROM marie_scheduler.dag WHERE id=%s",
            dag_id,
        ) == (final_state, True, row_version)
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='retry' WHERE dag_id=%s", dag_id
        )
        assert await repo.resolve_dag_state(dag_id) == "active"


@pytest.mark.parametrize("final_state", ["completed", "failed"])
async def test_terminal_dag_resolution_is_atomic_with_lifecycle_event(
    database, final_state: str
) -> None:
    repo, conn, _ = database
    dag_id, _ = await seed_dag(repo, conn, "extract")
    org = uuid4()
    await conn.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES(%s,'Lifecycle',%s,%s)",
        org,
        str(org),
        uuid4(),
    )
    await conn.execute(
        "UPDATE marie_scheduler.dag SET event_organization_id=%s WHERE id=%s",
        org,
        dag_id,
    )
    repo.event_bus_enabled = True
    assert await repo.resolve_dag_state(str(uuid4())) is None
    assert await repo.resolve_dag_state(dag_id) == "active"
    assert not await conn.fetchval(
        "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE organization_id=%s",
        org,
    )

    await conn.execute(
        "UPDATE marie_scheduler.job SET state=%s WHERE dag_id=%s", final_state, dag_id
    )
    for _ in range(2):
        assert await repo.resolve_dag_state(dag_id) == final_state
    assert (
        await conn.fetchval(
            "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE organization_id=%s AND ce_id=%s",
            org,
            f"{dag_id}/{final_state}",
        )
        == 1
    )

    await conn.execute(
        "UPDATE marie_scheduler.dag SET state='active', completed_on=NULL, event_depth=1 WHERE id=%s",
        dag_id,
    )
    with pytest.raises(
        psycopg.errors.UniqueViolation, match="Conflicting scheduler lifecycle"
    ):
        await repo.resolve_dag_state(dag_id)
    assert await conn.fetchrow(
        "SELECT state, completed_on FROM marie_scheduler.dag WHERE id=%s", dag_id
    ) == ("active", None)


async def test_unowned_activations_skip_lifecycle_publication(database) -> None:
    repo, conn, _ = database
    unowned, _ = await seed_dag(repo, conn, "extract")
    repo.event_bus_enabled = True
    scope = frozenset({"extract"})
    await conn.execute(
        """CREATE OR REPLACE FUNCTION marie_scheduler.event_bus_publish_dag_phase(p_dag uuid, phase text)
           RETURNS void LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'unexpected lifecycle publication'; END $$"""
    )
    assert await repo.mark_dag_as_active(unowned, subscribed_queues=scope)
    assert await repo.mark_dag_as_active(unowned, subscribed_queues=scope)


async def test_new_admission_uses_activation_guard_without_extra_identity_query(
    database, monkeypatch
) -> None:
    repo, conn, _ = database
    dag_id, _ = await seed_dag(repo, conn, "extract")
    plan = await repo.get_dag_by_id(dag_id)
    assert plan is not None
    identity_reads: list[str] = []
    original_identity = repo.get_dag_queue_identity

    async def read_identity(dag_id: str) -> tuple[str | None, bool] | None:
        identity_reads.append(dag_id)
        return await original_identity(dag_id)

    monkeypatch.setattr(repo, "get_dag_queue_identity", read_identity)
    service = DAGManagementService(
        repository=repo,
        frontier=MemoryFrontier(),
        active_dags={},
        subscribed_queues=frozenset({"extract"}),
    )

    assert await service.admit_dag(dag_id, plan, source="test")
    assert service.is_admitted(dag_id)
    assert (
        await conn.fetchval(
            "SELECT state::text FROM marie_scheduler.dag WHERE id=%s", dag_id
        )
        == "active"
    )
    assert identity_reads == []


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize(
    "queue,projection,mismatch,reason",
    [
        ("foreign", "same", False, "queue_not_subscribed"),
        ("extract", None, False, "invalid_queue_identity"),
        ("extract", "same", True, "invalid_queue_identity"),
    ],
)
async def test_admission_rejects_foreign_or_invalid_identity(
    database, resident, queue, projection, mismatch, reason
) -> None:
    repo, conn, _ = database
    dag_id, jobs = await seed_dag(repo, conn, queue, projection=projection, children=2)
    if mismatch:
        await conn.execute(
            "UPDATE marie_scheduler.job SET name='other',state='completed' WHERE id=%s",
            jobs[1],
        )
    plan = await repo.get_dag_by_id(dag_id)
    assert plan is not None
    service = DAGManagementService(
        repository=repo,
        frontier=MemoryFrontier(),
        active_dags={dag_id: plan} if resident else {},
        subscribed_queues=frozenset({"extract"}),
    )

    assert await service._admit_dag(dag_id, plan, source="test") == (False, reason)
    assert service.active_dags == {}
    assert not service.is_admitted(dag_id)
    assert (
        await conn.fetchval(
            "SELECT state::text FROM marie_scheduler.dag WHERE id=%s", dag_id
        )
        == "created"
    )
    assert await conn.fetchval("SELECT count(*) FROM marie_scheduler.job_attempt") == 0


async def test_hydrated_admission_batch_applies_scope_order_and_exclusions(
    database,
) -> None:
    repo, conn, _ = database
    await seed_dag(repo, conn, "foreign", priority=20)
    _, mixed_jobs = await seed_dag(repo, conn, "extract", children=2, priority=10)
    await conn.execute(
        "UPDATE marie_scheduler.job SET name='foreign', state='completed' WHERE id=%s",
        mixed_jobs[1],
    )
    high, high_jobs = await seed_dag(repo, conn, "extract", children=2, priority=5)
    low, low_jobs = await seed_dag(repo, conn, "extract", priority=2)
    kwargs = dict(
        subscribed_queues=frozenset({"extract"}), limit=2, sla_interval_seconds=900
    )

    batch = await repo.load_admission_batch(**kwargs)
    assert [dag_id for dag_id, _, _ in batch] == [high, low]
    assert [{node['id'] for node in jobs} for _, _, jobs in batch] == [
        set(high_jobs),
        set(low_jobs),
    ]
    assert all(plan['nodes'] for _, plan, _ in batch)
    assert [
        row[0]
        for row in await repo.load_admission_batch(**kwargs, excluded_dag_ids=[high])
    ] == [low]
    assert await repo.load_admission_batch(**kwargs, excluded_dag_ids=[high, low]) == []


async def test_hydrated_admission_prefers_claimable_jobs_within_ranked_batch(database) -> None:
    repo, conn, _ = database
    high, high_jobs = await seed_dag(repo, conn, "extract", priority=20, children=2)
    middle, middle_jobs = await seed_dag(repo, conn, "extract", priority=10)
    low, _ = await seed_dag(repo, conn, "extract", priority=1)
    options = dict(subscribed_queues=frozenset({"extract"}), limit=2, sla_interval_seconds=900)

    async def ranked() -> list[str]:
        return [row[0] for row in await repo.load_admission_batch(**options)]

    assert await repo.lease_jobs(high_jobs, "peer", 30, "extract") == set(high_jobs)
    assert await ranked() == [middle, high]
    assert await repo.lease_jobs(middle_jobs, "peer", 30, "extract") == set(middle_jobs)
    assert await ranked() == [high, middle]
    await conn.execute(
        "UPDATE marie_scheduler.job SET lease_expires_at=now()-interval '1 second' WHERE id=%s",
        high_jobs[0],
    )
    assert await ranked() == [high, middle]
    assert [row[0] for row in await repo.load_admission_batch(**options, excluded_dag_ids=[high])] == [low, middle]


async def test_foreign_backlog_filtered_before_limit(database) -> None:
    repo, conn, _ = database
    for _ in range(5):
        await seed_dag(repo, conn, "foreign", priority=100)
    allowed, _ = await seed_dag(repo, conn, "extract")
    rows = await repo.discover_admission_candidates(
        subscribed_queues=frozenset({"extract"}), limit=1, sla_interval_seconds=900
    )
    assert [row[0] for row in rows] == [allowed]
    assert (
        await repo.load_hydratable_jobs(
            [allowed], subscribed_queues=frozenset({"foreign"})
        )
        == []
    )
    assert await repo.load_dag_and_jobs(
        allowed, subscribed_queues=frozenset({"foreign"})
    ) == (None, [])
    assert not await repo.mark_dag_as_active(
        allowed, subscribed_queues=frozenset({"foreign"})
    )
    assert (
        await conn.fetchval(
            "SELECT state::text FROM marie_scheduler.dag WHERE id=%s", allowed
        )
        == "created"
    )
    assert await repo.mark_dag_as_active(
        allowed, subscribed_queues=frozenset({"extract"})
    )


@pytest.mark.parametrize(
    "projection,mismatch", [(None, False), ("", False), ("same", True)]
)
async def test_restricted_identity_includes_terminal_children(
    database, projection, mismatch
) -> None:
    repo, conn, _ = database
    dag_id, jobs = await seed_dag(
        repo, conn, "extract", projection=projection, children=2
    )
    if mismatch:
        await conn.execute(
            "UPDATE marie_scheduler.job SET name='other', state='completed' WHERE id=%s",
            jobs[1],
        )
    assert (
        await repo.discover_admission_candidates(
            subscribed_queues=frozenset({"extract"}), limit=10, sla_interval_seconds=900
        )
        == []
    )
    assert (
        await repo.load_hydratable_jobs(
            [dag_id], subscribed_queues=frozenset({"extract"})
        )
        == []
    )
    assert await repo.load_dag_and_jobs(
        dag_id, subscribed_queues=frozenset({"extract"})
    ) == (None, [])
    assert not await repo.mark_dag_as_active(
        dag_id, subscribed_queues=frozenset({"extract"})
    )
    identity = await repo.get_dag_queue_identity(dag_id)
    assert identity is not None and identity[1] is False
    assert [
        row[0]
        for row in await repo.discover_admission_candidates(
            subscribed_queues=None, limit=10, sla_interval_seconds=900
        )
    ] == [dag_id]
    assert (await repo.load_dag_and_jobs(dag_id, subscribed_queues=None))[0] is not None
    assert await repo.mark_dag_as_active(dag_id, subscribed_queues=None)


async def test_combined_scope_order_exclusions_and_new_queues(database) -> None:
    repo, conn, _ = database
    low, _ = await seed_dag(repo, conn, "extract", priority=1)
    high, _ = await seed_dag(repo, conn, "kb_indexing", priority=5)
    kwargs = dict(
        subscribed_queues=frozenset({"extract", "kb_indexing"}),
        limit=10,
        sla_interval_seconds=900,
    )
    assert [row[0] for row in await repo.discover_admission_candidates(**kwargs)] == [
        high,
        low,
    ]
    assert [
        row[0]
        for row in await repo.discover_admission_candidates(
            **kwargs, excluded_dag_ids=[high]
        )
    ] == [low]
    new, _ = await seed_dag(repo, conn, "new_queue", priority=10)
    assert [
        row[0]
        for row in await repo.discover_admission_candidates(
            subscribed_queues=None, limit=1, sla_interval_seconds=900
        )
    ] == [new]


@pytest.mark.parametrize("scope", [[], [None], [""], [["extract"]]])
async def test_malformed_sql_scope_fails_closed(database, scope) -> None:
    repo, conn, _ = database
    await seed_dag(repo, conn, "extract")
    assert (
        await conn.fetch(
            "SELECT * FROM marie_scheduler.admission_candidate_dags(%s::text[],10,900,ARRAY[]::uuid[])",
            scope,
        )
        == []
    )
    assert (
        await conn.fetch(
            "SELECT * FROM marie_scheduler.claim_expired_run_leases(%s::text[],10)",
            scope,
        )
        == []
    )


async def test_packaged_install_and_readiness_reject_retired_signatures(
    database, monkeypatch
) -> None:
    from pathlib import Path

    import marie.scheduler.repository.async_job_repository as module
    from marie.excepts import RuntimeFailToStart

    repo, conn, _ = database
    packaged = (
        Path(__file__).parents[4] / "deploy/helm/charts/marie/charts/server/files/psql"
    )
    monkeypatch.setattr(
        module,
        "_scheduler_sql_paths",
        lambda: (str(packaged), str(packaged / "schema")),
    )
    await repo.create_tables()
    await repo.validate_durable_scheduler_schema()
    assert await repo.is_installed()
    old_definition = (
        Path(__file__).parents[4]
        / "config/psql/schema/lease/010_claim_expired_run_leases.sql"
    ).read_text()
    await conn.execute(old_definition.replace("{schema}", "marie_scheduler"))
    with pytest.raises(RuntimeFailToStart, match="retired signature"):
        await repo.validate_durable_scheduler_schema()
    await repo.create_tables()
    await repo.validate_durable_scheduler_schema()


async def test_old_admission_signature_removed_on_replay(database) -> None:
    repo, conn, _ = database
    await repo.create_tables()
    assert (
        await conn.fetchval(
            "SELECT to_regprocedure('marie_scheduler.admission_candidate_dags(integer,integer,uuid[])')"
        )
        is None
    )
    assert (
        await conn.fetchval(
            "SELECT to_regprocedure('marie_scheduler.admission_candidate_dags(text[],integer,integer,uuid[])')"
        )
        is not None
    )


@pytest.mark.parametrize("mismatch", ["queue", "dag_id", "empty"])
async def test_create_dag_rejects_mixed_children_before_writing(
    database, mismatch
) -> None:
    repo, conn, _ = database
    source, ids = await seed_dag(repo, conn, "extract")
    node = await repo.get_job_by_id(ids[0])
    dag_id = str(uuid4())
    node = node.model_copy(update={"id": str(uuid4()), "dag_id": dag_id})
    root = node.model_copy()
    if mismatch == "queue":
        node.name = "other"
    if mismatch == "dag_id":
        node.dag_id = source
    with pytest.raises(ValueError):
        await repo.create_dag_with_jobs(
            dag_id, QueryPlan(nodes=[]), [] if mismatch == "empty" else [node], root
        )
    assert (
        await conn.fetchval(
            "SELECT count(*) FROM marie_scheduler.dag WHERE id=%s", dag_id
        )
        == 0
    )


async def test_create_job_rejects_parent_queue_mismatch(database) -> None:
    repo, conn, _ = database
    _, ids = await seed_dag(repo, conn, "extract")
    node = await repo.get_job_by_id(ids[0])
    await repo.create_queue("other")
    foreign = node.model_copy(update={"id": str(uuid4()), "name": "other"})
    assert await repo.create_job(foreign) is False
    assert (
        await conn.fetchval(
            "SELECT count(*) FROM marie_scheduler.job WHERE id=%s", foreign.id
        )
        == 0
    )
    valid = node.model_copy(update={"id": str(uuid4())})
    assert await repo.create_job(valid) is True


@pytest.mark.parametrize("exhausted", [False, True])
async def test_recovery_scope_preserves_foreign_attempts(database, exhausted) -> None:
    repo, conn, _ = database
    a, a_ids = await seed_dag(repo, conn, "extract")
    b, b_ids = await seed_dag(repo, conn, "kb_indexing")
    for queue, ids in [("extract", a_ids), ("kb_indexing", b_ids)]:
        assert await repo.lease_jobs(
            ids, owner="dead", ttl_seconds=10, job_name=queue
        ) == set(ids)
        assert set(await repo.activate_from_lease(ids, "dead", 10, "gateway")) == set(
            ids
        )
    await conn.execute(
        "UPDATE marie_scheduler.job SET run_lease_expires_at=now()-interval '1 minute', retry_limit=%s",
        0 if exhausted else 3,
    )
    recovered = await repo.recover_expired_run_leases(
        subscribed_queues=frozenset({"extract"}), limit=10
    )
    assert [item.id for item in recovered] == a_ids
    assert recovered[0].recovered_state == ("failed" if exhausted else "retry")
    assert (
        await conn.fetchval(
            "SELECT state::text FROM marie_scheduler.job WHERE id=%s", b_ids[0]
        )
        == "active"
    )
    assert (
        await conn.fetchval(
            "SELECT run_owner FROM marie_scheduler.job WHERE id=%s", b_ids[0]
        )
        == "dead"
    )
    assert [
        item.id
        for item in await repo.recover_expired_run_leases(subscribed_queues=None)
    ] == b_ids
