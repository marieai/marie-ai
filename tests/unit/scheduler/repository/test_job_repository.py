from __future__ import annotations

import json
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from marie.query_planner.base import Query, QueryPlan, QueryType
from marie.query_planner.guardrail import GuardrailQueryDefinition
from marie.scheduler.models import WorkInfo
from marie.scheduler.repository import JobRepository
from marie.scheduler.repository.async_job_repository import (
    SCHEDULER_SCHEMA_VERSION,
    _routing_digest,
)
from marie.scheduler.state import WorkState
from marie.serve.runtimes.gateway.marie.dispatch_policy import (
    build_policy_generation_snapshot,
)
from tests.unit.serve.runtimes.gateway.test_dispatch_policy import persisted


class FakeTransaction:
    def __init__(self) -> None:
        self.entered = False
        self.error: BaseException | None = None

    async def __aenter__(self) -> None:
        self.entered = True

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        self.error = exc
        return False


class FakeConnection:
    def __init__(
        self,
        *,
        fetch: list[Any] | None = None,
        fetchrow: list[Any] | None = None,
        fetchval: list[Any] | None = None,
        execute_errors: list[BaseException | None] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.fetch_results = deque(fetch or [])
        self.fetchrow_results = deque(fetchrow or [])
        self.fetchval_results = deque(fetchval or [])
        self.execute_errors = deque(execute_errors or [])
        self.error = error
        self.calls: list[tuple[str, str, tuple[Any, ...]]] = []
        self.transactions: list[FakeTransaction] = []

    def _raise_if_configured(self) -> None:
        if self.error is not None:
            raise self.error

    async def fetch(self, query: str, *args: Any) -> list[Any]:
        self.calls.append(("fetch", query, args))
        self._raise_if_configured()
        return self.fetch_results.popleft()

    async def fetchrow(self, query: str, *args: Any) -> Any:
        self.calls.append(("fetchrow", query, args))
        self._raise_if_configured()
        return self.fetchrow_results.popleft()

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.calls.append(("fetchval", query, args))
        self._raise_if_configured()
        return self.fetchval_results.popleft()

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append(("execute", query, args))
        self._raise_if_configured()
        if self.execute_errors:
            error = self.execute_errors.popleft()
            if error is not None:
                raise error
        return "UPDATE 1"

    async def executemany(self, query: str, args: Any) -> None:
        self.calls.append(("executemany", query, tuple(args)))
        self._raise_if_configured()

    def transaction(self) -> FakeTransaction:
        transaction = FakeTransaction()
        self.transactions.append(transaction)
        return transaction


class FakePool:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.acquire_error: BaseException | None = None
        self.closed = False
        self.autocommit: bool | None = None

    @asynccontextmanager
    async def acquire(self):
        if self.acquire_error is not None:
            raise self.acquire_error
        yield self.connection

    async def initialize(self, config, *, row_factory, autocommit=False) -> None:
        self.autocommit = autocommit

    async def close(self) -> None:
        self.closed = True


def build_repository(connection: FakeConnection) -> JobRepository:
    return JobRepository({}, pool=FakePool(connection))


@pytest.mark.asyncio
async def test_active_admission_policy_loads_logical_endpoint_group_binding():
    data = persisted()
    dispatch = data['metadata']['llm_dispatch']
    dispatch.pop('endpoints')
    dispatch['endpoint_groups'] = [
        {
            'group_id': 'document-llm',
            'revision': 'r1',
            'replicas': [
                {
                    'replica_id': 'replica-a',
                    'base_url': 'https://inference.example/v1',
                    'execution_limit': 4,
                }
            ],
        }
    ]
    lane = data['lanes'][0]['metadata']['llm_dispatch']
    lane['endpoint_group_id'] = 'document-llm'
    lane.pop('endpoint_id')
    snapshot, _ = build_policy_generation_snapshot('default', 1, data)
    digest = _routing_digest(snapshot)
    repository = build_repository(FakeConnection(fetchrow=[(1, digest, snapshot)]))

    policy = await repository.load_active_admission_policy('default')

    assert policy.endpoint_binding('default').endpoint_group_id == 'document-llm'
    assert policy.endpoint_binding('default').revision == 'r1'


@pytest.mark.asyncio
async def test_llm_routing_diagnostics_are_bounded_and_report_drain_references():
    connection = FakeConnection(
        fetchrow=[(4, 'a' * 64), (2, 9, 1)],
        fetch=[
            [
                ('document-small', 7, 4, 1, 2, 2),
                ('document-large', 3, 1, 1, 2, 2),
            ],
            [
                (
                    'job-1',
                    'work-1',
                    4,
                    'a' * 64,
                    'b' * 64,
                    4,
                    'document-small',
                    'primary',
                    'r1',
                    'page-count-v1',
                    'automatic',
                    None,
                    None,
                    'projected',
                ),
                (
                    'job-2',
                    'work-2',
                    4,
                    'a' * 64,
                    'c' * 64,
                    20,
                    'document-large',
                    'primary',
                    'r1',
                    'page-count-v1',
                    'operator-override',
                    'routing-admin',
                    'qualification',
                    'pending',
                ),
            ],
        ],
    )
    repository = build_repository(connection)

    result = await repository.read_llm_routing_diagnostics('default', limit=1)

    assert result['policy'] == {
        'desired_generation': 4,
        'desired_digest': 'a' * 64,
    }
    assert result['routing']['projection_pending_count'] == 2
    assert result['routing']['matched'] == {
        'automatic': 9,
        'operator_override': 1,
    }
    assert result['pools'] == [
        {
            'pool_id': 'document-small',
            'accepted': 7,
            'completed': 4,
            'projection_pending': 1,
            'drain_references': 2,
        }
    ]
    assert result['pool_count'] == 2
    assert result['pools_truncated'] is True
    assert result['recent_routes'][0]['rule_digest'] == 'b' * 64
    assert result['recent_routes_truncated'] is True


@pytest.mark.asyncio
async def test_llm_routing_reference_failure_is_not_reported_as_zero():
    repository = build_repository(FakeConnection(error=RuntimeError('database down')))

    with pytest.raises(RuntimeError, match='database down'):
        await repository.routing_resource_references(
            fabric_group_id='default',
            resource_type='pool',
            resource_id='document-small',
            revision=None,
            limit=25,
        )


def build_dag_job(dag_id: str, index: int) -> WorkInfo:
    now = datetime.now(timezone.utc)
    return WorkInfo(
        id=f"00000000-0000-0000-0001-{index:012d}",
        dag_id=dag_id,
        name="extract",
        priority=index,
        data={
            'metadata': {
                "on": "extract://processor",
                "planner": "test-planner",
                "ref_id": f"document-{index}",
            }
        },
        state=WorkState.CREATED,
        retry_limit=2,
        retry_delay=3,
        retry_backoff=True,
        start_after=now,
        expire_in_seconds=300,
        keep_until=now + timedelta(days=1),
        dependencies=[] if index == 1 else [f"node-{index - 1}"],
        job_level=index - 1,
    )


@pytest.mark.asyncio
async def test_repository_initializes_pool_in_autocommit_mode() -> None:
    pool = FakePool(FakeConnection())
    repository = JobRepository({}, pool=pool)

    await repository.initialize()

    assert pool.autocommit is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "idle,events,transactions",
    [(True, False, 0), (False, False, 2), (True, True, 0), (False, True, 2)],
)
async def test_activation_reuses_bound_sql_and_fences_lifecycle(
    idle: bool, events: bool, transactions: int
) -> None:
    connection = FakeConnection(fetchval=[True, True])
    connection.idle_autocommit = idle
    repository = build_repository(connection)
    repository.event_bus_enabled = events
    queues = ["inbound%'$1", "other"]
    ids = [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]
    for dag_id in ids:
        assert await repository.mark_dag_as_active(
            dag_id, subscribed_queues=frozenset(queues)
        )
    first, second = connection.calls
    assert first[1] == second[1]
    assert "FOR SHARE OF dag" in first[1]
    assert all(value not in first[1] for value in [*queues, *ids])
    assert [first[2], second[2]] == [(dag_id, queues) for dag_id in ids]
    assert len(connection.transactions) == transactions


@pytest.mark.asyncio
async def test_release_expired_leases_uses_bounded_batch() -> None:
    connection = FakeConnection(fetchval=[17])
    repository = build_repository(connection)

    released = await repository.release_expired_leases(limit=250)

    assert released == 17
    assert connection.calls == [
        (
            "fetchval",
            "SELECT marie_scheduler.release_expired_leases(%s)",
            (250,),
        )
    ]


@pytest.mark.asyncio
async def test_create_tables_includes_gateway_runtime_tables() -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables()

    schema_query = "\n".join(
        query for method, query, _args in connection.calls if method == "execute"
    )
    assert "create table if not exists marie_scheduler.sensor_tick" in schema_query
    assert (
        "CREATE TABLE IF NOT EXISTS marie_scheduler.llm_queue_fabric_config"
        in schema_query
    )
    assert "CREATE TABLE IF NOT EXISTS marie_scheduler.job_attempt" in schema_query
    assert "CONSTRAINT organization_nonzero_id CHECK" in schema_query
    assert "CREATE TABLE IF NOT EXISTS marie_runtime.federated_identity" in schema_query
    assert (
        "CREATE TABLE IF NOT EXISTS marie_scheduler.resource_workflow_binding"
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.admission_candidate_dags("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.purge_dags_older_than("
        in schema_query
    )
    assert "VALUES ('default', 'drr', 4," in schema_query
    assert f"VALUES ('{SCHEDULER_SCHEMA_VERSION}')" in schema_query
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.monitor_system_throughput("
        in schema_query
    )
    system_throughput = schema_query.split(
        "CREATE OR REPLACE FUNCTION marie_scheduler.monitor_system_throughput(", 1
    )[1].split("$function$;", 1)[0]
    assert "), bounds AS NOT MATERIALIZED (" in system_throughput
    assert "j.state::text" not in system_throughput
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.monitor_planner_throughput("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.monitor_task_throughput("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.get_operational_dag("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.list_operational_jobs("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.list_operational_attempts("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.list_operational_events("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.get_operational_flow("
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.get_operational_database_health()"
        in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION "
        "marie_scheduler.list_operational_execution_history(" in schema_query
    )
    assert "priority INTEGER NOT NULL DEFAULT 0" in schema_query
    assert "task_count INTEGER NOT NULL DEFAULT 0" in schema_query
    assert "backfill_dag_projection_on_job_insert" not in schema_query
    assert "CREATE INDEX IF NOT EXISTS dag_admission_order_idx" in schema_query
    assert "job_u_expired_acquisition_lease_idx" in schema_query
    assert "job_u_expired_run_lease_idx" in schema_query
    assert "PARTITION BY LIST (name)" not in schema_query
    assert "PRIMARY KEY (id)" in schema_query
    assert "UNIQUE (name, id)" in schema_query
    assert "FOR UPDATE OF j SKIP LOCKED" in schema_query
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.event_bus_archive(" in schema_query
    )
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.event_bus_publish(" in schema_query
    )
    # Scheduling runs against the pg_cron coordinator after schema provisioning.
    assert "cron.schedule_in_database(" not in schema_query
    assert "CREATE TABLE IF NOT EXISTS marie_scheduler.invoice_" not in schema_query
    assert (
        "CREATE OR REPLACE FUNCTION marie_scheduler.cancel_external_workflow"
        not in schema_query
    )
    assert "cron.schedule(" not in schema_query


@pytest.mark.asyncio
async def test_create_tables_bounds_each_operational_event_source() -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables()

    event_sql = next(
        query
        for method, query, _args in connection.calls
        if method == "execute"
        and "CREATE OR REPLACE FUNCTION marie_scheduler.list_operational_events("
        in query
    )
    normalized = " ".join(event_sql.split())
    filters = []
    for source in ("job", "dag", "activated", "terminal", "recovery"):
        page_query = normalized.split(f"SELECT * FROM {source}_events ", 1)[1]
        page_filter, page_order = page_query.split(
            "ORDER BY occurred_at DESC, event_id DESC ", 1
        )
        filters.append(page_filter)
        assert page_order.startswith("LIMIT LEAST(GREATEST(p_limit, 1), 100) + 1")
    assert len(set(filters)) == 1
    assert "(p_severity IS NULL OR severity = p_severity)" in filters[0]
    assert "(p_component IS NULL OR component = p_component)" in filters[0]
    assert "p_search IS NULL OR event_id ILIKE '%' || p_search || '%'" in filters[0]
    assert (
        "p_before_at IS NULL OR (occurred_at, event_id) < "
        "( p_before_at, COALESCE(p_before_id, repeat('~', 128)) )"
    ) in filters[0]
    assert normalized.count("AS NOT MATERIALIZED (") == 5
    assert normalized.count("LIMIT LEAST(GREATEST(p_limit, 1), 100) + 1") == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("schema", ["marie_scheduler", "scheduler_test"])
async def test_create_tables_installs_single_pass_task_throughput(schema: str) -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables(schema)

    schema_query = "\n".join(
        query for method, query, _args in connection.calls if method == "execute"
    )
    task_throughput = schema_query.split(
        f"CREATE OR REPLACE FUNCTION {schema}.monitor_task_throughput(", 1
    )[1].split("$function$;", 1)[0]
    assert "LANGUAGE plpgsql\nSTABLE\nPARALLEL SAFE" in task_throughput
    assert "p_lookback_hours integer DEFAULT 24" in task_throughput
    assert "p_planner_name text DEFAULT NULL" in task_throughput
    assert "), bounds AS NOT MATERIALIZED (" in task_throughput
    assert "RETURN QUERY EXECUTE $query$" in task_throughput
    assert "$query$ USING p_lookback_hours, p_planner_name;" in task_throughput
    assert "GREATEST(COALESCE($1, 24), 1)" in task_throughput
    assert "NULLIF(BTRIM($2), '') AS planner_name" in task_throughput
    assert "SET enable_parallel_append" not in task_throughput
    assert "SET work_mem" not in task_throughput
    assert task_throughput.count(f"FROM {schema}.job j") == 1
    assert "j.state AS terminal_state" in task_throughput
    assert "j.state::text" not in task_throughput
    assert "UNION ALL" not in task_throughput
    assert "GROUP BY GROUPING SETS (" in task_throughput
    assert (
        "WHEN GROUPING(t.bucket_start_utc) = 1 THEN 'window_total'" in task_throughput
    )
    assert "ELSE 'hour'" in task_throughput
    assert "GROUPING(t.bucket_start_utc) AS bucket_group" in task_throughput
    assert task_throughput.count("PERCENTILE_CONT(0.95) WITHIN GROUP") == 1
    assert "AND t.execution_seconds IS NOT NULL" in task_throughput
    assert "ROUND(AVG(t.execution_seconds) FILTER (" in task_throughput
    for state in ('completed', "failed", "expired", "cancelled", "skipped"):
        assert f"WHERE t.terminal_state = '{state}'" in task_throughput


@pytest.mark.asyncio
@pytest.mark.parametrize("schema", ["marie_scheduler", "scheduler_test"])
async def test_create_tables_installs_operational_attempt_event_indexes(
    schema: str,
) -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables(schema)

    schema_query = " ".join(
        " ".join(query.split())
        for method, query, _args in connection.calls
        if method == "execute"
    )
    for event in ("terminal", "recovery"):
        definition = (
            f"CREATE INDEX IF NOT EXISTS job_attempt_operational_{event}_idx "
            f"ON {schema}.job_attempt ({event}_at DESC, run_attempt_id DESC) "
            f"WHERE {event}_at IS NOT NULL;"
        )
        assert schema_query.count(definition) == 1

    assert (
        f"CREATE INDEX IF NOT EXISTS job_attempt_operational_facets_idx "
        f"ON {schema}.job_attempt (gateway_instance_id, executor);"
    ) in schema_query
    assert (
        schema_query.count(
            "CREATE INDEX IF NOT EXISTS job_attempt_operational_attention_idx"
        )
        == 1
    )


def test_unpartitioned_reconciliation_includes_operational_event_indexes() -> None:
    schema_dir = Path(__file__).resolve().parents[4] / "config/psql/schema"
    index_definitions = (
        (schema_dir / "076_operational_observability_indexes.sql")
        .read_text()
        .format(schema="marie_scheduler")
    )
    reconciliation = (
        schema_dir / "maitenance/apply_unpartitioned_scheduler_definitions.sql"
    ).read_text()

    assert index_definitions in reconciliation


def test_operational_attempt_paging_limits_ids_before_hydration() -> None:
    schema_dir = Path(__file__).resolve().parents[4] / "config/psql/schema"
    query = (schema_dir / "077_list_operational_attempts.sql").read_text()
    paging = query.split("), page_budget AS (", 1)[1].split("), other_page AS (", 1)[0]

    assert "GREATEST($2, 0)::BIGINT" in paging
    assert "GREATEST($2, 0) < (SELECT total_count FROM metadata)" in paging
    assert "SELECT *\n    FROM filtered" not in paging
    for page in ("rejected", "owner", "recovered", "long_running", "stale"):
        assert f"), {page}_page AS MATERIALIZED (" in paging
        assert f"(SELECT COUNT(*) FROM {page}_page)" in paging
    assert "(age_seconds > $9) IS NOT TRUE" in paging
    assert "(last_update_age_seconds > $10) IS NOT TRUE" in paging
    assert "WHERE $8 IS DISTINCT FROM 'attention'" in query
    assert "FROM page_ids\n    JOIN filtered USING (run_attempt_id)" in query
    assert "LANGUAGE plpgsql\nSTABLE\nPARALLEL SAFE" in query
    assert "RETURN QUERY EXECUTE $query$" in query
    assert (
        "$query$ USING\n"
        "        p_limit, p_offset, p_states, p_attention, p_gateway,\n"
        "        p_executor, p_search, p_sort, p_active_too_long_seconds, p_stale_update_seconds;"
    ) in query


def test_operational_attention_index_uses_only_static_categories() -> None:
    schema_dir = Path(__file__).resolve().parents[4] / "config/psql/schema"
    indexes = (schema_dir / "076_operational_observability_indexes.sql").read_text()
    attention = indexes.split(
        "CREATE INDEX IF NOT EXISTS job_attempt_operational_attention_idx", 1
    )[1].split(";", 1)[0]

    assert "NOW()" not in attention
    assert "EXTRACT" not in attention
    assert "WHEN terminal_at IS NULL AND recovery_at IS NULL THEN 3" in attention
    assert "updated_on DESC,\n        run_attempt_id DESC" in attention


@pytest.mark.asyncio
async def test_create_tables_installs_logical_queue_deletion() -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables()

    delete_queue_query = next(
        query
        for method, query, _args in connection.calls
        if method == "execute"
        and "CREATE OR REPLACE FUNCTION marie_scheduler.delete_queue" in query
    )
    delete_jobs = delete_queue_query.index("DELETE FROM marie_scheduler.job AS job")
    delete_registration = delete_queue_query.index(
        "DELETE FROM marie_scheduler.queue AS queue"
    )

    assert delete_jobs < delete_registration
    assert "DETACH PARTITION" not in delete_queue_query
    assert "DROP TABLE" not in delete_queue_query
    assert "CASCADE" not in delete_queue_query


@pytest.mark.asyncio
async def test_create_tables_commits_enum_before_dependent_seed() -> None:
    connection = FakeConnection(fetchval=[True, False, True, True])
    repository = build_repository(connection)

    await repository.create_tables()

    migration_queries = [
        query
        for method, query, _args in connection.calls
        if method == "execute" and not query.startswith("SET LOCAL")
    ]
    enum_index = next(
        index
        for index, query in enumerate(migration_queries)
        if "ADD VALUE IF NOT EXISTS 'data_sink'" in query
    )
    seed_index = next(
        index
        for index, query in enumerate(migration_queries)
        if "kb-document-sensor" in query
    )

    assert enum_index < seed_index
    assert "INSERT INTO marie_scheduler.version" in migration_queries[-1]
    assert "default_llm_dispatch.sql" in migration_queries[-2]
    # The seed and the current version share the final installation transaction.
    assert len(connection.transactions) == len(migration_queries) + 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tables", "current_version", "installed"),
    [
        (("version", "sensor_tick", "job_attempt", "llm_config"), True, True),
        (("version", "sensor_tick", "job_attempt", "llm_config"), False, False),
        (("version", "sensor_tick", None, "llm_config"), False, False),
        (("version", "sensor_tick", "job_attempt", None), False, False),
    ],
)
async def test_is_installed_requires_runtime_tables(
    tables: tuple[str | None, ...], current_version: bool, installed: bool
) -> None:
    connection = FakeConnection(fetchrow=[tables], fetchval=[current_version])
    repository = build_repository(connection)

    assert await repository.is_installed() is installed


@pytest.mark.asyncio
async def test_delete_job_uses_async_connection() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetchrow=[(job_id,)])
    repository = build_repository(connection)

    assert await repository.delete_job(job_id) is True
    assert connection.calls[0][0] == "fetchrow"


@pytest.mark.asyncio
async def test_create_job_uses_shared_batch_statement() -> None:
    dag_id = "00000000-0000-0000-0000-000000000099"
    job = build_dag_job(dag_id, 1)
    connection = FakeConnection(fetchrow=[(job.id,)])
    repository = build_repository(connection)

    assert await repository.create_job(job) is True

    method, query, params = connection.calls[0]
    assert method == "fetchrow"
    assert "jsonb_to_recordset(%s::jsonb)" in query
    assert params[0].obj == [{**job.model_dump(mode="json"), "organization_id": None}]


@pytest.mark.asyncio
async def test_bulk_cancel_groups_jobs_by_queue_in_one_transaction() -> None:
    first = "00000000-0000-0000-0000-000000000001"
    second = "00000000-0000-0000-0000-000000000002"
    connection = FakeConnection(
        fetch=[[("extract", [first]), ('parse', [second])]],
        fetchval=[1, 1],
    )
    repository = build_repository(connection)

    cancelled = await repository.cancel_jobs([first, second])

    assert cancelled == 2
    assert connection.transactions[0].error is None
    assert [call[0] for call in connection.calls] == [
        "fetch",
        "fetchval",
        "fetchval",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("node_count", [1, 25])
async def test_create_dag_with_jobs_uses_bounded_batch_statements(
    node_count: int,
) -> None:
    dag_id = "00000000-0000-0000-0000-000000000099"
    jobs = [build_dag_job(dag_id, index + 1) for index in range(node_count)]
    jobs[0].data['metadata'].update(
        {
            "project_id": "project-1",
            "ref_type": "document",
        }
    )
    jobs[0].policy = "REJECT_DUPLICATE"
    jobs[0].data['submission_trace_context'] = {
        'traceparent': '00-00000000000000000000000000000001-0000000000000002-01',
        'tracestate': 'vendor=value',
    }
    connection = FakeConnection(fetchrow=[(dag_id,)])
    repository = build_repository(connection)

    result = await repository.create_dag_with_jobs(
        dag_id,
        QueryPlan(nodes=[]),
        jobs,
        jobs[0],
    )

    assert result == (True, dag_id)
    assert [call[0] for call in connection.calls] == [
        "fetchrow",
        "execute",
        "execute",
    ]
    assert connection.transactions[0].error is None

    _, dag_query, dag_params = connection.calls[0]
    persisted_jobs = connection.calls[1][2][0].obj
    assert persisted_jobs[0]['data']['submission_trace_context'] == {
        'traceparent': '00-00000000000000000000000000000001-0000000000000002-01',
        'tracestate': 'vendor=value',
    }
    assert "%s::uuid" in dag_query
    assert "priority" in dag_query
    assert "submission_name" in dag_query
    assert dag_params[0] == dag_id
    assert dag_params[1] == f"{dag_id}_dag"
    assert dag_params[2].obj == QueryPlan(nodes=[]).model_dump()
    assert dag_params[5] == "test-planner"
    assert dag_params[6:] == (
        jobs[0].priority,
        jobs[0].name,
        "project-1",
        "document",
        "document-1",
        "REJECT_DUPLICATE",
        node_count,
        None,
        0,
    )

    _, job_query, job_params = connection.calls[1]
    job_batch = job_params[0].obj
    assert "jsonb_to_recordset(%s::jsonb)" in job_query
    assert "JOIN marie_scheduler.queue queue ON job.name = queue.name" in job_query
    assert "make_interval(secs => job.expire_in_seconds)" in job_query
    assert "COALESCE(job.retry_limit, queue.retry_limit, 2)" in job_query
    assert "COALESCE(job.dependencies, '[]'::jsonb)" in job_query
    assert "ON CONFLICT DO NOTHING" in job_query
    assert len(job_batch) == node_count
    assert [row["id"] for row in job_batch] == [job.id for job in jobs]
    assert job_batch[-1]["dependencies"] == jobs[-1].dependencies

    _, search_query, search_params = connection.calls[2]
    search_batch = search_params[0].obj
    assert "jsonb_to_recordset(%s::jsonb)" in search_query
    assert "ON CONFLICT (queue_name, job_id) DO UPDATE" in search_query
    assert len(search_batch) == node_count
    assert [row["job_id"] for row in search_batch] == [job.id for job in jobs]
    assert search_batch[-1]["ref_id"] == f"document-{node_count}"


@pytest.mark.asyncio
async def test_create_dag_persists_guardrail_citation_as_json() -> None:
    dag_id = "00000000-0000-4000-8000-000000000099"
    job = build_dag_job(dag_id, 1)
    reference = {
        "tenantId": dag_id,
        "indexId": dag_id,
        "citation": {
            "sourceId": "manual",
            "itemId": "quality",
            "sectionId": "1" * 64,
            "indexedDagId": dag_id,
            "sourceDigest": "2" * 64,
        },
    }
    node = Query(
        task_id=job.id,
        query_str="check quality",
        node_type=QueryType.GUARDRAIL,
        definition=GuardrailQueryDefinition(procedure_reference=reference),
    )
    connection = FakeConnection(fetchrow=[(dag_id,)])
    repository = build_repository(connection)
    await repository.create_dag_with_jobs(dag_id, QueryPlan(nodes=[node]), [job], job)

    stored = json.loads(json.dumps(connection.calls[0][2][2].obj))
    assert stored["nodes"][0]["definition"]["procedure_reference"] == reference


@pytest.mark.asyncio
async def test_create_dag_with_jobs_stops_when_dag_conflicts() -> None:
    dag_id = "00000000-0000-0000-0000-000000000099"
    job = build_dag_job(dag_id, 1)
    connection = FakeConnection(fetchrow=[None])
    repository = build_repository(connection)

    result = await repository.create_dag_with_jobs(
        dag_id,
        QueryPlan(nodes=[]),
        [job],
        job,
    )

    assert result == (False, None)
    assert [call[0] for call in connection.calls] == ["fetchrow"]
    assert connection.transactions[0].error is None


@pytest.mark.asyncio
async def test_create_dag_with_jobs_rolls_back_batch_failure() -> None:
    dag_id = "00000000-0000-0000-0000-000000000099"
    jobs = [build_dag_job(dag_id, 1), build_dag_job(dag_id, 2)]
    connection = FakeConnection(
        fetchrow=[(dag_id,)],
        execute_errors=[None, RuntimeError("search batch failed")],
    )
    repository = build_repository(connection)

    with pytest.raises(RuntimeError, match="search batch failed"):
        await repository.create_dag_with_jobs(
            dag_id,
            QueryPlan(nodes=[]),
            jobs,
            jobs[0],
        )

    assert [call[0] for call in connection.calls] == [
        "fetchrow",
        "execute",
        "execute",
    ]
    assert isinstance(connection.transactions[0].error, RuntimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("events_enabled", [False, True])
async def test_dag_resolution_uses_one_autocommit_statement(
    events_enabled: bool,
) -> None:
    dag_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetchval=["completed"])
    repository = build_repository(connection)
    repository.event_bus_enabled = events_enabled

    assert await repository.resolve_dag_state(dag_id) == "completed"
    assert not connection.transactions
    [(_, statement, args)] = connection.calls
    assert statement.count(".resolve_dag_state(") == 1
    assert ("event_bus_publish_dag_phase" in statement) == events_enabled
    assert set(args) == {dag_id}


@pytest.mark.asyncio
async def test_resolve_dag_state_raises_on_db_error() -> None:
    repository = build_repository(FakeConnection(error=RuntimeError("db busy")))

    with pytest.raises(RuntimeError, match="db busy"):
        await repository.resolve_dag_state("00000000-0000-0000-0000-000000000001")


@pytest.mark.asyncio
async def test_terminal_database_operations_trace_component_timings(
    monkeypatch,
) -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    dag_id = "00000000-0000-0000-0000-000000000010"
    attempt_id = "00000000-0000-0000-0000-00000000000a"
    connection = FakeConnection(
        fetchrow=[(attempt_id,)],
        fetchval=[1, "active"],
    )
    repository = build_repository(connection)
    trace = MagicMock()
    monkeypatch.setattr(
        "marie.scheduler.repository.async_job_repository.scheduler_trace",
        trace,
    )

    assert (
        await repository.complete_job(
            job_id,
            "extract",
            run_owner="worker-1",
            run_attempt_id=attempt_id,
        )
        == 1
    )
    await repository.record_job_attempt_terminal(
        job_id=job_id,
        job_name="extract",
        dag_id=dag_id,
        run_owner="worker-1",
        run_attempt_id=attempt_id,
        scheduler_lease_owner="scheduler-1",
        gateway_instance_id="gateway-1",
        terminal_status="SUCCEEDED",
        terminal_work_state='completed',
        source="job_event",
        accepted=True,
    )
    assert await repository.resolve_dag_state(dag_id) == "active"

    events = [call.kwargs for call in trace.call_args_list]
    assert [event["operation"] for event in events] == [
        "job_complete",
        "attempt_terminal_audit",
        "dag_resolve",
    ]
    for event in events:
        assert event["pool_wait_ms"] >= 0
        assert event["sql_ms"] >= 0
        assert event["total_ms"] >= event["sql_ms"]
    assert events[0]["autocommit"] is True
    assert events[0]["commit_ms"] is None
    assert events[1]["autocommit"] is False
    assert events[1]["commit_ms"] >= 0
    assert events[1]["updated_existing"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_status", "final_state", "expected_sql"),
    [
        ("SUCCEEDED", WorkState.COMPLETED.value, "output = CASE WHEN job.sandbox IS NULL"),
        ("FAILED", WorkState.RETRY.value, "dead_lettered AS"),
        ("STOPPED", WorkState.CANCELLED.value, "run_attempt_id = NULL"),
    ],
)
async def test_terminal_transition_updates_job_and_attempt_in_one_statement(
    monkeypatch,
    terminal_status: str,
    final_state: str,
    expected_sql: str,
) -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    dag_id = "00000000-0000-0000-0000-000000000010"
    attempt_id = "00000000-0000-0000-0000-00000000000a"
    connection = FakeConnection(fetchrow=[(True, final_state)])
    repository = build_repository(connection)
    trace = MagicMock()
    monkeypatch.setattr(
        "marie.scheduler.repository.async_job_repository.scheduler_trace",
        trace,
    )

    result = await repository.transition_job_attempt_terminal(
        job_id=job_id,
        queue_name="extract",
        dag_id=dag_id,
        run_owner="worker-1",
        run_attempt_id=attempt_id,
        scheduler_lease_owner="scheduler-1",
        gateway_instance_id="gateway-1",
        terminal_status=terminal_status,
        source="job_event",
        output_metadata={"result": "test"},
    )

    assert result == (True, final_state)
    assert len(connection.calls) == 1
    method, query, params = connection.calls[-1]
    assert method == "fetchrow"
    assert "UPDATE marie_scheduler.job AS job" in query
    assert "INSERT INTO marie_scheduler.job_attempt AS existing" in query
    assert "ON CONFLICT (run_attempt_id) DO UPDATE" in query
    assert expected_sql in query
    assert query.count("%s") == len(params)
    assert not connection.transactions

    event = trace.call_args.kwargs
    assert event["operation"] == "job_terminal_transition"
    assert event["terminal_status"] == terminal_status
    assert event['accepted'] is True
    assert event["final_state"] == final_state
    assert event["autocommit"] is True
    assert event["commit_ms"] is None


@pytest.mark.asyncio
async def test_stale_terminal_transition_records_rejected_attempt_atomically() -> None:
    connection = FakeConnection(fetchrow=[(False, None)])
    repository = build_repository(connection)

    result = await repository.transition_job_attempt_terminal(
        job_id="00000000-0000-0000-0000-000000000001",
        queue_name="extract",
        dag_id="00000000-0000-0000-0000-000000000010",
        run_owner="old-worker",
        run_attempt_id="00000000-0000-0000-0000-00000000000a",
        scheduler_lease_owner="scheduler-1",
        gateway_instance_id="gateway-1",
        terminal_status="SUCCEEDED",
        source="job_event",
    )

    assert result == (False, None)
    _, query, _ = connection.calls[0]
    assert "ELSE 'terminal_rejected'" in query
    assert "ELSE 'db_update_zero_rows'" in query
    assert connection.transactions == []


@pytest.mark.asyncio
async def test_get_active_dag_ids_raises_on_db_error() -> None:
    repository = build_repository(FakeConnection(error=RuntimeError("db busy")))

    with pytest.raises(RuntimeError, match="db busy"):
        await repository.get_active_dag_ids(["00000000-0000-0000-0000-000000000001"])


@pytest.mark.asyncio
async def test_load_hydratable_jobs_uses_database_function_contract() -> None:
    dag_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetch=[[]])
    repository = build_repository(connection)

    assert await repository.load_hydratable_jobs([dag_id], subscribed_queues=None) == []

    _, query, params = connection.calls[0]
    assert "FROM marie_scheduler.hydrate_frontier_jobs(%s::uuid[])" in query
    assert "JOIN marie_scheduler.dag" not in query
    assert "NOT EXISTS" not in query
    assert params == ([dag_id],)


@pytest.mark.asyncio
async def test_load_admission_batch_uses_one_database_read() -> None:
    connection = FakeConnection(
        fetch=[
            [
                ("second", {"nodes": []}, 2, None),
                ("first", None, None, {"id": "job"}),
                ("first", {"nodes": []}, 1, None),
            ]
        ]
    )
    repository = build_repository(connection)
    batch = await repository.load_admission_batch(
        subscribed_queues=frozenset({"extract"}),
        limit=4,
        sla_interval_seconds=900,
        excluded_dag_ids=["excluded"],
    )
    assert batch == [
        ("first", {"nodes": []}, [{"id": "job"}]),
        ("second", {"nodes": []}, []),
    ]
    [(_, query, params)] = connection.calls
    assert "admission_candidate_dags(" in query and "hydrate_frontier_jobs(" in query
    assert params == (["extract"], 4, 900, ["excluded"])


@pytest.mark.asyncio
async def test_discover_admission_candidates_uses_database_function_contract() -> None:
    excluded = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetch=[[]])
    repository = build_repository(connection)

    assert (
        await repository.discover_admission_candidates(
            limit=25,
            sla_interval_seconds=900,
            excluded_dag_ids=[excluded],
            subscribed_queues=None,
        )
        == []
    )

    _, query, params = connection.calls[0]
    assert "FROM marie_scheduler.admission_candidate_dags(" in query
    assert "JOIN marie_scheduler.dag" not in query
    assert "WITH ORDINALITY" in query
    assert "ORDER BY candidate.admission_rank" in query
    assert "priority" not in query
    assert "soft_sla" not in query
    assert "hard_sla" not in query
    assert params == (None, 25, 900, [excluded])


@pytest.mark.asyncio
async def test_load_dag_and_jobs_uses_database_function_contract() -> None:
    dag_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetchrow=[None])
    repository = build_repository(connection)

    assert await repository.load_dag_and_jobs(dag_id, subscribed_queues=None) == (
        None,
        [],
    )

    _, query, params = connection.calls[0]
    assert "FROM marie_scheduler.hydrate_frontier_dags()" in query
    assert "NOT EXISTS" not in query
    assert params == (dag_id,)


@pytest.mark.asyncio
async def test_dag_activation_diagnostic_includes_root_failure() -> None:
    dag_id = "00000000-0000-0000-0000-000000000001"
    job_id = "00000000-0000-0000-0000-000000000002"
    attempt_id = "00000000-0000-0000-0000-000000000003"
    now = datetime.now(timezone.utc)
    connection = FakeConnection(
        fetchrow=[("failed", now, now, 4, 2, 0)],
        fetch=[
            [('completed', 1), ("created", 2), ("failed", 1)],
            [
                (
                    job_id,
                    "extract",
                    "failed",
                    2,
                    2,
                    now,
                    {"error_message": "processor crashed"},
                    attempt_id,
                    "failed",
                    "job_event",
                    "failed",
                    None,
                    "gateway-1",
                    "extractor",
                    "gateway-1",
                    None,
                )
            ],
            [
                (
                    job_id,
                    "extract",
                    "failed",
                    2,
                    2,
                    now,
                    {"error_message": "processor crashed"},
                    attempt_id,
                    now,
                )
            ],
            [("failed", now), ("active", now)],
        ],
    )
    repository = build_repository(connection)

    diagnostic = await repository.diagnose_dag_activation_failure(dag_id)

    assert diagnostic["reason"] == "dag_state_not_activatable"
    assert diagnostic["job_states"] == {
        'completed': 1,
        "created": 2,
        "failed": 1,
    }
    assert diagnostic["blocking_jobs"] == [
        {
            "job_id": job_id,
            "queue": "extract",
            "state": "failed",
            "retry_count": 2,
            "retry_limit": 2,
            "completed_on": now,
            "output": {"error_message": "processor crashed"},
            "run_attempt_id": attempt_id,
            "attempt_state": "failed",
            "terminal_source": "job_event",
            "terminal_work_state": "failed",
            "recovery_reason": None,
            "gateway_instance_id": "gateway-1",
            "executor": "extractor",
            "terminal_gateway_instance_id": "gateway-1",
            "terminal_reject_reason": None,
        }
    ]
    assert diagnostic["historical_blocking_jobs"] == [
        {
            "job_id": job_id,
            "queue": "extract",
            "state": "failed",
            "retry_count": 2,
            "retry_limit": 2,
            "completed_on": now,
            "output": {"error_message": "processor crashed"},
            "run_attempt_id": attempt_id,
            "changed_on": now,
        }
    ]
    assert diagnostic["dag_state_history"][0]["state"] == "failed"


@pytest.mark.asyncio
async def test_activate_from_lease_returns_attempts_in_one_database_call() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    attempt_id = "00000000-0000-0000-0000-000000000003"
    connection = FakeConnection(fetch=[[(job_id, attempt_id)]])
    repository = build_repository(connection)

    attempts = await repository.activate_from_lease(
        [job_id],
        "owner",
        60,
        gateway_instance_id="gateway-1",
        run_attempt_ids={job_id: attempt_id},
    )

    assert attempts == {job_id: attempt_id}
    assert len(connection.calls) == 1
    method, query, params = connection.calls[0]
    assert method == "fetch"
    assert "SELECT job_id, run_attempt_id" in query
    assert "%s::uuid[], %s::uuid[]" in query
    assert params == (
        [job_id],
        [attempt_id],
        "owner",
        "60 seconds",
        "gateway-1",
    )


@pytest.mark.asyncio
async def test_activate_from_lease_returns_empty_mapping() -> None:
    connection = FakeConnection(fetch=[[]])
    repository = build_repository(connection)

    assert (
        await repository.activate_from_lease(
            ["00000000-0000-0000-0000-000000000001"], "owner", 60
        )
        == {}
    )
    assert len(connection.calls) == 1


@pytest.mark.asyncio
async def test_complete_job_attempts_fences_batch_by_attempt() -> None:
    first_job = "00000000-0000-0000-0000-000000000001"
    second_job = "00000000-0000-0000-0000-000000000002"
    first_attempt = "00000000-0000-0000-0000-000000000011"
    second_attempt = "00000000-0000-0000-0000-000000000012"
    connection = FakeConnection(fetch=[[(first_job,), (second_job,)]])
    repository = build_repository(connection)

    completed = await repository.complete_job_attempts(
        {
            first_job: ("extract", first_attempt),
            second_job: ("classify", second_attempt),
        },
        run_owner="scheduler-1",
    )

    assert completed == {first_job, second_job}
    assert len(connection.calls) == 1
    method, query, params = connection.calls[0]
    assert method == "fetch"
    assert "FROM unnest(%s::uuid[], %s::text[], %s::uuid[])" in query
    assert "job.run_attempt_id = requested.run_attempt_id" in query
    assert params[:4] == (
        [first_job, second_job],
        ["extract", "classify"],
        [first_attempt, second_attempt],
        WorkState.COMPLETED.value,
    )
    assert params[5:] == (WorkState.ACTIVE.value, "scheduler-1")


def test_activate_from_lease_sql_owns_attempt_audit_atomically() -> None:
    project_root = Path(__file__).parents[4]
    sql = (
        project_root / "config/psql/schema/lease/002_activate_from_lease.sql"
    ).read_text()
    _, core, table_wrapper = sql.split(
        "CREATE OR REPLACE FUNCTION {schema}.activate_from_lease("
    )
    assert "_run_attempt_ids     uuid[]" in core
    assert "_gateway_instance_id text" in core
    assert "RETURNS TABLE(job_id uuid, run_attempt_id uuid)" in core
    assert "UPDATE {schema}.job" in core
    assert "run_attempt_id        = locked.run_attempt_id" in core
    assert "INSERT INTO {schema}.job_attempt" in core
    assert "split_part(j.data #>> '{metadata,on}', '://', 1)" in core
    assert "executor = COALESCE(EXCLUDED.executor, existing.executor)" in core
    assert "FROM activated" in core
    assert "JOIN audited" in core
    assert "gen_random_uuid()" in table_wrapper
    assert "FROM {schema}.activate_from_lease(" in table_wrapper


def test_run_lease_renewal_and_recovery_share_attempt_fence() -> None:
    project_root = Path(__file__).parents[4]
    extension_sql = (
        project_root / "config/psql/schema/lease/003_extend_run_lease.sql"
    ).read_text()
    recovery_sql = (
        project_root / "config/psql/schema/lease/019_queue_scoped_run_recovery.sql"
    ).read_text()

    assert "j.state = 'active'" in extension_sql
    assert "j.run_owner = _run_owner" in extension_sql
    assert "j.run_attempt_id = _run_attempt_id" in extension_sql
    assert "j.run_lease_expires_at <= now()" in recovery_sql
    assert "FOR UPDATE OF j SKIP LOCKED" in recovery_sql


@pytest.mark.asyncio
async def test_schema_validation_requires_atomic_activation_contract() -> None:
    connection = FakeConnection(
        fetchval=[
            *([True] * 23),
            (
                "run_attempt_id lease_owner = _run_owner INSERT INTO "
                "marie_scheduler.job_attempt _gateway_instance_id "
                "_run_attempt_ids continuation_pending FOR NO KEY UPDATE OF j "
                "LEAST(j.lease_expires_at, locked.lease_expires_at) > clock_timestamp()"
            ),
            "_run_attempt_id",
        ],
        fetch=[[]],
    )
    repository = build_repository(connection)

    await repository.validate_durable_scheduler_schema()

    assert "marie_runtime.agent_thread" in connection.calls[0][1]
    assert "marie_runtime.agent_message" in connection.calls[0][1]
    assert "sandbox" in connection.calls[0][1]
    assert "organization_id" in connection.calls[0][1]
    assert "organization_id" in connection.calls[2][1]
    validation_calls = connection.calls[5:]

    _, projection_query, projection_params = validation_calls[3]
    assert "SELECT COUNT(*) = 14" in projection_query
    assert projection_params[0] == "marie_scheduler"

    _, function_query, function_params = validation_calls[4]
    assert "to_regprocedure" in function_query
    assert function_params == (
        "marie_scheduler.admission_candidate_dags(text[],integer,integer,uuid[])",
    )

    throughput_functions = [call[2][0] for call in validation_calls[8:11]]
    assert throughput_functions == [
        "marie_scheduler.monitor_system_throughput(integer,text)",
        "marie_scheduler.monitor_planner_throughput(integer,text)",
        "marie_scheduler.monitor_task_throughput(integer,text)",
    ]

    _, operational_query, operational_params = validation_calls[11]
    assert "to_regprocedure" in operational_query
    assert operational_params == (
        "marie_scheduler.get_operational_dag(uuid,integer,integer,integer)",
    )

    _, jobs_query, jobs_params = validation_calls[12]
    assert "to_regprocedure" in jobs_query
    assert jobs_params == (
        "marie_scheduler.list_operational_jobs(integer,integer,text[],text,"
        "text,text,text,uuid,integer,integer,integer)",
    )

    assert validation_calls[13][2] == (
        "marie_scheduler.list_operational_attempts(integer,integer,text[],text,"
        "text,text,text,text,integer,integer)",
    )
    assert validation_calls[14][2] == (
        "marie_scheduler.list_operational_events(integer,timestamptz,text,integer,"
        "text,text,text)",
    )
    assert validation_calls[15][2] == (
        "marie_scheduler.get_operational_flow(integer,text,integer)",
    )
    assert validation_calls[16][2] == (
        "marie_scheduler.get_operational_database_health()",
    )
    assert validation_calls[17][2] == (
        "marie_scheduler.list_operational_execution_history(uuid,uuid,integer,integer)",
    )

    _, activation_query, _ = validation_calls[18]
    assert "p.pronargs = 5" in activation_query
    assert all(
        "scheduler_attempt_invariant_checks" not in query
        for _, query, _ in validation_calls
    )


@pytest.mark.asyncio
async def test_lease_jobs_preserves_input_order_for_sql_call() -> None:
    job_ids = [
        "00000000-0000-0000-0000-000000000002",
        "00000000-0000-0000-0000-000000000001",
    ]
    connection = FakeConnection(fetch=[[(job_ids[0],), (job_ids[1],)]])
    repository = build_repository(connection)

    leased = await repository.lease_jobs(job_ids, "owner", 5, "extract")

    _, _, params = connection.calls[0]
    assert params[0] == job_ids
    assert leased == set(job_ids)


@pytest.mark.asyncio
async def test_mark_jobs_as_skipped_returns_only_committed_ids() -> None:
    committed = "00000000-0000-0000-0000-000000000001"
    missing = "00000000-0000-0000-0000-000000000002"
    connection = FakeConnection(fetch=[[(committed,)]])
    repository = build_repository(connection)

    skipped = await repository.mark_jobs_as_skipped([committed, missing], "extract")

    assert skipped == {committed}


@pytest.mark.asyncio
async def test_mark_jobs_as_skipped_propagates_database_errors() -> None:
    repository = build_repository(FakeConnection(error=RuntimeError("write failed")))

    with pytest.raises(RuntimeError, match="write failed"):
        await repository.mark_jobs_as_skipped(
            ["00000000-0000-0000-0000-000000000001"], "extract"
        )


@pytest.mark.asyncio
async def test_commit_guardrail_route_is_atomic() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    skipped_id = "00000000-0000-0000-0000-000000000002"
    connection = FakeConnection(
        fetchrow=[(1,), (job_id,)],
        fetch=[[(skipped_id,)]],
    )
    repository = build_repository(connection)

    result = await repository.commit_guardrail_route(
        job_id=job_id,
        queue_name="extract",
        run_owner="owner",
        run_attempt_id="00000000-0000-0000-0000-000000000003",
        branch_metadata={
            "outcome": "VALID",
            "evaluated_at": "2026-07-21T00:00:00Z",
            "selected_path_ids": ["valid"],
            "report_asset": {
                "asset_key": f"guardrail/report/{job_id}",
                "asset_version": "v1",
                "partition_key": None,
            },
        },
        skipped_job_ids=[skipped_id],
    )

    assert result == (True, {skipped_id}, None)
    assert connection.transactions[0].error is None


@pytest.mark.asyncio
async def test_get_guardrail_report_decision_is_attempt_scoped() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(
        fetch=[
            [
                (
                    f"guardrail/report/{job_id}",
                    "v1",
                    None,
                    "VALID",
                    "2026-07-21T00:00:00Z",
                )
            ]
        ]
    )
    repository = build_repository(connection)

    decision = await repository.get_guardrail_report_decision(
        job_id=job_id,
        run_attempt_id="00000000-0000-0000-0000-000000000003",
    )

    assert decision is not None
    assert decision["outcome"] == "VALID"
    _, query, params = connection.calls[0]
    assert "metadata->>'run_attempt_id' = %s" in query
    assert params[-1] == "00000000-0000-0000-0000-000000000003"


@pytest.mark.asyncio
async def test_commit_guardrail_route_rolls_back_partial_skip() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(
        fetchrow=[(1,), (job_id,)],
        fetch=[[]],
    )
    repository = build_repository(connection)

    committed, skipped, reason = await repository.commit_guardrail_route(
        job_id=job_id,
        queue_name="extract",
        run_owner="owner",
        run_attempt_id="00000000-0000-0000-0000-000000000003",
        branch_metadata={
            "outcome": "INVALID",
            "evaluated_at": "2026-07-21T00:00:00Z",
            "selected_path_ids": ["invalid"],
            "report_asset": {
                "asset_key": f"guardrail/report/{job_id}",
                "asset_version": "v1",
            },
        },
        skipped_job_ids=["00000000-0000-0000-0000-000000000002"],
    )

    assert (committed, skipped, reason) == (False, set(), "skip_state_conflict")
    assert isinstance(connection.transactions[0].error, RuntimeError)


@pytest.mark.asyncio
async def test_extend_run_lease_passes_attempt_identity() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    attempt_id = "00000000-0000-0000-0000-000000000003"
    connection = FakeConnection(fetch=[[(job_id,)]])
    repository = build_repository(connection)

    extended = await repository.extend_run_lease([job_id], "owner", attempt_id, 30)

    _, query, params = connection.calls[0]
    assert "extend_run_lease" in query
    assert params == ([job_id], "owner", attempt_id, "30 seconds")
    assert extended == {job_id}


@pytest.mark.asyncio
async def test_defer_leased_job_releases_acquisition_lease_with_delay() -> None:
    job_id = "00000000-0000-0000-0000-000000000001"
    connection = FakeConnection(fetchrow=[(job_id,)])
    repository = build_repository(connection)

    deferred = await repository.defer_leased_job(
        job_id=job_id,
        owner="scheduler-1",
        delay_seconds=1.5,
    )

    assert deferred is True
    _, query, params = connection.calls[0]
    assert "start_after = NOW() + %s::interval" in query
    assert "lease_owner = %s" in query
    assert params == ("1.5 seconds", job_id, "scheduler-1")


@pytest.mark.asyncio
async def test_recover_expired_run_leases_applies_python_policy(monkeypatch) -> None:
    now = datetime.now(timezone.utc)
    job_id = "00000000-0000-0000-0000-000000000001"
    dag_id = "00000000-0000-0000-0000-000000000002"
    attempt_id = "00000000-0000-0000-0000-000000000003"
    connection = FakeConnection(
        fetch=[
            [
                (
                    job_id,
                    "extract",
                    dag_id,
                    "active",
                    0,
                    2,
                    5,
                    False,
                    now,
                    "owner",
                    attempt_id,
                    now,
                )
            ]
        ],
        fetchval=[None],
        fetchrow=[(job_id,)],
    )
    repository = build_repository(connection)

    recovered = await repository.recover_expired_run_leases(
        subscribed_queues=None, limit=10
    )

    assert len(recovered) == 1
    assert recovered[0].id == job_id
    assert recovered[0].recovered_state == "retry"
    assert connection.transactions[0].error is None
    assert "sandbox->>'published'" in connection.calls[1][1]
    _, update_query, _ = connection.calls[2]
    assert "state = 'active'" in update_query
    assert "run_owner = %s" in update_query
    assert "run_attempt_id = %s::uuid" in update_query
    assert "run_lease_expires_at <= now()" in update_query


@pytest.mark.asyncio
async def test_submission_callback_runs_inside_transaction_and_failure_rolls_back():
    dag_id = "00000000-0000-0000-0000-000000000099"
    job = build_dag_job(dag_id, 1)
    connection = FakeConnection(fetchrow=[(dag_id,)])
    repository = build_repository(connection)

    async def fail(conn):
        assert conn is connection and connection.transactions[0].entered
        assert [call[0] for call in connection.calls] == [
            'fetchrow',
            'execute',
            'execute',
        ]
        raise RuntimeError('application persistence failed')

    with pytest.raises(RuntimeError, match='application persistence failed'):
        await repository.create_dag_with_jobs(
            dag_id, QueryPlan(nodes=[]), [job], job, transaction_callback=fail
        )
    assert isinstance(connection.transactions[0].error, RuntimeError)
