from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from uuid import UUID

import psycopg
from marie.engine.llm_queue.admission_policy import AdmissionPolicy
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.auth.api_key_manager import WorkspaceJobKey
from marie.auth.database import RESOLVE_GATEWAY_KEY
from marie.constants import __default_psql_dir__, __default_schema_dir__
from marie.excepts import RuntimeFailToStart
from marie.job.dispatch_confirmation import DispatchAdmission
from marie.logging_core.logger import MarieLogger
from marie.messaging.publisher import JobPhase
from marie.query_planner.base import QueryPlan
from marie.scheduler.agent_models import (
    bind_agent_models,
    bind_agent_submission,
    requires_agent_claim,
)
from marie.scheduler.attempt_store import AttemptStore
from marie.scheduler.fixtures import create_sql_from_file
from marie.scheduler.llm_routing import PlannedLlmRoute
from marie.scheduler.models import (
    OwnedRunLease,
    RecoveredRunLease,
    WorkInfo,
)
from marie.scheduler.repository.plans import (
    cancel_jobs,
    cancel_pending_jobs_for_dag,
    complete_jobs,
    complete_jobs_by_attempt,
    complete_jobs_by_id,
    count_dag_states,
    count_job_states,
    create_queue,
    dag_queue_predicate,
    fail_jobs_by_attempt,
    fail_jobs_by_id,
    insert_dag,
    insert_job_search_documents,
    insert_jobs,
    insert_llm_routes,
    insert_version,
    load_dag,
    mark_as_active_dag,
    mark_as_active_jobs,
    resume_jobs,
)
from marie.scheduler.search_documents import build_job_search_documents
from marie.scheduler.state import WorkState
from marie.scheduler.util import validate_queue_scope
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)
from marie.storage.submission.types import SubmissionDocument
from marie.utils.scheduler_trace import scheduler_trace

DEFAULT_SCHEMA = "marie_scheduler"
SCHEDULER_SCHEMA_VERSION = 146

_WORK_INFO_COLUMNS = (
    "id, name, priority, state, retry_limit, start_after, "
    "expire_in, data, retry_delay, retry_backoff, keep_until, "
    "dag_id, job_level, soft_sla, hard_sla, "
    "run_owner, run_attempt_id, branch_metadata, organization_id"
)

OPERATIONAL_JOB_ATTENTION = {
    "any",
    "queued_too_long",
    "running_too_long",
    "stale_update",
    "retrying",
    "failed",
    "terminal_mismatch",
}
OPERATIONAL_SORTS = {"attention", "newest", "oldest", "updated"}
OPERATIONAL_JOB_SORTS = OPERATIONAL_SORTS | {"timeline"}
OPERATIONAL_QUEUED_TOO_LONG_SECONDS = 300
OPERATIONAL_RUNNING_TOO_LONG_SECONDS = 900
OPERATIONAL_STALE_UPDATE_SECONDS = 600
OPERATIONAL_ATTEMPT_ATTENTION = {
    "any",
    "active_too_long",
    "stale_update",
    "recovered",
    "terminal_rejected",
    "terminal_mismatch",
    "owner_mismatch",
}
OPERATIONAL_EVENT_SEVERITIES = {"info", "warning", "bad"}


def _routing_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _llm_routing_reference_predicate(
    resource_type: str, resource_id: str, revision: str | None
) -> tuple[str, tuple[Any, ...]]:
    if resource_type == 'pool':
        return 'route.pool_id = %s', (resource_id,)
    if resource_type == 'policy_generation':
        try:
            generation = int(resource_id)
        except ValueError:
            raise ValueError('Invalid routing policy generation') from None
        if not 1 <= generation <= 2**53 - 1:
            raise ValueError('Invalid routing policy generation')
        return 'route.policy_generation = %s', (generation,)
    if resource_type == 'endpoint_group':
        if revision is None:
            return 'route.logical_endpoint_group_id = %s', (resource_id,)
        return (
            'route.logical_endpoint_group_id = %s AND route.endpoint_revision = %s',
            (resource_id, revision),
        )
    if resource_type == 'replica':
        revision_filter = (
            "AND endpoint_group->>'revision' = %s" if revision is not None else ''
        )
        params: tuple[Any, ...] = (
            (resource_id, revision) if revision is not None else (resource_id,)
        )
        legacy = 'FALSE'
        if revision in {None, 'r1'}:
            legacy = """(
                route.logical_endpoint_group_id = %s
                AND route.endpoint_revision = 'r1'
                AND EXISTS (
                    SELECT 1
                    FROM jsonb_array_elements(
                        policy.policy_snapshot->'dispatch'->'endpoints'
                    ) endpoint
                    WHERE endpoint->>'endpoint_id' = %s
                )
            )"""
            params = (*params, resource_id, resource_id)
        return (
            f"""(
                EXISTS (
                    SELECT 1
                    FROM jsonb_array_elements(
                        policy.policy_snapshot->'dispatch'->'endpoint_groups'
                    ) endpoint_group
                    CROSS JOIN LATERAL jsonb_array_elements(
                        endpoint_group->'replicas'
                    ) replica
                    WHERE replica->>'replica_id' = %s
                      AND endpoint_group->>'group_id' = route.logical_endpoint_group_id
                      AND endpoint_group->>'revision' = route.endpoint_revision
                      {revision_filter}
                ) OR {legacy}
            )""",
            params,
        )
    raise ValueError('Invalid routing resource type')


class _GuardrailRouteConflict(RuntimeError):
    pass


def _scheduler_sql_paths() -> tuple[str, str]:
    psql_dir = os.environ.get("MARIE_PSQL_DIR", __default_psql_dir__)
    schema_dir = os.environ.get("MARIE_SCHEMA_DIR")
    if schema_dir is None:
        schema_dir = (
            os.path.join(psql_dir, "schema")
            if psql_dir != __default_psql_dir__
            else __default_schema_dir__
        )
    return psql_dir, schema_dir


class AsyncJobRepository:
    def __init__(
        self,
        config: Dict[str, Any],
        pool: AsyncPostgresConnectionPool | None = None,
        *,
        dag_owner: str | None = None,
        dag_ttl_seconds: int = 60,
    ) -> None:
        self.logger = MarieLogger(AsyncJobRepository.__name__)
        self._config = config
        self.dag_owner = dag_owner
        self.dag_ttl_seconds = dag_ttl_seconds
        self.dag_epochs: dict[str, int] = {}
        self._pool = pool or AsyncPostgresConnectionPool()
        self._owns_pool = pool is None
        self.event_bus_enabled = config.get('event_bus_enabled', False)
        self._closed = False

    async def initialize(self) -> None:
        await self._pool.initialize(
            self._config,
            row_factory=tuple_row,
            autocommit=True,
        )

    async def initialize_cron(self) -> None:
        """Reconcile scheduler maintenance in the configured pg_cron coordinator."""
        async with self._pool.acquire() as conn:
            coordinator = await conn.fetchval(
                "SELECT current_setting('cron.database_name', true)"
            )
        if not coordinator:
            raise RuntimeFailToStart(
                'pg_cron is not preloaded on the PostgreSQL server; '
                'initialize it in the coordinator database using config/psql/init.sql'
            )
        psql_dir, _ = _scheduler_sql_paths()
        command = create_sql_from_file(
            DEFAULT_SCHEMA, os.path.join(psql_dir, 'cron_job_init.sql')
        )
        try:
            async with await psycopg.AsyncConnection.connect(
                host=self._config['hostname'],
                port=self._config['port'],
                user=self._config['username'],
                password=self._config['password'],
                dbname=coordinator,
                autocommit=True,
                connect_timeout=10,
            ) as control:
                await control.execute(command, (self._config['database'],))
                archive = self._config.get('event_bus_archive')
                if archive is not None:
                    await self._configure_event_archive(control, archive)
        except psycopg.Error as error:
            raise RuntimeFailToStart(
                f'Failed to initialize scheduler cron jobs in coordinator {coordinator!r} '
                f"for database {self._config['database']!r}: {error}"
            ) from error

    async def _configure_event_archive(
        self,
        control: psycopg.AsyncConnection,
        config: dict,
    ) -> None:
        """Schedule event-log maintenance in the scheduler database."""
        database = self._config['database']
        job = f"marie-event-archive-{database}"
        if config.get('enabled', True) is False:
            await control.execute(
                'SELECT cron.unschedule(jobid) FROM cron.job WHERE jobname=%s AND database=%s',
                (job, database),
            )
            return
        days = config.get('active_days', 7)
        size = config.get('batch_size', 10000)
        if (
            type(days) is not int
            or days < 1
            or type(size) is not int
            or not 1 <= size <= 10000
        ):
            raise ValueError('Invalid event bus archive retention or batch size')
        await control.execute(
            'SELECT cron.schedule_in_database(%s, %s, %s, %s)',
            (
                job,
                config.get('schedule', '* * * * *'),
                f"SELECT marie_scheduler.event_bus_archive(now() - interval '{days} days', {size})",
                database,
            ),
        )

    async def resolve_gateway_key(self, digest: str) -> tuple | None:
        """Fetch a single live identity from the shared credential registry."""
        async with self._pool.acquire() as conn:
            return await conn.fetchrow(RESOLVE_GATEWAY_KEY, digest)

    async def allows_workspace_job(
        self,
        key: WorkspaceJobKey,
        actor: UUID | None,
        planner: str | None,
        fabric: str | None,
    ) -> bool:
        """Validate a delegated actor and any workspace-published planner route."""
        async with self._pool.acquire() as conn:
            return await conn.fetchval(
                """SELECT (%s OR EXISTS (
                    SELECT 1 FROM marie_runtime.workspace_membership w
                    JOIN marie_runtime.organization_membership m USING (organization_id,user_id)
                    JOIN marie_runtime."user" u ON u.id=w.user_id
                    WHERE w.organization_id=%s AND w.workspace_id=%s AND w.user_id=%s
                      AND w.status='active' AND w.role IN ('admin','editor')
                      AND m.status='active' AND u.is_active
                )) AND (%s::text IS NULL OR (
                    SELECT count(*)=1 AND bool_and(organization_id=%s AND workspace_id=%s)
                    FROM marie_runtime.query_plan_routes
                    WHERE name=%s AND %s=ANY(published_to_groups)
                ))""",
                not key.delegated,
                key.organization_id,
                key.workspace_id,
                actor,
                planner,
                key.organization_id,
                key.workspace_id,
                planner,
                fabric,
            )

    async def get_default_job_organization(self) -> UUID:
        """Resolve the deployment's designated organization for gateway jobs."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                'SELECT id FROM marie_runtime.organization WHERE is_default LIMIT 2'
            )
        if len(rows) != 1:
            raise ValueError(
                'Job submission requires exactly one default organization in '
                'marie_runtime.organization or an organization-bound API key'
            )
        return rows[0][0]

    async def get_job_by_id(self, job_id: str) -> Optional[WorkInfo]:
        query = f"""
            SELECT {_WORK_INFO_COLUMNS}
            FROM {DEFAULT_SCHEMA}.job
            WHERE id = %s
        """
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(query, job_id)
        return self._record_to_work_info(row) if row else None

    async def get_jobs_by_ids(self, ids: list[str]) -> dict[str, WorkInfo]:
        if not ids:
            return {}
        async with self._pool.acquire() as conn:
            read_started = time.monotonic()
            rows = await conn.fetch(
                f"""SELECT {_WORK_INFO_COLUMNS}, lease_owner,
                           lease_expires_at - statement_timestamp()
                    FROM {DEFAULT_SCHEMA}.job WHERE id = ANY(%s::uuid[])""",
                ids,
            )
        items = {}
        for row in rows:
            wi = self._record_to_work_info(row[:-2])
            owner, remaining = row[-2:]
            if owner and remaining is not None:
                wi._observed_acquisition_lease = (
                    owner,
                    read_started + remaining.total_seconds(),
                )
            items[wi.id] = wi
        return items

    async def run_lease_renewal_pages(
        self, owner: str, ttl_seconds: int, *, page_size: int = 16
    ) -> AsyncIterator[list[OwnedRunLease]]:
        """Read owned attempts in expiry order without holding a connection during renewal."""
        if page_size < 1:
            raise ValueError("page_size must be positive")
        horizon = None
        cursor = None
        expiry = "COALESCE(run_lease_expires_at, 'epoch'::timestamptz)"
        while True:
            after = f"AND ({expiry}, id) > (%s, %s::uuid)" if cursor else ""
            query = f"""
                WITH scan AS (
                    SELECT COALESCE(%s::timestamptz, statement_timestamp() + %s::interval) AS horizon
                )
                SELECT id::text, dag_id::text, run_owner, run_attempt_id::text,
                       data #>> '{{metadata,on}}', {expiry}, scan.horizon
                FROM {DEFAULT_SCHEMA}.job CROSS JOIN scan
                WHERE state = 'active' AND run_owner = %s AND run_attempt_id IS NOT NULL
                  AND {expiry} <= scan.horizon {after}
                ORDER BY {expiry}, {DEFAULT_SCHEMA}.job.id
                LIMIT %s
            """
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    query,
                    horizon,
                    timedelta(seconds=ttl_seconds),
                    owner,
                    *(cursor or ()),
                    page_size,
                )
            if not rows:
                return
            # A successful extension moves past this pass's fixed horizon.
            horizon = rows[0][6]
            cursor = (rows[-1][5], rows[-1][0])
            yield [OwnedRunLease(*row[:5]) for row in rows]
            if len(rows) < page_size:
                return

    async def get_dependency_outputs(
        self, dag_id: str, queue: str, dependencies: list[str]
    ) -> dict[str, dict]:
        if not dependencies:
            return {}
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, output FROM {DEFAULT_SCHEMA}.job
                    WHERE dag_id = %s AND name = %s AND id = ANY(%s::uuid[])
                      AND state = 'completed' AND output IS NOT NULL""",
                dag_id,
                queue,
                dependencies,
            )
        return {str(job_id): output for job_id, output in rows}

    async def get_job_by_policy(
        self, ref_type: str, ref_id: str, workspace_id: str | None = None
    ) -> Optional[WorkInfo]:
        query = f"""
            SELECT {_WORK_INFO_COLUMNS}
            FROM {DEFAULT_SCHEMA}.job
            WHERE data->'metadata'->>'ref_type' = %s
              AND data->'metadata'->>'ref_id' = %s
              AND (data->'metadata'->>'workspace_id') IS NOT DISTINCT FROM %s::text
            ORDER BY created_on DESC, id DESC
            LIMIT 1
        """
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(query, ref_type, ref_id, workspace_id)
        return self._record_to_work_info(row) if row else None

    async def list_jobs(
        self,
        queue: Optional[str] = None,
        state: Optional[WorkState | str | Sequence[WorkState | str]] = None,
        limit: int = 1000,
        fetch_size: int = 1000,
    ) -> List[WorkInfo]:
        if fetch_size <= 0:
            raise ValueError("fetch_size must be greater than zero")
        states = (
            []
            if state is None
            else ([state] if isinstance(state, (WorkState, str)) else state)
        )
        state_values = [
            item.value if isinstance(item, WorkState) else WorkState(item.lower()).value
            for item in states
        ]
        where: list[str] = []
        params: list[Any] = []
        if queue:
            where.append("name = %s")
            params.append(queue)
        if state_values:
            where.append(f"state = ANY(%s::{DEFAULT_SCHEMA}.job_state[])")
            params.append(state_values)
        where_sql = "WHERE " + " AND ".join(where) if where else ''
        limit_sql = "LIMIT %s" if limit > 0 else ''
        if limit > 0:
            params.append(limit)
        query = f"""
            SELECT {_WORK_INFO_COLUMNS}
            FROM {DEFAULT_SCHEMA}.job
            {where_sql}
            ORDER BY created_on DESC
            {limit_sql}
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return [self._record_to_work_info(row) for row in rows]

    async def list_operational_jobs(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        states: Sequence[str] | None = None,
        attention: str = "any",
        queue: str | None = None,
        search: str | None = None,
        sort: str = "attention",
        dag_id: str | None = None,
    ) -> Dict[str, Any]:
        """Return a bounded, payload-free page for operational consoles."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if attention not in OPERATIONAL_JOB_ATTENTION:
            raise ValueError(f"unsupported attention preset: {attention}")
        if sort not in OPERATIONAL_JOB_SORTS:
            raise ValueError(f"unsupported sort: {sort}")

        state_values = [WorkState(state.lower()).value for state in states or []]
        query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.list_operational_jobs(
                %s, %s, %s::text[], %s, %s, %s, %s, %s::uuid, %s, %s, %s
            )
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            result_rows = await conn.fetch(
                query,
                limit,
                offset,
                state_values or None,
                attention,
                queue,
                search,
                sort,
                dag_id,
                OPERATIONAL_QUEUED_TOO_LONG_SECONDS,
                OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
                OPERATIONAL_STALE_UPDATE_SECONDS,
            )
        total = int(result_rows[0][0]) if result_rows else 0
        queues = [str(name) for name in result_rows[0][1]] if result_rows else []
        rows = [row[2:] for row in result_rows if row[2] is not None]
        query_ms = (time.perf_counter() - started) * 1_000.0
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "window_seconds": OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
            "query_ms": query_ms,
            "page": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "has_next": offset + len(rows) < total,
            },
            "filters": {
                "states": state_values,
                "attention": attention,
                "queue": queue,
                "search": search,
                "sort": sort,
            },
            "thresholds": self._operational_thresholds(),
            "facets": {"queues": queues},
            "items": [self._operational_job_from_row(row) for row in rows],
        }

    async def get_operational_job(self, job_id: str) -> Dict[str, Any] | None:
        """Return safe lifecycle and attempt metadata for one job."""
        last_update = (
            "COALESCE(ja.updated_on, j.completed_on, j.started_on, j.created_on)"
        )
        query = f"""
            SELECT
                j.id::text,
                j.name,
                j.state::text,
                j.dag_id::text,
                d.name,
                d.planner,
                j.priority,
                j.job_level,
                j.retry_count,
                j.retry_limit,
                j.created_on,
                j.started_on,
                j.completed_on,
                {last_update},
                EXTRACT(EPOCH FROM (NOW() - j.created_on)),
                EXTRACT(EPOCH FROM (NOW() - {last_update})),
                j.run_owner,
                j.run_attempt_id::text,
                ja.executor,
                ja.activated_at,
                ja.terminal_at,
                ja.terminal_status,
                ja.terminal_work_state,
                ja.terminal_source,
                ja.terminal_accepted
            FROM {DEFAULT_SCHEMA}.job AS j
            LEFT JOIN {DEFAULT_SCHEMA}.dag AS d ON d.id = j.dag_id
            LEFT JOIN {DEFAULT_SCHEMA}.job_attempt AS ja
              ON ja.run_attempt_id = j.run_attempt_id
            WHERE j.id = %s::uuid
            LIMIT 1
        """
        history_query = f"""
            SELECT state::text, history_created_on
            FROM (
                SELECT state, history_created_on
                FROM {DEFAULT_SCHEMA}.job_history
                WHERE id = %s::uuid
                ORDER BY history_created_on DESC
                LIMIT 32
            ) AS recent
            ORDER BY history_created_on ASC
        """
        attempts_query = f"""
            SELECT
                run_attempt_id::text,
                run_owner,
                scheduler_lease_owner,
                gateway_instance_id,
                executor,
                attempt_state,
                activated_at,
                terminal_at,
                terminal_status,
                terminal_work_state,
                terminal_source,
                terminal_accepted,
                recovery_at,
                recovery_state,
                created_on,
                updated_on
            FROM {DEFAULT_SCHEMA}.job_attempt
            WHERE job_id = %s::uuid
            ORDER BY activated_at DESC
            LIMIT 10
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(query, job_id)
            if row is None:
                return None
            history_rows = await conn.fetch(history_query, job_id)
            attempt_rows = await conn.fetch(attempts_query, job_id)
        item = self._operational_job_from_row(row)
        lifecycle = [
            {"state": str(history[0]), "at": self._iso_timestamp(history[1])}
            for history in history_rows
        ]
        if not lifecycle or lifecycle[-1]["state"] != item["state"]:
            lifecycle.append(
                {
                    "state": item["state"],
                    "at": item["last_updated_at"],
                }
            )
        item.update(
            {
                "query_ms": (time.perf_counter() - started) * 1_000.0,
                "thresholds": self._operational_thresholds(),
                "lifecycle": lifecycle,
                "attempts": [
                    {
                        "run_attempt_id": attempt[0],
                        "run_owner": attempt[1],
                        "scheduler_lease_owner": attempt[2],
                        "gateway_instance_id": attempt[3],
                        "executor": attempt[4],
                        "state": attempt[5],
                        "activated_at": self._iso_timestamp(attempt[6]),
                        "terminal_at": self._iso_timestamp(attempt[7]),
                        "terminal_status": attempt[8],
                        "terminal_work_state": attempt[9],
                        "terminal_source": attempt[10],
                        "terminal_accepted": attempt[11],
                        "recovery_at": self._iso_timestamp(attempt[12]),
                        "recovery_state": attempt[13],
                        "created_at": self._iso_timestamp(attempt[14]),
                        "updated_at": self._iso_timestamp(attempt[15]),
                    }
                    for attempt in attempt_rows
                ],
                "output_suppressed": True,
            }
        )
        return item

    async def get_failure_report(
        self, job_id: str, history_id: int
    ) -> Dict[str, Any] | None:
        from marie.scheduler.repository.failure_report import read_failure_report

        return await read_failure_report(self._pool, job_id, history_id)

    async def list_operational_execution_history(
        self,
        *,
        job_id: str | None = None,
        dag_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any] | None:
        """Return bounded worker lifecycle and structured error details."""
        if (job_id is None) == (dag_id is None):
            raise ValueError("provide exactly one of job_id or dag_id")
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")

        query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.list_operational_execution_history(
                %s::uuid, %s::uuid, %s, %s
            )
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            result_rows = await conn.fetch(query, job_id, dag_id, limit, offset)
        if not result_rows:
            return None
        total = int(result_rows[0][0])
        scope_dag_id = str(result_rows[0][1]) if result_rows[0][1] else None
        rows = [row[2:] for row in result_rows if row[2] is not None]
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "scope": {
                "job_id": job_id,
                "dag_id": scope_dag_id,
            },
            "page": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "has_next": offset + len(rows) < total,
            },
            "items": [
                self._operational_execution_history_from_row(row) for row in rows
            ],
            "raw_runtime_environment_suppressed": True,
            "traceback_suppressed": True,
        }

    async def list_operational_attempts(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        states: Sequence[str] | None = None,
        attention: str = "any",
        gateway: str | None = None,
        executor: str | None = None,
        search: str | None = None,
        sort: str = "attention",
    ) -> Dict[str, Any]:
        """Return a bounded, payload-free execution-attempt page."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if attention not in OPERATIONAL_ATTEMPT_ATTENTION:
            raise ValueError(f"unsupported attempt attention preset: {attention}")
        if sort not in OPERATIONAL_SORTS:
            raise ValueError(f"unsupported sort: {sort}")

        state_values = [
            state.strip().lower() for state in states or [] if state.strip()
        ]
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            result_rows = await conn.fetch(
                f"""
                SELECT *
                FROM {DEFAULT_SCHEMA}.list_operational_attempts(
                    %s, %s, %s::text[], %s, %s, %s, %s, %s, %s, %s
                )
                """,
                limit,
                offset,
                state_values or None,
                attention,
                gateway,
                executor,
                search,
                sort,
                OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
                OPERATIONAL_STALE_UPDATE_SECONDS,
            )
        total = int(result_rows[0][0]) if result_rows else 0
        gateways = [str(value) for value in result_rows[0][1]] if result_rows else []
        executors = [str(value) for value in result_rows[0][2]] if result_rows else []
        rows = [row[3:] for row in result_rows if row[3] is not None]
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "page": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "has_next": offset + len(rows) < total,
            },
            "filters": {
                "states": state_values,
                "attention": attention,
                "gateway": gateway,
                "executor": executor,
                "search": search,
                "sort": sort,
            },
            "thresholds": {
                "active_too_long_seconds": OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
                "stale_update_seconds": OPERATIONAL_STALE_UPDATE_SECONDS,
            },
            "facets": {"gateways": gateways, "executors": executors},
            "items": [self._operational_attempt_from_row(row) for row in rows],
        }

    async def list_operational_events(
        self,
        *,
        limit: int = 25,
        before_at: datetime | None = None,
        before_id: str | None = None,
        window_seconds: int = 900,
        severity: str | None = None,
        component: str | None = None,
        search: str | None = None,
    ) -> Dict[str, Any]:
        """Return cursor-paged scheduler lifecycle events."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if not 60 <= window_seconds <= 86_400:
            raise ValueError("window_seconds must be between 60 and 86400")
        if severity is not None and severity not in OPERATIONAL_EVENT_SEVERITIES:
            raise ValueError(f"unsupported event severity: {severity}")
        if (before_at is None) != (before_id is None):
            raise ValueError("before_at and before_id must be provided together")

        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT *
                FROM {DEFAULT_SCHEMA}.list_operational_events(
                    %s, %s::timestamptz, %s, %s, %s, %s, %s
                )
                """,
                limit,
                before_at,
                before_id,
                window_seconds,
                severity,
                component,
                search,
            )
        has_next = len(rows) > limit
        page_rows = rows[:limit]
        next_before_at = self._iso_timestamp(page_rows[-1][1]) if has_next else None
        next_before_id = str(page_rows[-1][0]) if has_next else None
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "window_seconds": window_seconds,
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "page": {
                "limit": limit,
                "has_next": has_next,
                "next_before_at": next_before_at,
                "next_before_id": next_before_id,
            },
            "filters": {
                "severity": severity,
                "component": component,
                "search": search,
            },
            "facets": {
                "severities": sorted(OPERATIONAL_EVENT_SEVERITIES),
                "components": [
                    "scheduler.attempt",
                    "scheduler.dag",
                    "scheduler.job",
                ],
            },
            "items": [self._operational_event_from_row(row) for row in page_rows],
        }

    async def get_operational_flow(
        self,
        *,
        window_seconds: int = 900,
        queue: str | None = None,
        queue_limit: int = 25,
    ) -> Dict[str, Any]:
        """Return a bounded scheduler flow-pressure snapshot."""
        if not 60 <= window_seconds <= 86_400:
            raise ValueError("window_seconds must be between 60 and 86400")
        if not 1 <= queue_limit <= 100:
            raise ValueError("queue_limit must be between 1 and 100")

        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT * FROM {DEFAULT_SCHEMA}.get_operational_flow(%s, %s, %s)",
                window_seconds,
                queue,
                queue_limit,
            )
        if row is None:
            raise RuntimeError("operational flow query returned no row")

        arrivals = int(row[1])
        terminals = int(row[5])
        ready = int(row[7])
        seconds = float(window_seconds)
        arrival_rate = arrivals / seconds
        terminal_rate = terminals / seconds
        delta_rate = arrival_rate - terminal_rate
        queues = [
            self._operational_flow_queue(item, seconds) for item in (row[16] or [])
        ]
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "observed_at": self._iso_timestamp(row[0]),
            "window_seconds": window_seconds,
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "scope": {"queue": queue},
            "rates": {
                "arrival_per_second": arrival_rate,
                "ready_per_second": int(row[2]) / seconds,
                "attempt_activation_per_second": int(row[3]) / seconds,
                "start_per_second": int(row[4]) / seconds,
                "terminal_per_second": terminal_rate,
                "failure_per_second": int(row[6]) / seconds,
                "lease_per_second": None,
                "dispatch_per_second": None,
            },
            "pressure": {
                "state": self._flow_state(delta_rate),
                "backlog_delta_per_second": delta_rate,
                "ready": ready,
                "active": int(row[8]),
                "oldest_ready_seconds": self._optional_float(row[9]),
                "drain_seconds": (
                    ready / -delta_rate if delta_rate < 0 and ready else None
                ),
            },
            "stages": [
                self._flow_stage("ready_to_running", row[10], row[11], row[12]),
                self._flow_stage("running_to_terminal", row[13], row[14], row[15]),
            ],
            "queues": queues,
        }

    async def get_operational_database_health(self) -> Dict[str, Any]:
        """Return safe PostgreSQL activity and connection-pool pressure."""
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT * FROM {DEFAULT_SCHEMA}.get_operational_database_health()"
            )
        stats_method = getattr(self._pool, "stats", None)
        stats = stats_method() if callable(stats_method) else {}
        pool_size = int(stats.get("pool_size", 0))
        pool_available = int(stats.get("pool_available", 0))
        return {
            "reachable": True,
            "latency_ms": (time.perf_counter() - started) * 1_000.0,
            "schema_version": SCHEDULER_SCHEMA_VERSION,
            'pool': {
                "minimum": stats.get("pool_min"),
                "maximum": stats.get("pool_max"),
                "size": stats.get("pool_size"),
                "available": stats.get("pool_available"),
                "used": max(0, pool_size - pool_available),
                "waiters": stats.get("requests_waiting"),
            },
            "active_sessions": int(row[0]) if row else None,
            "blocked_sessions": int(row[1]) if row else None,
            "oldest_transaction_seconds": self._optional_float(row[2]) if row else None,
        }

    async def list_operational_dags(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        states: Sequence[str] | None = None,
        attention: str = "any",
        queue: str | None = None,
        search: str | None = None,
        sort: str = "attention",
    ) -> Dict[str, Any]:
        """Return a bounded DAG page with database-side job rollups."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if attention not in OPERATIONAL_JOB_ATTENTION:
            raise ValueError(f"unsupported attention preset: {attention}")
        if sort not in OPERATIONAL_SORTS:
            raise ValueError(f"unsupported sort: {sort}")

        state_values = [WorkState(state.lower()).value for state in states or []]
        where = []
        params: list[Any] = []
        if state_values:
            where.append("LOWER(COALESCE(d.state, 'created')) = ANY(%s::text[])")
            params.append(state_values)
        if queue:
            where.append(
                f"EXISTS (SELECT 1 FROM {DEFAULT_SCHEMA}.job AS qj "
                "WHERE qj.dag_id = d.id AND qj.name = %s)"
            )
            params.append(queue)
        if search:
            pattern = f"%{search}%"
            where.append(
                "(d.id::text ILIKE %s OR d.name ILIKE %s OR "
                "COALESCE(d.planner, '') ILIKE %s)"
            )
            params.extend([pattern] * 3)
        dag_attention = self._operational_dag_attention_sql()
        if attention != "any":
            where.append(dag_attention[attention])
        where_sql = "WHERE " + " AND ".join(where) if where else ''
        cte = self._operational_dag_stats_cte()
        from_sql = f"""
            FROM {DEFAULT_SCHEMA}.dag AS d
            LEFT JOIN job_stats AS js ON js.dag_id = d.id
            {where_sql}
        """
        order_sql = self._operational_dag_order_sql(sort, dag_attention)
        item_query = f"""
            {cte}
            SELECT
                d.id::text,
                d.name,
                LOWER(COALESCE(d.state, 'created')),
                d.planner,
                d.priority,
                d.task_count,
                d.created_on,
                d.started_on,
                d.completed_on,
                d.updated_on,
                EXTRACT(EPOCH FROM (NOW() - d.created_on)),
                EXTRACT(EPOCH FROM (
                    NOW() - GREATEST(d.updated_on, COALESCE(js.last_updated_on, d.updated_on))
                )),
                COALESCE(js.total, 0),
                COALESCE(js.created, 0),
                COALESCE(js.retry, 0),
                COALESCE(js.active, 0),
                COALESCE(js.completed, 0),
                COALESCE(js.skipped, 0),
                COALESCE(js.expired, 0),
                COALESCE(js.cancelled, 0),
                COALESCE(js.failed, 0),
                COALESCE(js.queues, ARRAY[]::text[]),
                COALESCE(js.queued_too_long, 0),
                COALESCE(js.running_too_long, 0),
                COALESCE(js.stale_update, 0),
                COALESCE(js.retrying, 0),
                COALESCE(js.failed_attention, 0),
                COALESCE(js.terminal_mismatch, 0)
            {from_sql}
            {order_sql}
            LIMIT %s OFFSET %s
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            total = int(
                await conn.fetchval(f"{cte} SELECT COUNT(*) {from_sql}", *params) or 0
            )
            rows = await conn.fetch(item_query, *params, limit, offset)
            queue_rows = await conn.fetch(
                f"SELECT name FROM {DEFAULT_SCHEMA}.queue ORDER BY name"
            )
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "window_seconds": OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "page": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "has_next": offset + len(rows) < total,
            },
            "filters": {
                "states": state_values,
                "attention": attention,
                "queue": queue,
                "search": search,
                "sort": sort,
            },
            "thresholds": self._operational_thresholds(),
            "facets": {"queues": [str(row[0]) for row in queue_rows]},
            "items": [self._operational_dag_from_row(row) for row in rows],
        }

    async def get_operational_dag(
        self,
        dag_id: str,
        *,
        job_limit: int = 25,
        job_offset: int = 0,
    ) -> Dict[str, Any] | None:
        """Return safe DAG metadata plus one bounded child-job page."""
        query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.get_operational_dag(%s::uuid, %s, %s, %s)
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                query,
                dag_id,
                OPERATIONAL_QUEUED_TOO_LONG_SECONDS,
                OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
                OPERATIONAL_STALE_UPDATE_SECONDS,
            )
            if row is None:
                return None
        jobs = await self.list_operational_jobs(
            limit=job_limit,
            offset=job_offset,
            sort="timeline",
            dag_id=dag_id,
        )
        item = self._operational_dag_from_row(row)
        item.update(
            {
                "query_ms": (time.perf_counter() - started) * 1_000.0,
                "thresholds": self._operational_thresholds(),
                "lifecycle": row[28],
                "job_page": jobs,
                "data_suppressed": True,
            }
        )
        return item

    async def get_operational_throughput(
        self,
        *,
        lookback_hours: int = 24,
        planner: str | None = None,
        planner_limit: int = 25,
        task_limit: int = 25,
    ) -> Dict[str, Any]:
        """Return bounded scheduler completion-throughput reports."""
        if not 1 <= lookback_hours <= 720:
            raise ValueError("lookback_hours must be between 1 and 720")
        if not 1 <= planner_limit <= 100:
            raise ValueError("planner_limit must be between 1 and 100")
        if not 1 <= task_limit <= 100:
            raise ValueError("task_limit must be between 1 and 100")

        planner_name = planner.strip() if planner and planner.strip() else None
        system_query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.monitor_system_throughput(%s, %s)
        """
        planner_query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.monitor_planner_throughput(%s, %s)
            WHERE period = 'window_total'
            ORDER BY executor_tasks_completed DESC, plans_completed DESC, planner
            LIMIT %s
        """
        task_query = f"""
            SELECT *
            FROM {DEFAULT_SCHEMA}.monitor_task_throughput(%s, %s)
            WHERE period = 'window_total'
            ORDER BY tasks_completed DESC, tasks_failed DESC, planner, queue_name,
                     task_name, endpoint
            LIMIT %s
        """
        started = time.perf_counter()
        async with self._pool.acquire() as conn:
            system_rows = await conn.fetch(system_query, lookback_hours, planner_name)
            planner_rows = await conn.fetch(
                planner_query, lookback_hours, planner_name, planner_limit
            )
            task_rows = await conn.fetch(
                task_query, lookback_hours, planner_name, task_limit
            )

        system = [self._system_throughput_from_row(row) for row in system_rows]
        summary = next((row for row in system if row["period"] == "window_total"), None)
        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "query_ms": (time.perf_counter() - started) * 1_000.0,
            "lookback_hours": lookback_hours,
            "planner": planner_name,
            "system": {
                "summary": summary,
                "hourly": [row for row in system if row["period"] == "hour"],
            },
            "planners": [
                self._planner_throughput_from_row(row) for row in planner_rows
            ],
            "tasks": [self._task_throughput_from_row(row) for row in task_rows],
            "limits": {
                "planners": planner_limit,
                "tasks": task_limit,
            },
        }

    @classmethod
    def _system_throughput_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        return {
            "period": str(row[0]),
            "period_start_utc": cls._iso_timestamp(row[1]),
            "period_end_utc": cls._iso_timestamp(row[2]),
            "partial": bool(row[3]),
            "plans_submitted": int(row[4]),
            "plans_completed": int(row[5]),
            "plans_failed": int(row[6]),
            "plans_expired": int(row[7]),
            "plans_cancelled": int(row[8]),
            "plan_success_rate_pct": cls._optional_float(row[9]),
            "tasks_completed": int(row[10]),
            "executor_tasks_completed": int(row[11]),
            "tasks_failed": int(row[12]),
            "tasks_expired": int(row[13]),
            "tasks_cancelled": int(row[14]),
            "tasks_skipped": int(row[15]),
            "task_success_rate_pct": cls._optional_float(row[16]),
            "avg_completed_plans_per_hour": cls._optional_float(row[17]),
            "avg_completed_executor_tasks_per_hour": cls._optional_float(row[18]),
        }

    @classmethod
    def _planner_throughput_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        return {
            "period": str(row[0]),
            "bucket_start_utc": cls._iso_timestamp(row[1]),
            "planner": str(row[2]),
            "plans_submitted": int(row[3]),
            "plans_completed": int(row[4]),
            "plans_failed": int(row[5]),
            "plans_expired": int(row[6]),
            "plans_cancelled": int(row[7]),
            "executor_tasks_completed": int(row[8]),
            "tasks_failed": int(row[9]),
            "tasks_expired": int(row[10]),
            "tasks_cancelled": int(row[11]),
        }

    @classmethod
    def _task_throughput_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        return {
            "period": str(row[0]),
            "bucket_start_utc": cls._iso_timestamp(row[1]),
            "planner": str(row[2]),
            "queue_name": str(row[3]),
            "task_name": row[4],
            "endpoint": row[5],
            "executor_backed": bool(row[6]),
            "tasks_completed": int(row[7]),
            "tasks_failed": int(row[8]),
            "tasks_expired": int(row[9]),
            "tasks_cancelled": int(row[10]),
            "tasks_skipped": int(row[11]),
            "avg_execution_seconds": cls._optional_float(row[12]),
            "p95_execution_seconds": cls._optional_float(row[13]),
        }

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        return None if value is None else float(value)

    @staticmethod
    def _operational_thresholds() -> Dict[str, int]:
        return {
            "queued_too_long_seconds": OPERATIONAL_QUEUED_TOO_LONG_SECONDS,
            "running_too_long_seconds": OPERATIONAL_RUNNING_TOO_LONG_SECONDS,
            "stale_update_seconds": OPERATIONAL_STALE_UPDATE_SECONDS,
        }

    @classmethod
    def _operational_job_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        state = str(row[2])
        age_seconds = float(row[14] or 0.0)
        last_update_age_seconds = float(row[15] or 0.0)
        started_at = cls._iso_timestamp(row[11])
        attention = []

        def add_attention(
            code: str, severity: str, message: str, age: float | None = None
        ) -> None:
            attention.append(
                {
                    "code": code,
                    "severity": severity,
                    "message": message,
                    "age_seconds": age,
                }
            )

        terminal_states = {"completed", "skipped", "failed", "expired", "cancelled"}
        if (
            row[17]
            and state in terminal_states
            and (row[24] is False or (row[22] is not None and str(row[22]) != state))
        ):
            add_attention(
                "TERMINAL_MISMATCH",
                "bad",
                "job and current attempt disagree on terminal state",
                last_update_age_seconds,
            )
        if state in {"failed", "expired", "cancelled"}:
            add_attention("FAILED", "bad", f"job is {state}", last_update_age_seconds)
        if (
            state in {"active", "retry"}
            and last_update_age_seconds > OPERATIONAL_STALE_UPDATE_SECONDS
        ):
            add_attention(
                "STALE_UPDATE",
                "bad",
                "job has not recorded a recent operational update",
                last_update_age_seconds,
            )
        if state == "active" and row[11] is not None:
            running_seconds = cls._seconds_since(row[11])
            if running_seconds > OPERATIONAL_RUNNING_TOO_LONG_SECONDS:
                add_attention(
                    "RUNNING_TOO_LONG",
                    "warning",
                    "job has exceeded the running threshold",
                    running_seconds,
                )
        if (
            state in {"created", "retry"}
            and last_update_age_seconds > OPERATIONAL_QUEUED_TOO_LONG_SECONDS
        ):
            add_attention(
                "QUEUED_TOO_LONG",
                "warning",
                "job has exceeded the queue threshold",
                last_update_age_seconds,
            )
        if state == "retry":
            add_attention("RETRYING", "warning", "job is waiting for another attempt")
        return {
            "id": str(row[0]),
            "queue": str(row[1]),
            "state": state,
            "dag_id": str(row[3]),
            "dag_name": row[4],
            "planner": row[5],
            "priority": int(row[6]),
            "job_level": int(row[7]),
            "retry_count": int(row[8]),
            "retry_limit": int(row[9]),
            "created_at": cls._iso_timestamp(row[10]),
            "started_at": started_at,
            "completed_at": cls._iso_timestamp(row[12]),
            "last_updated_at": cls._iso_timestamp(row[13]),
            "age_seconds": age_seconds,
            "last_update_age_seconds": last_update_age_seconds,
            "run_owner": row[16],
            "run_attempt_id": str(row[17]) if row[17] else None,
            "executor": row[18],
            "attempt_activated_at": cls._iso_timestamp(row[19]),
            "attempt_terminal_at": cls._iso_timestamp(row[20]),
            "terminal_status": row[21],
            "terminal_work_state": row[22],
            "terminal_source": row[23],
            "terminal_accepted": row[24],
            "attention": attention,
        }

    @classmethod
    def _operational_attempt_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        messages = {
            "TERMINAL_REJECTED": ("bad", "terminal update was rejected"),
            "TERMINAL_MISMATCH": ("bad", "terminal status and work state disagree"),
            "OWNER_MISMATCH": ("warning", "activation and terminal owners differ"),
            "RECOVERED": ("warning", "attempt entered recovery"),
            "ACTIVE_TOO_LONG": ("warning", "attempt exceeded the active threshold"),
            "STALE_UPDATE": ("bad", "attempt has not recorded a recent update"),
        }
        attention = [
            {
                "code": str(code),
                "severity": messages[str(code)][0],
                "message": messages[str(code)][1],
                "age_seconds": float(row[22] or 0.0),
            }
            for code in row[23] or []
        ]
        return {
            "run_attempt_id": str(row[0]),
            "job_id": str(row[1]),
            "queue": str(row[2]),
            "dag_id": str(row[3]),
            "run_owner": str(row[4]),
            "scheduler_lease_owner": str(row[5]),
            "gateway_instance_id": row[6],
            "executor": row[7],
            "state": str(row[8]),
            "activated_at": cls._iso_timestamp(row[9]),
            "terminal_at": cls._iso_timestamp(row[10]),
            "terminal_status": row[11],
            "terminal_work_state": row[12],
            "terminal_source": row[13],
            "terminal_gateway_instance_id": row[14],
            "terminal_scheduler_lease_owner": row[15],
            "terminal_accepted": row[16],
            "recovery_at": cls._iso_timestamp(row[17]),
            "recovery_state": row[18],
            "created_at": cls._iso_timestamp(row[19]),
            "updated_at": cls._iso_timestamp(row[20]),
            "age_seconds": float(row[21] or 0.0),
            "last_update_age_seconds": float(row[22] or 0.0),
            "attention": attention,
        }

    @classmethod
    def _operational_event_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        return {
            "event_id": str(row[0]),
            "occurred_at": cls._iso_timestamp(row[1]),
            "severity": str(row[2]),
            "component": str(row[3]),
            "code": str(row[4]),
            "affected_type": str(row[5]),
            "affected_id": str(row[6]),
            "job_id": str(row[7]) if row[7] else None,
            "dag_id": str(row[8]) if row[8] else None,
            "run_attempt_id": str(row[9]) if row[9] else None,
            "executor": row[10],
            "gateway_instance_id": row[11],
            "summary": str(row[12]),
        }

    @classmethod
    def _operational_execution_history_from_row(
        cls, row: Sequence[Any]
    ) -> Dict[str, Any]:
        return {
            "history_id": int(row[0]),
            "job_id": str(row[1]),
            "queue": str(row[2]),
            "changed_at": cls._iso_timestamp(row[3]),
            "operation": row[4],
            "status": row[5],
            "worker_message": row[6],
            "run_attempt_id": row[7],
            "executor": row[8],
            "runtime_name": row[9],
            "executor_host": row[10],
            "endpoint": row[11],
            "error": (
                {
                    "type": row[12],
                    "message": row[13],
                    "file": row[14],
                    "function": row[15],
                    "line": row[16],
                }
                if any(value is not None for value in row[12:17])
                else None
            ),
        }

    @staticmethod
    def _flow_state(delta_per_second: float) -> str:
        if delta_per_second > 0.01:
            return "growing"
        if delta_per_second < -0.01:
            return "draining"
        return "stable"

    @classmethod
    def _operational_flow_queue(
        cls, item: Dict[str, Any], window_seconds: float
    ) -> Dict[str, Any]:
        arrivals = int(item["arrivals"])
        terminals = int(item["terminals"])
        ready = int(item["ready"])
        delta = (arrivals - terminals) / window_seconds
        return {
            "name": str(item["name"]),
            "arrival_per_second": arrivals / window_seconds,
            "terminal_per_second": terminals / window_seconds,
            "failure_per_second": int(item["failures"]) / window_seconds,
            "backlog_delta_per_second": delta,
            "state": cls._flow_state(delta),
            "ready": ready,
            "active": int(item["active"]),
            "oldest_ready_seconds": cls._optional_float(
                item.get("oldest_ready_seconds")
            ),
            "drain_seconds": ready / -delta if delta < 0 and ready else None,
        }

    @classmethod
    def _flow_stage(cls, name: str, p50: Any, p95: Any, maximum: Any) -> Dict[str, Any]:
        return {
            "name": name,
            "p50_seconds": cls._optional_float(p50),
            "p95_seconds": cls._optional_float(p95),
            "max_seconds": cls._optional_float(maximum),
        }

    @staticmethod
    def _operational_dag_stats_cte() -> str:
        last_update = (
            "COALESCE(ja.updated_on, j.completed_on, j.started_on, j.created_on)"
        )
        return f"""
            WITH job_stats AS (
                SELECT
                    j.dag_id,
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE j.state::text = 'created') AS created,
                    COUNT(*) FILTER (WHERE j.state::text = 'retry') AS retry,
                    COUNT(*) FILTER (WHERE j.state::text = 'active') AS active,
                    COUNT(*) FILTER (WHERE j.state::text = 'completed') AS completed,
                    COUNT(*) FILTER (WHERE j.state::text = 'skipped') AS skipped,
                    COUNT(*) FILTER (WHERE j.state::text = 'expired') AS expired,
                    COUNT(*) FILTER (WHERE j.state::text = 'cancelled') AS cancelled,
                    COUNT(*) FILTER (WHERE j.state::text = 'failed') AS failed,
                    ARRAY_AGG(DISTINCT j.name ORDER BY j.name) AS queues,
                    MAX({last_update}) AS last_updated_on,
                    COUNT(*) FILTER (WHERE
                        j.state::text IN ('created', 'retry') AND
                        EXTRACT(EPOCH FROM (NOW() - {last_update})) >
                            {OPERATIONAL_QUEUED_TOO_LONG_SECONDS}
                    ) AS queued_too_long,
                    COUNT(*) FILTER (WHERE
                        j.state::text = 'active' AND j.started_on IS NOT NULL AND
                        EXTRACT(EPOCH FROM (NOW() - j.started_on)) >
                            {OPERATIONAL_RUNNING_TOO_LONG_SECONDS}
                    ) AS running_too_long,
                    COUNT(*) FILTER (WHERE
                        j.state::text IN ('active', 'retry') AND
                        EXTRACT(EPOCH FROM (NOW() - {last_update})) >
                            {OPERATIONAL_STALE_UPDATE_SECONDS}
                    ) AS stale_update,
                    COUNT(*) FILTER (WHERE j.state::text = 'retry') AS retrying,
                    COUNT(*) FILTER (WHERE
                        j.state::text IN ('failed', 'expired', 'cancelled')
                    ) AS failed_attention,
                    COUNT(*) FILTER (WHERE
                        j.run_attempt_id IS NOT NULL AND
                        j.state::text IN (
                            'completed', 'skipped', 'failed', 'expired', 'cancelled'
                        ) AND (
                            ja.terminal_accepted IS FALSE OR (
                                ja.terminal_work_state IS NOT NULL AND
                                ja.terminal_work_state <> j.state::text
                            )
                        )
                    ) AS terminal_mismatch
                FROM {DEFAULT_SCHEMA}.job AS j
                LEFT JOIN {DEFAULT_SCHEMA}.job_attempt AS ja
                  ON ja.run_attempt_id = j.run_attempt_id
                GROUP BY j.dag_id
            )
        """

    @staticmethod
    def _operational_dag_attention_sql() -> Dict[str, str]:
        return {
            "queued_too_long": "(COALESCE(js.queued_too_long, 0) > 0)",
            "running_too_long": (
                "(COALESCE(js.running_too_long, 0) > 0 OR ("
                "LOWER(COALESCE(d.state, 'created')) = 'active' AND "
                "d.started_on IS NOT NULL AND EXTRACT(EPOCH FROM "
                f"(NOW() - d.started_on)) > {OPERATIONAL_RUNNING_TOO_LONG_SECONDS}))"
            ),
            "stale_update": (
                "(COALESCE(js.stale_update, 0) > 0 OR ("
                "LOWER(COALESCE(d.state, 'created')) IN ('active', 'retry') AND "
                "EXTRACT(EPOCH FROM (NOW() - GREATEST(d.updated_on, "
                "COALESCE(js.last_updated_on, d.updated_on)))) > "
                f"{OPERATIONAL_STALE_UPDATE_SECONDS}))"
            ),
            "retrying": (
                "(LOWER(COALESCE(d.state, 'created')) = 'retry' OR "
                "COALESCE(js.retrying, 0) > 0)"
            ),
            "failed": (
                "(LOWER(COALESCE(d.state, 'created')) IN "
                "('failed', 'expired', 'cancelled') OR "
                "COALESCE(js.failed_attention, 0) > 0)"
            ),
            "terminal_mismatch": "(COALESCE(js.terminal_mismatch, 0) > 0)",
        }

    @staticmethod
    def _operational_dag_order_sql(sort: str, attention_sql: Dict[str, str]) -> str:
        if sort == "newest":
            return "ORDER BY d.created_on DESC, d.id"
        if sort == "oldest":
            return "ORDER BY d.created_on ASC, d.id"
        if sort == "updated":
            return (
                "ORDER BY GREATEST(d.updated_on, "
                "COALESCE(js.last_updated_on, d.updated_on)) DESC, d.id"
            )
        return f"""
            ORDER BY CASE
                WHEN {attention_sql['terminal_mismatch']} THEN 0
                WHEN {attention_sql['failed']} THEN 1
                WHEN {attention_sql['stale_update']} THEN 2
                WHEN {attention_sql['running_too_long']} THEN 3
                WHEN {attention_sql['queued_too_long']} THEN 4
                WHEN {attention_sql['retrying']} THEN 5
                ELSE 6
            END,
            d.created_on DESC,
            d.id
        """

    @classmethod
    def _operational_dag_from_row(cls, row: Sequence[Any]) -> Dict[str, Any]:
        state = str(row[2])
        attention = []

        def add_attention(code: str, severity: str, count: int) -> None:
            attention.append(
                {
                    "code": code,
                    "severity": severity,
                    "count": count,
                }
            )

        if int(row[27]) > 0:
            add_attention("TERMINAL_MISMATCH", "bad", int(row[27]))
        failed_count = int(row[26])
        if state in {"failed", "expired", "cancelled"}:
            failed_count = max(1, failed_count)
        if failed_count > 0:
            add_attention("FAILED", "bad", failed_count)
        if int(row[24]) > 0:
            add_attention("STALE_UPDATE", "bad", int(row[24]))
        if int(row[23]) > 0:
            add_attention("RUNNING_TOO_LONG", "warning", int(row[23]))
        if int(row[22]) > 0:
            add_attention("QUEUED_TOO_LONG", "warning", int(row[22]))
        retry_count = int(row[25])
        if state == "retry":
            retry_count = max(1, retry_count)
        if retry_count > 0:
            add_attention("RETRYING", "warning", retry_count)
        return {
            "id": str(row[0]),
            "name": str(row[1]),
            "state": state,
            "planner": row[3],
            "priority": int(row[4]),
            "task_count": int(row[5]),
            "created_at": cls._iso_timestamp(row[6]),
            "started_at": cls._iso_timestamp(row[7]),
            "completed_at": cls._iso_timestamp(row[8]),
            "updated_at": cls._iso_timestamp(row[9]),
            "age_seconds": float(row[10] or 0.0),
            "last_update_age_seconds": float(row[11] or 0.0),
            "jobs": {
                "total": int(row[12]),
                "created": int(row[13]),
                "retry": int(row[14]),
                "active": int(row[15]),
                "completed": int(row[16]),
                "skipped": int(row[17]),
                "expired": int(row[18]),
                "cancelled": int(row[19]),
                "failed": int(row[20]),
            },
            "queues": [str(queue) for queue in row[21]],
            "attention": attention,
        }

    @staticmethod
    def _iso_timestamp(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

    @staticmethod
    def _seconds_since(value: Any) -> float:
        if not isinstance(value, datetime):
            return 0.0
        current = datetime.now(value.tzinfo or timezone.utc)
        return max(0.0, (current - value).total_seconds())

    def _job_payload(self, node: WorkInfo, owner: WorkInfo) -> dict:
        payload = node.model_dump(mode="json")
        organization = owner._organization_id
        payload['organization_id'] = str(organization) if organization else None
        return payload

    async def create_job(self, work_info: WorkInfo) -> bool:
        try:
            async with self._pool.acquire() as conn, conn.transaction():
                jobs = [self._job_payload(work_info, work_info)]
                await bind_agent_models(
                    conn, jobs, fabric_group_id=work_info.routing_fabric_group_id
                )
                row = await conn.fetchrow(
                    insert_jobs(DEFAULT_SCHEMA),
                    Jsonb(jobs),
                )
        except Exception as error:
            self.logger.error(f"Error creating job: {error}")
            return False
        return row is not None

    async def delete_job(self, job_id: str) -> bool:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                DELETE FROM {DEFAULT_SCHEMA}.job
                WHERE id = %s::uuid
                RETURNING id
                """,
                job_id,
            )
        return row is not None

    async def update_job_state(
        self,
        job_id: str,
        state: WorkState,
        output: Optional[Dict] = None,
        started_on: Optional[datetime] = None,
        completed_on: Optional[datetime] = None,
    ) -> bool:
        fields = ["state = %s"]
        params: list[Any] = [state.value]
        if output is not None:
            fields.append("output = %s")
            params.append(Jsonb(output))
        if started_on is not None:
            fields.append("started_on = %s")
            params.append(started_on)
        if completed_on is not None:
            fields.append("completed_on = %s")
            params.append(completed_on)
        params.append(job_id)
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE {DEFAULT_SCHEMA}.job
                SET {', '.join(fields)}
                WHERE id = %s::uuid
                RETURNING id
                """,
                *params,
            )
        return row is not None

    async def update_job_metadata(
        self,
        job_id: str,
        queue_name: str,
        metadata_updates: Dict[str, Any],
    ) -> bool:
        if not metadata_updates:
            return False
        for field_name in metadata_updates:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field_name):
                raise ValueError(f"Invalid job metadata field: {field_name!r}")
        fields = [f"{field_name} = %s" for field_name in metadata_updates]
        params = [Jsonb(value) for value in metadata_updates.values()]
        params.extend((queue_name, job_id))
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE {DEFAULT_SCHEMA}.job
                SET {', '.join(fields)}
                WHERE name = %s AND id = %s::uuid
                RETURNING id
                """,
                *params,
            )
        return row is not None

    async def mark_jobs_as_active(self, job_ids: List[str], job_name: str) -> int:
        if not job_ids:
            return 0
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                mark_as_active_jobs(DEFAULT_SCHEMA, job_name, job_ids)
            )
        return len(rows)

    async def _job_ids_by_queue(
        self, conn: Any, job_ids: Sequence[str]
    ) -> dict[str, list[str]]:
        rows = await conn.fetch(
            f"""
            SELECT name, array_agg(id)
            FROM {DEFAULT_SCHEMA}.job
            WHERE id = ANY(%s::uuid[])
            GROUP BY name
            """,
            list(job_ids),
        )
        return {
            str(name): [str(job_id) for job_id in queue_job_ids]
            for name, queue_job_ids in rows
        }

    async def complete_jobs(
        self, job_ids: List[str], output: Optional[Dict] = None
    ) -> int:
        if not job_ids:
            return 0
        count = 0
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                grouped = await self._job_ids_by_queue(conn, job_ids)
                for queue_name, queue_job_ids in grouped.items():
                    value = await conn.fetchval(
                        complete_jobs_by_id(
                            DEFAULT_SCHEMA,
                            queue_name,
                            queue_job_ids,
                            output,
                        )
                    )
                    count += int(value or 0)
        return count

    async def fail_jobs(self, job_ids: List[str], error_message: str) -> int:
        if not job_ids:
            return 0
        count = 0
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                grouped = await self._job_ids_by_queue(conn, job_ids)
                for queue_name, queue_job_ids in grouped.items():
                    row = await conn.fetchrow(
                        fail_jobs_by_id(
                            DEFAULT_SCHEMA,
                            queue_name,
                            queue_job_ids,
                            {"error": error_message},
                        )
                    )
                    count += int(row[0] if row else 0)
        return count

    async def cancel_jobs(self, job_ids: List[str]) -> int:
        if not job_ids:
            return 0
        count = 0
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                grouped = await self._job_ids_by_queue(conn, job_ids)
                for queue_name, queue_job_ids in grouped.items():
                    value = await conn.fetchval(
                        cancel_jobs(
                            DEFAULT_SCHEMA,
                            queue_name,
                            queue_job_ids,
                        )
                    )
                    count += int(value or 0)
        return count

    async def resume_jobs(self, job_ids: List[str]) -> int:
        if not job_ids:
            return 0
        count = 0
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                grouped = await self._job_ids_by_queue(conn, job_ids)
                for queue_name, queue_job_ids in grouped.items():
                    value = await conn.fetchval(
                        resume_jobs(
                            DEFAULT_SCHEMA,
                            queue_name,
                            queue_job_ids,
                        )
                    )
                    count += int(value or 0)
        return count

    async def get_dag_by_id(self, dag_id: str) -> Optional[QueryPlan]:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(load_dag(DEFAULT_SCHEMA, dag_id))
        return QueryPlan.model_validate(row[0]) if row else None

    async def get_active_dag_ids(self, dag_ids: List[str]) -> Set[str]:
        if not dag_ids:
            return set()
        query = f"""
            SELECT id FROM {DEFAULT_SCHEMA}.dag
            WHERE id = ANY(%s::uuid[]) AND state = 'active'
        """
        params = (dag_ids,)
        if self.dag_owner is not None:
            query += """ AND run_owner = %s AND run_lease_expires_at > statement_timestamp()
                AND (id, owner_epoch) IN (SELECT * FROM unnest(%s::uuid[], %s::bigint[]))"""
            params += (
                self.dag_owner,
                dag_ids,
                [self.dag_epochs.get(i) for i in dag_ids],
            )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return {str(row[0]) for row in rows}

    async def get_job_priorities(self, job_ids: List[str]) -> Dict[str, int]:
        if not job_ids:
            return {}
        query = f"""
            SELECT id, priority FROM {DEFAULT_SCHEMA}.job
            WHERE id = ANY(%s::uuid[])
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, job_ids)
        return {str(row[0]): int(row[1]) for row in rows}

    async def _admission_rows(
        self,
        *,
        subscribed_queues: frozenset[str] | None,
        limit: int,
        sla_interval_seconds: int,
        excluded_dag_ids: Sequence[str],
        hydrate: bool,
    ) -> list[tuple]:
        validate_queue_scope(subscribed_queues)
        if limit <= 0:
            return []
        owner_arg = ", %s::text" if self.dag_owner is not None else ""
        candidates = f"""
            SELECT candidate.dag_id, candidate.serialized_dag, candidate.admission_rank
            FROM {DEFAULT_SCHEMA}.admission_candidate_dags(
                %s::text[], %s, %s, %s::uuid[]{owner_arg}
            ) WITH ORDINALITY AS candidate(dag_id, serialized_dag, admission_rank)
        """
        query = candidates + " ORDER BY candidate.admission_rank"
        if hydrate:
            # Both functions see the ranked IDs and queue guards in the same snapshot.
            # Keep plans and jobs in separate rows so a large DAG stays streamable.
            query = f"""
                WITH candidates AS MATERIALIZED ({candidates})
                SELECT c.dag_id, c.serialized_dag, row_number() OVER (
                    ORDER BY EXISTS (
                        SELECT FROM {DEFAULT_SCHEMA}.job j
                        WHERE j.dag_id = c.dag_id AND j.state IN ('created', 'retry')
                          AND j.start_after <= CURRENT_TIMESTAMP
                          AND (j.lease_expires_at IS NULL OR j.lease_expires_at <= CURRENT_TIMESTAMP)
                    ) DESC, c.admission_rank
                ), NULL::json
                FROM candidates c
                UNION ALL
                SELECT jobs.dag_id, NULL::jsonb, NULL::bigint, jobs.job
                FROM {DEFAULT_SCHEMA}.hydrate_frontier_jobs(
                    ARRAY(SELECT dag_id FROM candidates)
                ) AS jobs
                WHERE EXISTS (SELECT FROM candidates)
            """
        async with self._pool.acquire() as conn:
            return await conn.fetch(
                query,
                None if subscribed_queues is None else sorted(subscribed_queues),
                limit,
                max(1, int(sla_interval_seconds)),
                list(excluded_dag_ids),
                *((self.dag_owner,) if self.dag_owner is not None else ()),
            )

    async def discover_admission_candidates(
        self,
        *,
        subscribed_queues: frozenset[str] | None,
        limit: int,
        sla_interval_seconds: int,
        excluded_dag_ids: Sequence[str] = (),
    ) -> List[Tuple[str, Dict]]:
        """Return eligible DAGs in durable admission order."""
        rows = await self._admission_rows(
            subscribed_queues=subscribed_queues,
            limit=limit,
            sla_interval_seconds=sla_interval_seconds,
            excluded_dag_ids=excluded_dag_ids,
            hydrate=False,
        )
        return [(str(row[0]), row[1]) for row in rows]

    async def load_admission_batch(
        self,
        *,
        subscribed_queues: frozenset[str] | None,
        limit: int,
        sla_interval_seconds: int,
        excluded_dag_ids: Sequence[str] = (),
    ) -> list[tuple[str, dict, list[dict]]]:
        """Read the ranked plans and their frontier jobs in one SQL snapshot."""
        rows = await self._admission_rows(
            subscribed_queues=subscribed_queues,
            limit=limit,
            sla_interval_seconds=sla_interval_seconds,
            excluded_dag_ids=excluded_dag_ids,
            hydrate=True,
        )
        ranked = []
        jobs_by_dag: dict[str, list[dict]] = {}
        for dag_id, plan, rank, job in rows:
            dag_id = str(dag_id)
            if rank is None:
                jobs_by_dag.setdefault(dag_id, []).append(job)
            else:
                ranked.append((rank, dag_id, plan))
        return [
            (dag_id, plan, jobs_by_dag.get(dag_id, []))
            for _, dag_id, plan in sorted(ranked)
        ]

    async def load_hydratable_jobs(
        self, dag_ids: List[str], *, subscribed_queues: frozenset[str] | None
    ) -> List[Tuple[str, Dict]]:
        scope = dag_queue_predicate(DEFAULT_SCHEMA, "d", subscribed_queues)
        if not dag_ids:
            return []
        requested_ids = (
            "%s::uuid[]"
            if subscribed_queues is None
            else f"""ARRAY(
            SELECT d.id FROM {DEFAULT_SCHEMA}.dag d
            WHERE d.id = ANY(%s::uuid[]) AND ({scope})
        )"""
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT dag_id, job
                FROM {DEFAULT_SCHEMA}.hydrate_frontier_jobs({requested_ids})
                """,
                dag_ids,
            )
        return [(str(row[0]), row[1]) for row in rows]

    async def release_expired_leases(self, limit: int = 1000) -> int:
        async with self._pool.acquire() as conn:
            value = await conn.fetchval(
                f"SELECT {DEFAULT_SCHEMA}.release_expired_leases(%s)", limit
            )
        return int(value or 0)

    @staticmethod
    def _recovery_start_after(
        *, retry_delay: int, retry_backoff: bool, retry_count: int
    ) -> datetime:
        now = datetime.now(timezone.utc)
        if not retry_backoff:
            return now + timedelta(seconds=retry_delay)
        factor = 2 ** min(16, retry_count + 1) / 2
        delay = retry_delay * factor
        return now + timedelta(seconds=delay + delay * random.random())

    async def recover_expired_run_leases(
        self, *, subscribed_queues: frozenset[str] | None, limit: int = 1000
    ) -> list[RecoveredRunLease]:
        validate_queue_scope(subscribed_queues)
        recovered: list[RecoveredRunLease] = []
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    f"""
                    SELECT id, name, dag_id, previous_state, retry_count,
                           retry_limit, retry_delay, retry_backoff, start_after,
                           run_owner, run_attempt_id, run_lease_expires_at
                    FROM {DEFAULT_SCHEMA}.claim_expired_run_leases(%s::text[], %s)
                    """,
                    None if subscribed_queues is None else sorted(subscribed_queues),
                    int(limit),
                )
                for row in rows:
                    job_id = str(row[0])
                    dag_id = str(row[2]) if row[2] is not None else None
                    retry_count = int(row[4])
                    retry_limit = int(row[5])
                    previous_owner = row[9]
                    attempt_id = str(row[10])
                    reason = Jsonb(
                        {
                            "recovery": {
                                "reason_code": "RUN_LEASE_EXPIRED",
                                "previous_run_owner": previous_owner,
                                "previous_run_attempt_id": attempt_id,
                            }
                        }
                    )
                    winner = await conn.fetchval(
                        f"""SELECT output FROM {DEFAULT_SCHEMA}.job
                            WHERE id=%s AND sandbox->>'published'=%s""",
                        job_id,
                        attempt_id,
                    )
                    if winner is not None:
                        start_after = None
                        updated = await conn.fetchrow(
                            f"""UPDATE {DEFAULT_SCHEMA}.job SET state='completed',completed_on=now(),
                                output=%s,lease_owner=NULL,lease_expires_at=NULL,
                                run_owner=NULL,run_lease_expires_at=NULL
                                WHERE id=%s AND run_attempt_id=%s AND state='active'
                                  AND run_owner=%s AND run_lease_expires_at<=now()
                                RETURNING id, dag_id, CASE WHEN data ?|
                                    ARRAY['event_binding','event_credential_id'] THEN data END""",
                            Jsonb(winner),
                            job_id,
                            attempt_id,
                            previous_owner,
                        )
                        if updated and self.event_bus_enabled and updated[2]:
                            from marie.events.emissions import emit_workflow_completion

                            await emit_workflow_completion(
                                conn, row[1], job_id, updated[1], updated[2], winner
                            )
                        recovered_state = "completed"
                    elif retry_count < retry_limit:
                        start_after = self._recovery_start_after(
                            retry_delay=int(row[6] or 0),
                            retry_backoff=bool(row[7]),
                            retry_count=retry_count,
                        )
                        updated = await conn.fetchrow(
                            f"""
                            UPDATE {DEFAULT_SCHEMA}.job
                            SET state = 'retry', start_after = %s,
                                completed_on = NULL, output = %s,
                                lease_owner = NULL, lease_expires_at = NULL,
                                run_owner = NULL, run_attempt_id = NULL,
                                run_lease_expires_at = NULL
                            WHERE id = %s::uuid AND state = 'active'
                              AND run_owner = %s
                              AND run_attempt_id = %s::uuid
                              AND run_lease_expires_at <= now()
                            RETURNING id
                            """,
                            start_after,
                            reason,
                            job_id,
                            previous_owner,
                            attempt_id,
                        )
                        recovered_state = "retry"
                    else:
                        start_after = None
                        updated = await conn.fetchrow(
                            f"""
                            UPDATE {DEFAULT_SCHEMA}.job
                            SET state = 'failed', completed_on = now(), output = %s,
                                lease_owner = NULL, lease_expires_at = NULL,
                                run_lease_expires_at = NULL
                            WHERE id = %s::uuid AND state = 'active'
                              AND run_owner = %s
                              AND run_attempt_id = %s::uuid
                              AND run_lease_expires_at <= now()
                            RETURNING id
                            """,
                            reason,
                            job_id,
                            previous_owner,
                            attempt_id,
                        )
                        recovered_state = "failed"
                    if updated is None:
                        continue
                    await conn.execute(
                        f"""
                        UPDATE {DEFAULT_SCHEMA}.job_attempt
                        SET attempt_state = %s, recovery_at = NOW(),
                            recovery_state = %s,
                            recovery_reason = 'RUN_LEASE_EXPIRED', updated_on = NOW()
                        WHERE run_attempt_id = %s::uuid
                        """,
                        f"recovered_{recovered_state}",
                        recovered_state,
                        attempt_id,
                    )
                    recovered.append(
                        RecoveredRunLease(
                            id=job_id,
                            name=row[1],
                            previous_state=row[3],
                            recovered_state=recovered_state,
                            dag_id=dag_id,
                            retry_count=retry_count,
                            retry_limit=retry_limit,
                            start_after=start_after,
                            previous_run_owner=previous_owner,
                            previous_run_attempt_id=attempt_id,
                        )
                    )
        return recovered

    async def load_dag_and_jobs(
        self, dag_id: str, *, subscribed_queues: frozenset[str] | None
    ) -> Tuple[Optional[Dict], List[Tuple[str, Dict]]]:
        scope = dag_queue_predicate(DEFAULT_SCHEMA, "d", subscribed_queues)
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                dag_row = await conn.fetchrow(
                    f"""
                    SELECT h.dag_id, h.serialized_dag
                    FROM {DEFAULT_SCHEMA}.hydrate_frontier_dags() h
                    JOIN {DEFAULT_SCHEMA}.dag d ON d.id = h.dag_id
                    WHERE d.id = %s::uuid AND ({scope})
                    """,
                    dag_id,
                )
                if dag_row is None:
                    return None, []
                rows = await conn.fetch(
                    f"""
                    SELECT dag_id, job
                    FROM {DEFAULT_SCHEMA}.hydrate_frontier_jobs(
                        ARRAY[%s]::uuid[]
                    )
                    """,
                    dag_id,
                )
        return dag_row[1], [(str(row[0]), row[1]) for row in rows]

    async def get_sensor_job_state(
        self, dag_id: str, sensor_id: str, run_key: str | None, queue: str | None
    ) -> str | None:
        """Confirm an occurrence against the durable DAG and all of its children."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""SELECT d.state::text, (%s::text IS NULL OR d.submission_name = %s)
                    AND EXISTS (SELECT 1 FROM {DEFAULT_SCHEMA}.job j WHERE j.dag_id=d.id)
                    AND NOT EXISTS (SELECT 1 FROM {DEFAULT_SCHEMA}.job j WHERE j.dag_id=d.id
                        AND (j.name IS DISTINCT FROM d.submission_name
                            OR j.data->>'sensor_id' IS DISTINCT FROM %s
                            OR j.data->>'run_key' IS DISTINCT FROM %s))
                    FROM {DEFAULT_SCHEMA}.dag d WHERE d.id=%s::uuid""",
                queue,
                queue,
                sensor_id,
                run_key,
                dag_id,
            )
        if row is None:
            return None
        if not row[1]:
            raise ValueError('Sensor submission ID belongs to a different occurrence')
        return row[0]

    async def get_dag_queue_identity(
        self, dag_id: str
    ) -> tuple[str | None, bool] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT d.submission_name,
                    COALESCE(d.submission_name <> '', false)
                    AND EXISTS (SELECT 1 FROM {DEFAULT_SCHEMA}.job child WHERE child.dag_id=d.id)
                    AND NOT EXISTS (SELECT 1 FROM {DEFAULT_SCHEMA}.job child
                        WHERE child.dag_id=d.id AND child.name IS DISTINCT FROM d.submission_name)
                FROM {DEFAULT_SCHEMA}.dag d WHERE d.id=%s::uuid
            """,
                dag_id,
            )
        return (row[0], bool(row[1])) if row else None

    async def mark_dag_as_active(
        self, dag_id: str, *, subscribed_queues: frozenset[str] | None
    ) -> bool:
        validate_queue_scope(subscribed_queues)
        if self.dag_owner is not None:
            async with self._pool.acquire() as conn:
                epoch = await conn.fetchval(
                    f"SELECT {DEFAULT_SCHEMA}.claim_dag(%s, %s, %s, make_interval(secs => %s), %s)",
                    dag_id,
                    (
                        sorted(subscribed_queues)
                        if subscribed_queues is not None
                        else None
                    ),
                    self.dag_owner,
                    self.dag_ttl_seconds,
                    self.event_bus_enabled,
                )
            if epoch is not None:
                self.dag_epochs[dag_id] = epoch
            return epoch is not None
        args = (
            (dag_id,)
            if subscribed_queues is None
            else (dag_id, sorted(subscribed_queues))
        )
        publish_events = self.event_bus_enabled
        async with self._pool.acquire() as conn:
            autocommit = conn.idle_autocommit
            transaction = nullcontext if autocommit else conn.transaction
            for confirm_started in (True, False):
                async with transaction():
                    admission = await conn.fetchval(
                        mark_as_active_dag(
                            DEFAULT_SCHEMA,
                            restricted=subscribed_queues is not None,
                            publish_started=publish_events,
                            confirm_started=confirm_started,
                        ),
                        *args,
                    )
                    if confirm_started and admission is None:
                        if autocommit:
                            continue
                        # Release any row lock left by a failed shared recheck
                        # before retrying under the exclusive admission guard.
                        raise psycopg.Rollback()
                    return admission is not None
        return False

    async def renew_dag_claims(
        self, claims: dict[str, int], queues: frozenset[str] | None
    ) -> set[str]:
        """Renew resident generations and retain ownership of suspended continuations."""
        scope = sorted(queues) if queues is not None else None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""WITH claims AS MATERIALIZED (
                    SELECT * FROM unnest(%s::uuid[], %s::bigint[]) AS claim(id, epoch)
                ), renewed AS (
                    UPDATE {DEFAULT_SCHEMA}.dag d
                    SET run_lease_expires_at=clock_timestamp()+make_interval(secs => %s)
                    WHERE d.run_owner=%s AND d.run_lease_expires_at > clock_timestamp()
                      AND d.state IN ('created','active','suspended')
                      AND (%s::text[] IS NULL OR d.submission_name=ANY(%s::text[]))
                      AND (d.state IN ('created','suspended') OR EXISTS
                          (SELECT FROM claims c WHERE c.id=d.id AND c.epoch=d.owner_epoch))
                    RETURNING d.id, d.owner_epoch, d.state
                ) SELECT r.id FROM renewed r JOIN claims c ON c.id=r.id AND c.epoch=r.owner_epoch
                  WHERE r.state='active'""",
                list(claims),
                list(claims.values()),
                self.dag_ttl_seconds,
                self.dag_owner,
                scope,
                scope,
            )
        return {str(row[0]) for row in rows}

    async def resolve_abandoned_dags(self, queues: frozenset[str] | None) -> None:
        """Finish DAGs whose owner disappeared after their last job transition."""
        validate_queue_scope(queues)
        scope = sorted(queues) if queues is not None else None
        async with self._pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                f"""SELECT d.id FROM {DEFAULT_SCHEMA}.dag d WHERE d.state='active'
                AND (d.run_owner IS NULL OR d.run_lease_expires_at <= clock_timestamp())
                AND (%s::text[] IS NULL OR d.submission_name=ANY(%s::text[]))
                AND NOT EXISTS (SELECT FROM {DEFAULT_SCHEMA}.job j WHERE j.dag_id=d.id AND j.state='active')
                AND (EXISTS (SELECT FROM {DEFAULT_SCHEMA}.job j WHERE j.dag_id=d.id
                            AND j.state IN ('failed','expired','cancelled'))
                    OR NOT EXISTS (SELECT FROM {DEFAULT_SCHEMA}.job j WHERE j.dag_id=d.id
                        AND j.state IN ('created','retry') AND NOT EXISTS (
                            SELECT FROM {DEFAULT_SCHEMA}.job_dependencies dep
                            JOIN {DEFAULT_SCHEMA}.job p ON p.id=dep.depends_on_id AND p.name=dep.depends_on_name
                            WHERE dep.job_id=j.id AND dep.job_name=j.name AND p.state NOT IN ('completed','skipped'))))
                ORDER BY d.run_lease_expires_at NULLS FIRST, d.id LIMIT 32 FOR NO KEY UPDATE OF d SKIP LOCKED""",
                scope,
                scope,
            )
            for (dag_id,) in rows:
                epoch = await conn.fetchval(
                    f"SELECT {DEFAULT_SCHEMA}.claim_dag(%s,%s,%s,make_interval(secs => %s),%s)",
                    dag_id,
                    scope,
                    self.dag_owner,
                    self.dag_ttl_seconds,
                    self.event_bus_enabled,
                )
                if epoch is not None:
                    state = await conn.fetchval(
                        f"SELECT {DEFAULT_SCHEMA}.resolve_owned_dag(%s,%s,%s,%s)",
                        dag_id,
                        self.dag_owner,
                        epoch,
                        self.event_bus_enabled,
                    )
                    if state == "failed":
                        await conn.fetchval(
                            cancel_pending_jobs_for_dag(
                                DEFAULT_SCHEMA,
                                str(dag_id),
                                {
                                    "on_complete": "failed",
                                    "cancel_reason": "dag_failed",
                                    "terminal_dag_state": state,
                                },
                            )
                        )

    async def dispatch_admission(
        self, job_id: str, owner: str, attempt_id: str
    ) -> DispatchAdmission | None:
        """Check both leases and fence retries against a weaker delivery protocol."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""SELECT j.sandbox IS NOT NULL, j.data->'metadata'->>'ref_type',
                       j.data#>>'{{metadata,op_params,workload}}'
                FROM {DEFAULT_SCHEMA}.job j JOIN {DEFAULT_SCHEMA}.dag d ON d.id=j.dag_id
                WHERE j.id=%s AND j.run_owner=%s AND j.run_attempt_id=%s AND j.state='active'
                  AND j.run_lease_expires_at > clock_timestamp() AND d.state='active'
                  AND d.run_owner=j.run_owner AND d.owner_epoch=j.dag_owner_epoch
                  AND d.run_lease_expires_at > clock_timestamp()""",
                job_id,
                owner,
                attempt_id,
            )
        if row is None:
            return None
        sandboxed, ref_type, workload = row.values() if isinstance(row, dict) else row
        return DispatchAdmission(
            requires_claim=sandboxed or requires_agent_claim(ref_type, workload),
            reserve=partial(
                AttemptStore(DEFAULT_SCHEMA).reserve,
                self._pool,
                job_id,
                attempt_id,
                owner,
            ),
        )

    async def lease_jobs(
        self, job_ids: List[str], owner: str, ttl_seconds: int, job_name: str
    ) -> set[str]:
        if not job_ids:
            return set()
        owner_guard = ", true" if self.dag_owner is not None else ""
        query = f"""
            SELECT unnest({DEFAULT_SCHEMA}.lease_jobs_by_id(
                %s::uuid[], %s::interval, %s, %s{owner_guard}
            ))
        """
        params = (
            list(dict.fromkeys(str(item) for item in job_ids)),
            f"{int(ttl_seconds)} seconds",
            owner,
            job_name,
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return {str(row[0]) for row in rows if row[0] is not None}

    async def extend_run_lease(
        self,
        job_ids: List[str],
        owner: str,
        run_attempt_id: str,
        extend_seconds: int,
    ) -> set[str]:
        if not job_ids:
            return set()
        query = f"""
            SELECT unnest({DEFAULT_SCHEMA}.extend_run_lease(
                %s::uuid[], %s, %s::uuid, %s::interval
            ))
        """
        params = (
            list(dict.fromkeys(str(item) for item in job_ids)),
            owner,
            run_attempt_id,
            f"{int(extend_seconds)} seconds",
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return {str(row[0]) for row in rows if row[0] is not None}

    async def release_lease(self, job_ids: List[str], owner: str) -> set[str]:
        if not job_ids:
            return set()
        query = f"SELECT unnest({DEFAULT_SCHEMA}.release_lease(%s::uuid[], %s))"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, job_ids, owner)
        return {str(row[0]) for row in rows}

    async def defer_leased_job(
        self,
        *,
        job_id: str,
        owner: str,
        delay_seconds: float,
    ) -> bool:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE {DEFAULT_SCHEMA}.job
                SET start_after = NOW() + %s::interval,
                    lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE id = %s::uuid
                  AND state IN ('created', 'retry')
                  AND lease_owner = %s
                RETURNING id
                """,
                f"{delay_seconds} seconds",
                job_id,
                owner,
            )
        return row is not None

    async def activate_from_lease(
        self,
        job_ids: List[str],
        owner: str,
        run_ttl_seconds: int,
        gateway_instance_id: str | None = None,
        run_attempt_ids: Dict[str, str] | None = None,
    ) -> dict[str, str]:
        if not job_ids:
            return {}
        if run_attempt_ids is None:
            placeholders = "%s::uuid[], %s, %s::interval, %s"
            params = (
                job_ids,
                owner,
                f"{run_ttl_seconds} seconds",
                gateway_instance_id,
            )
        else:
            placeholders = "%s::uuid[], %s::uuid[], %s, %s::interval, %s"
            params = (
                job_ids,
                [run_attempt_ids[job_id] for job_id in job_ids],
                owner,
                f"{run_ttl_seconds} seconds",
                gateway_instance_id,
            )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT job_id, run_attempt_id
                FROM {DEFAULT_SCHEMA}.activate_from_lease(
                    {placeholders}
                )
                """,
                *params,
            )
        return {str(row[0]): str(row[1]) for row in rows}

    async def record_job_attempt_terminal(
        self,
        *,
        job_id: str,
        job_name: str,
        dag_id: str,
        run_owner: str,
        run_attempt_id: str,
        scheduler_lease_owner: str,
        gateway_instance_id: str | None,
        terminal_status: str,
        terminal_work_state: str | None,
        source: str,
        accepted: bool,
        reject_reason: str | None = None,
    ) -> None:
        attempt_state = terminal_work_state or (
            "terminal_rejected" if not accepted else terminal_status.lower()
        )
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            transaction_started = time.perf_counter()
            async with conn.transaction():
                sql_started = time.perf_counter()
                row = await conn.fetchrow(
                    f"""
                    UPDATE {DEFAULT_SCHEMA}.job_attempt
                    SET attempt_state = CASE
                            WHEN (terminal_accepted IS TRUE OR recovery_at IS NOT NULL)
                                 AND %s IS FALSE
                            THEN attempt_state ELSE %s
                        END,
                        terminal_at = COALESCE(terminal_at, NOW()),
                        terminal_status = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_status ELSE %s
                        END,
                        terminal_work_state = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_work_state ELSE %s
                        END,
                        terminal_source = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_source ELSE %s
                        END,
                        terminal_gateway_instance_id = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_gateway_instance_id ELSE %s
                        END,
                        terminal_scheduler_lease_owner = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_scheduler_lease_owner ELSE %s
                        END,
                        terminal_accepted = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN TRUE ELSE %s
                        END,
                        terminal_reject_reason = CASE
                            WHEN terminal_accepted IS TRUE AND %s IS FALSE
                            THEN terminal_reject_reason ELSE %s
                        END,
                        updated_on = NOW()
                    WHERE run_attempt_id = %s::uuid
                    RETURNING run_attempt_id
                    """,
                    accepted,
                    attempt_state,
                    accepted,
                    terminal_status,
                    accepted,
                    terminal_work_state,
                    accepted,
                    source,
                    accepted,
                    gateway_instance_id,
                    accepted,
                    scheduler_lease_owner,
                    accepted,
                    accepted,
                    accepted,
                    reject_reason,
                    run_attempt_id,
                )
                updated_existing = row is not None
                if row is None:
                    await conn.execute(
                        f"""
                        INSERT INTO {DEFAULT_SCHEMA}.job_attempt (
                            run_attempt_id, job_id, job_name, dag_id, run_owner,
                            scheduler_lease_owner, gateway_instance_id, attempt_state,
                            terminal_at, terminal_status, terminal_work_state,
                            terminal_source, terminal_gateway_instance_id,
                            terminal_scheduler_lease_owner, terminal_accepted,
                            terminal_reject_reason, metadata, updated_on
                        )
                        VALUES (
                            %s::uuid, %s::uuid, %s, %s::uuid, %s, %s, %s, %s,
                            NOW(), %s, %s, %s, %s, %s, %s, %s,
                            jsonb_build_object('missing_activation_audit', TRUE), NOW()
                        )
                        ON CONFLICT (run_attempt_id) DO NOTHING
                        """,
                        run_attempt_id,
                        job_id,
                        job_name,
                        dag_id,
                        run_owner,
                        scheduler_lease_owner,
                        gateway_instance_id,
                        attempt_state,
                        terminal_status,
                        terminal_work_state,
                        source,
                        gateway_instance_id,
                        scheduler_lease_owner,
                        accepted,
                        reject_reason,
                    )
                sql_ms = (time.perf_counter() - sql_started) * 1000.0
            transaction_ms = (time.perf_counter() - transaction_started) * 1000.0
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="attempt_terminal_audit",
            job_id=job_id,
            dag_id=dag_id,
            run_attempt_id=run_attempt_id,
            accepted=accepted,
            updated_existing=updated_existing,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=max(0.0, transaction_ms - sql_ms),
            autocommit=False,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )

    async def transition_job_attempt_terminal(
        self,
        *,
        job_id: str,
        queue_name: str,
        dag_id: str,
        run_owner: str,
        run_attempt_id: str,
        scheduler_lease_owner: str,
        gateway_instance_id: str | None,
        terminal_status: str,
        source: str,
        output_metadata: Optional[dict] = None,
        allow_retry: bool = True,
        schema: str = DEFAULT_SCHEMA,
        connection: AsyncPostgresConnection | None = None,
    ) -> tuple[bool, Optional[str]]:
        emit_events = terminal_status == "SUCCEEDED" and self.event_bus_enabled
        returning_event = (
            ", job.dag_id, CASE WHEN job.data ?| ARRAY['event_binding','event_credential_id'] "
            "THEN job.data END AS event_input, "
            "CASE WHEN job.sandbox IS NOT NULL "
            "THEN job.output END AS sandbox_output"
            if emit_events
            else ""
        )
        select_event = (
            ", (SELECT dag_id FROM transitioned), (SELECT event_input FROM transitioned)"
            ", (SELECT sandbox_output FROM transitioned)"
            if emit_events
            else ""
        )
        if terminal_status == "SUCCEEDED":
            transition_ctes = f"""
                transitioned AS (
                    UPDATE {schema}.job AS job
                    SET completed_on = NOW(),
                        state = %s::{schema}.job_state,
                        output = CASE WHEN job.sandbox IS NULL THEN %s::jsonb ELSE job.output END,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        run_owner = NULL,
                        run_lease_expires_at = NULL
                    WHERE (job.sandbox IS NULL OR job.sandbox->>'published'=job.run_attempt_id::text)
                      AND job.name = %s
                      AND job.id = %s::uuid
                      AND job.state = %s::{schema}.job_state
                      AND job.run_owner = %s
                      AND job.run_attempt_id = %s::uuid
                    RETURNING job.state::text AS final_state{returning_event}
                )
            """
            transition_params: tuple[Any, ...] = (
                WorkState.COMPLETED.value,
                Jsonb({"on_complete": "done", **(output_metadata or {})}),
                queue_name,
                job_id,
                WorkState.ACTIVE.value,
                run_owner,
                run_attempt_id,
            )
        elif terminal_status == "FAILED":
            transition_ctes = f"""
                transitioned AS (
                    UPDATE {schema}.job AS job
                    SET state = CASE
                            WHEN %s AND job.retry_count < job.retry_limit
                            THEN %s::{schema}.job_state
                            ELSE %s::{schema}.job_state
                        END,
                        completed_on = CASE
                            WHEN %s AND job.retry_count < job.retry_limit THEN NULL
                            ELSE NOW()
                        END,
                        start_after = CASE
                            WHEN NOT %s OR job.retry_count = job.retry_limit
                            THEN job.start_after
                            WHEN NOT job.retry_backoff
                            THEN NOW() + job.retry_delay * INTERVAL '1 second'
                            ELSE {schema}.exponential_backoff(
                                job.retry_delay,
                                job.retry_count
                            )
                        END,
                        output = %s::jsonb,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        run_owner = NULL,
                        run_attempt_id = CASE
                            WHEN %s AND job.retry_count < job.retry_limit THEN NULL
                            ELSE job.run_attempt_id
                        END,
                        run_lease_expires_at = NULL
                    WHERE job.name = %s
                      AND job.id = %s::uuid
                      AND job.state = %s::{schema}.job_state
                      AND job.run_owner = %s
                      AND job.run_attempt_id = %s::uuid
                      AND job.sandbox->>'published' IS NULL
                    RETURNING job.name, job.dag_id, job.organization_id, job.data, job.output, job.retry_limit,
                              job.keep_until, job.start_after, job.dead_letter,
                              job.state::text AS final_state
                ),
                dead_lettered AS (
                    INSERT INTO {schema}.job (
                        name,
                        dag_id,
                        organization_id,
                        data,
                        output,
                        retry_limit,
                        keep_until
                    )
                    SELECT
                        transitioned.dead_letter,
                        transitioned.dag_id,
                        transitioned.organization_id,
                        transitioned.data,
                        transitioned.output,
                        transitioned.retry_limit,
                        transitioned.keep_until + (
                            transitioned.keep_until - transitioned.start_after
                        )
                    FROM transitioned
                    WHERE transitioned.final_state = %s
                      AND transitioned.dead_letter IS NOT NULL
                      AND transitioned.name <> transitioned.dead_letter
                    RETURNING id
                )
            """
            transition_params = (
                allow_retry,
                WorkState.RETRY.value,
                WorkState.FAILED.value,
                allow_retry,
                allow_retry,
                Jsonb({"on_complete": "failed", **(output_metadata or {})}),
                allow_retry,
                queue_name,
                job_id,
                WorkState.ACTIVE.value,
                run_owner,
                run_attempt_id,
                WorkState.FAILED.value,
            )
        elif terminal_status == "STOPPED":
            transition_ctes = f"""
                transitioned AS (
                    UPDATE {schema}.job AS job
                    SET completed_on = NOW(),
                        state = %s::{schema}.job_state,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        run_owner = NULL,
                        run_attempt_id = NULL,
                        run_lease_expires_at = NULL
                    WHERE job.name = %s
                      AND job.id = %s::uuid
                      AND job.state = %s::{schema}.job_state
                      AND job.run_owner = %s
                      AND job.run_attempt_id = %s::uuid
                      AND job.sandbox->>'published' IS NULL
                    RETURNING job.state::text AS final_state
                )
            """
            transition_params = (
                WorkState.CANCELLED.value,
                queue_name,
                job_id,
                WorkState.ACTIVE.value,
                run_owner,
                run_attempt_id,
            )
        else:
            raise ValueError(f"Unsupported terminal status: {terminal_status}")

        query = f"""
            WITH {transition_ctes},
            outcome AS (
                SELECT
                    EXISTS(SELECT 1 FROM transitioned) AS accepted,
                    (SELECT final_state FROM transitioned LIMIT 1) AS final_state
            ),
            audited AS (
                INSERT INTO {schema}.job_attempt AS existing (
                    run_attempt_id,
                    job_id,
                    job_name,
                    dag_id,
                    run_owner,
                    scheduler_lease_owner,
                    gateway_instance_id,
                    attempt_state,
                    terminal_at,
                    terminal_status,
                    terminal_work_state,
                    terminal_source,
                    terminal_gateway_instance_id,
                    terminal_scheduler_lease_owner,
                    terminal_accepted,
                    terminal_reject_reason,
                    metadata,
                    updated_on
                )
                SELECT
                    %s::uuid,
                    %s::uuid,
                    %s,
                    %s::uuid,
                    %s,
                    %s,
                    %s,
                    CASE
                        WHEN outcome.accepted THEN outcome.final_state
                        ELSE 'terminal_rejected'
                    END,
                    NOW(),
                    %s,
                    CASE
                        WHEN outcome.accepted THEN outcome.final_state
                        ELSE NULL
                    END,
                    %s,
                    %s,
                    %s,
                    outcome.accepted,
                    CASE
                        WHEN outcome.accepted THEN NULL
                        ELSE 'db_update_zero_rows'
                    END,
                    jsonb_build_object('missing_activation_audit', TRUE),
                    NOW()
                FROM outcome
                ON CONFLICT (run_attempt_id) DO UPDATE
                SET attempt_state = CASE
                        WHEN (
                            existing.terminal_accepted IS TRUE
                            OR existing.recovery_at IS NOT NULL
                        )
                        AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.attempt_state
                        ELSE EXCLUDED.attempt_state
                    END,
                    terminal_at = COALESCE(
                        existing.terminal_at,
                        EXCLUDED.terminal_at
                    ),
                    terminal_status = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_status
                        ELSE EXCLUDED.terminal_status
                    END,
                    terminal_work_state = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_work_state
                        ELSE EXCLUDED.terminal_work_state
                    END,
                    terminal_source = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_source
                        ELSE EXCLUDED.terminal_source
                    END,
                    terminal_gateway_instance_id = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_gateway_instance_id
                        ELSE EXCLUDED.terminal_gateway_instance_id
                    END,
                    terminal_scheduler_lease_owner = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_scheduler_lease_owner
                        ELSE EXCLUDED.terminal_scheduler_lease_owner
                    END,
                    terminal_accepted = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN TRUE
                        ELSE EXCLUDED.terminal_accepted
                    END,
                    terminal_reject_reason = CASE
                        WHEN existing.terminal_accepted IS TRUE
                         AND EXCLUDED.terminal_accepted IS FALSE
                        THEN existing.terminal_reject_reason
                        ELSE EXCLUDED.terminal_reject_reason
                    END,
                    updated_on = NOW()
                RETURNING existing.run_attempt_id
            )
            SELECT outcome.accepted, outcome.final_state{select_event}
            FROM outcome
            JOIN audited ON TRUE
        """
        audit_params = (
            run_attempt_id,
            job_id,
            queue_name,
            dag_id,
            run_owner,
            scheduler_lease_owner,
            gateway_instance_id,
            terminal_status,
            source,
            gateway_instance_id,
            scheduler_lease_owner,
        )
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        acquire = (
            nullcontext(connection) if connection is not None else self._pool.acquire()
        )
        async with acquire as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            async with conn.transaction() if emit_events else nullcontext():
                row = await conn.fetchrow(query, *transition_params, *audit_params)
                if isinstance(row, dict):
                    row = tuple(row.values())
                if emit_events and row[0] and row[3]:
                    from marie.events.emissions import emit_workflow_completion

                    await emit_workflow_completion(
                        conn,
                        queue_name,
                        job_id,
                        row[2],
                        row[3],
                        row[4] if row[4] is not None else output_metadata,
                    )
            sql_ms = (time.perf_counter() - sql_started) * 1000.0

        accepted = bool(row[0])
        final_state = str(row[1]) if row[1] is not None else None
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="job_terminal_transition",
            job_id=job_id,
            dag_id=dag_id,
            run_attempt_id=run_attempt_id,
            terminal_status=terminal_status,
            accepted=accepted,
            final_state=final_state,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=not emit_events,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        return accepted, final_state

    async def cancel_job_attempt(
        self,
        job_id: str,
        queue_name: str,
        run_owner: str,
        run_attempt_id: str,
        schema: str = DEFAULT_SCHEMA,
    ) -> set[str]:
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            row = await conn.fetchrow(
                f"""
                UPDATE {schema}.job AS job
                SET completed_on = NOW(),
                    state = %s::{schema}.job_state,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    run_owner = NULL,
                    run_attempt_id = NULL,
                    run_lease_expires_at = NULL
                WHERE id = %s::uuid
                  AND name = %s
                  AND state = %s::{schema}.job_state
                  AND run_owner = %s
                  AND run_attempt_id = %s::uuid
                  AND job.sandbox->>'published' IS NULL
                RETURNING id
                """,
                WorkState.CANCELLED.value,
                job_id,
                queue_name,
                WorkState.ACTIVE.value,
                run_owner,
                run_attempt_id,
            )
            sql_ms = (time.perf_counter() - sql_started) * 1000.0
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="job_cancel",
            job_id=job_id,
            run_attempt_id=run_attempt_id,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=True,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        return {str(row[0])} if row else set()

    async def cancel_job(
        self, job_id: str, queue_name: str, schema: str = DEFAULT_SCHEMA
    ) -> int:
        async with self._pool.acquire() as conn:
            count = await conn.fetchval(cancel_jobs(schema, queue_name, [job_id]))
        return int(count or 0)

    async def cancel_pending_jobs_for_dag(
        self,
        dag_id: str,
        output_metadata: Optional[dict] = None,
        schema: str = DEFAULT_SCHEMA,
    ) -> int:
        async with self._pool.acquire() as conn:
            count = await conn.fetchval(
                cancel_pending_jobs_for_dag(schema, dag_id, output_metadata or {})
            )
        return int(count or 0)

    async def resume_job(
        self, job_id: str, queue_name: str, schema: str = DEFAULT_SCHEMA
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.fetchval(resume_jobs(schema, queue_name, [job_id]))

    async def complete_job(
        self,
        job_id: str,
        queue_name: str,
        output_metadata: Optional[dict] = None,
        force: bool = False,
        schema: str = DEFAULT_SCHEMA,
        run_owner: str | None = None,
        run_attempt_id: str | None = None,
    ) -> int:
        output = {"on_complete": "done", **(output_metadata or {})}
        if force:
            query = complete_jobs_by_id(schema, queue_name, [job_id], output)
        elif run_owner and run_attempt_id:
            query = complete_jobs_by_attempt(
                schema,
                queue_name,
                [job_id],
                output,
                run_owner,
                run_attempt_id,
            )
        else:
            query = complete_jobs(schema, queue_name, [job_id], output)
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            count = await conn.fetchval(query)
            sql_ms = (time.perf_counter() - sql_started) * 1000.0
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="job_complete",
            job_id=job_id,
            run_attempt_id=run_attempt_id,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=True,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        return int(count or 0)

    async def complete_job_attempts(
        self,
        attempts: dict[str, tuple[str, str]],
        *,
        run_owner: str,
        output_metadata: Optional[dict] = None,
        schema: str = DEFAULT_SCHEMA,
    ) -> set[str]:
        """Complete several fenced job attempts in one statement."""
        if not attempts:
            return set()

        job_ids = list(attempts)
        queue_names = [attempts[job_id][0] for job_id in job_ids]
        run_attempt_ids = [attempts[job_id][1] for job_id in job_ids]
        output = {"on_complete": "done", **(output_metadata or {})}
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            rows = await conn.fetch(
                f"""
                WITH requested(job_id, queue_name, run_attempt_id) AS (
                    SELECT *
                    FROM unnest(%s::uuid[], %s::text[], %s::uuid[])
                ), completed AS (
                    UPDATE {schema}.job AS job
                    SET completed_on = NOW(),
                        state = %s::{schema}.job_state,
                        output = %s::jsonb,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        run_owner = NULL,
                        run_lease_expires_at = NULL
                    FROM requested
                    WHERE job.id = requested.job_id
                      AND job.name = requested.queue_name
                      AND job.state = %s::{schema}.job_state
                      AND job.run_owner = %s
                      AND job.run_attempt_id = requested.run_attempt_id
                      AND job.sandbox IS NULL
                    RETURNING job.id
                )
                SELECT id FROM completed
                """,
                job_ids,
                queue_names,
                run_attempt_ids,
                WorkState.COMPLETED.value,
                Jsonb(output),
                WorkState.ACTIVE.value,
                run_owner,
            )
            sql_ms = (time.perf_counter() - sql_started) * 1000.0

        completed_ids = {str(row[0]) for row in rows}
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="control_flow_batch_complete",
            jobs=len(job_ids),
            completed=len(completed_ids),
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=True,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        return completed_ids

    async def fail_job(
        self,
        job_id: str,
        queue_name: str,
        output_metadata: Optional[dict] = None,
        schema: str = DEFAULT_SCHEMA,
        run_owner: str | None = None,
        run_attempt_id: str | None = None,
    ) -> Tuple[int, Optional[str]]:
        output = {"on_complete": "failed", **(output_metadata or {})}
        if run_owner and run_attempt_id:
            query = fail_jobs_by_attempt(
                schema,
                queue_name,
                [job_id],
                output,
                run_owner,
                run_attempt_id,
            )
        else:
            query = fail_jobs_by_id(schema, queue_name, [job_id], output)
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            row = await conn.fetchrow(query)
            sql_ms = (time.perf_counter() - sql_started) * 1000.0
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="job_fail",
            job_id=job_id,
            run_attempt_id=run_attempt_id,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=True,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        if row is None:
            return 0, None
        return int(row[0]), row[1]

    async def commit_branch_route(
        self,
        *,
        job_id: str,
        queue_name: str,
        run_owner: str,
        run_attempt_id: str,
        branch_metadata: dict[str, Any],
        skipped_job_ids: list[str],
        skip_metadata: dict[str, Any],
        schema: str = DEFAULT_SCHEMA,
    ) -> tuple[bool, set[str]]:
        """Commit an attempt's branch decision, skips, and completion together."""
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                completed = await conn.fetchrow(
                    f"""
                    UPDATE {schema}.job
                    SET state = 'completed', completed_on = NOW(),
                        output = %s, branch_metadata = %s,
                        lease_owner = NULL, lease_expires_at = NULL,
                        run_owner = NULL,
                        run_lease_expires_at = NULL
                    WHERE name = %s AND id = %s::uuid AND state = 'active'
                      AND run_owner = %s AND run_attempt_id = %s::uuid
                      AND sandbox IS NULL
                    RETURNING id
                    """,
                    Jsonb({"on_complete": "done"}),
                    Jsonb(branch_metadata),
                    queue_name,
                    job_id,
                    run_owner,
                    run_attempt_id,
                )
                if completed is None:
                    return False, set()

                skipped_ids: set[str] = set()
                if skipped_job_ids:
                    rows = await conn.fetch(
                        f"""
                        UPDATE {schema}.job
                        SET state = 'skipped', completed_on = NOW(), output = %s,
                            branch_metadata = COALESCE(branch_metadata, '{{}}'::jsonb)
                                || jsonb_build_object('skipped', TRUE, 'skip_reason', %s::jsonb),
                            lease_owner = NULL, lease_expires_at = NULL,
                            run_owner = NULL, run_attempt_id = NULL,
                            run_lease_expires_at = NULL
                        WHERE name = %s AND id = ANY(%s::uuid[])
                          AND state IN ('created', 'retry', 'skipped')
                        RETURNING id
                        """,
                        Jsonb({"on_skip": "skipped", **skip_metadata}),
                        Jsonb(skip_metadata.get("skip_reason", {})),
                        queue_name,
                        skipped_job_ids,
                    )
                    skipped_ids = {str(row[0]) for row in rows}
                    if skipped_ids != set(skipped_job_ids):
                        raise RuntimeError(
                            f"Branch {job_id} could not skip all unselected jobs"
                        )
        return True, skipped_ids

    async def mark_jobs_as_skipped(
        self,
        job_ids: list[str],
        queue_name: str,
        output_metadata: dict[str, Any] | None = None,
        schema: str = DEFAULT_SCHEMA,
    ) -> set[str]:
        if not job_ids:
            return set()
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                UPDATE {schema}.job
                SET state = 'skipped',
                    completed_on = NOW(),
                    output = %s,
                    lease_owner = NULL,
                    lease_expires_at = NULL
                WHERE name = %s
                  AND id = ANY(%s::uuid[])
                  AND state IN ('created', 'retry')
                RETURNING id
                """,
                Jsonb({"on_skip": "skipped", **(output_metadata or {})}),
                queue_name,
                job_ids,
            )
        skipped_ids = {str(row[0]) for row in rows}
        missing_ids = set(job_ids) - skipped_ids
        if missing_ids:
            self.logger.warning(
                f"Some jobs were not committed as skipped: {sorted(missing_ids)}"
            )
        return skipped_ids

    async def _publish_dag_event(
        self, conn: AsyncPostgresConnection, dag_id: str, phase: JobPhase
    ) -> None:
        await conn.execute(
            f'SELECT {DEFAULT_SCHEMA}.event_bus_publish_dag_phase(%s::uuid, %s)',
            dag_id,
            phase,
        )

    async def resolve_dag_state(self, dag_id: str) -> Optional[str]:
        operation_started = time.perf_counter()
        pool_wait_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            acquired_at = time.perf_counter()
            sql_started = time.perf_counter()
            if self.dag_owner is not None:
                value = await conn.fetchval(
                    f"SELECT {DEFAULT_SCHEMA}.resolve_owned_dag(%s,%s,%s,%s)",
                    dag_id,
                    self.dag_owner,
                    self.dag_epochs.get(dag_id),
                    self.event_bus_enabled,
                )
            elif self.event_bus_enabled:
                value = await conn.fetchval(
                    f"""
                    SELECT state, CASE WHEN state IN ('completed', 'failed')
                        THEN {DEFAULT_SCHEMA}.event_bus_publish_dag_phase(%s::uuid, state)
                        END
                    FROM {DEFAULT_SCHEMA}.resolve_dag_state(%s::uuid) AS resolved(state)
                    """,
                    dag_id,
                    dag_id,
                )
            else:
                value = await conn.fetchval(
                    f"SELECT {DEFAULT_SCHEMA}.resolve_dag_state(%s::uuid)", dag_id
                )
            sql_ms = (time.perf_counter() - sql_started) * 1000.0
        scheduler_trace(
            "terminal_db_operation_completed",
            operation="dag_resolve",
            dag_id=dag_id,
            pool_wait_ms=(acquired_at - pool_wait_started) * 1000.0,
            sql_ms=sql_ms,
            commit_ms=None,
            autocommit=True,
            total_ms=(time.perf_counter() - operation_started) * 1000.0,
        )
        return str(value) if value is not None else None

    async def update_monitor_time(
        self, monitor_state_interval_seconds: int
    ) -> Optional[bool]:
        async with self._pool.acquire() as conn:
            value = await conn.fetchval(
                f"""
                UPDATE {DEFAULT_SCHEMA}.version
                SET monitored_on = NOW()
                WHERE EXTRACT(
                    EPOCH FROM (
                        NOW() - COALESCE(monitored_on, NOW() - interval '1 week')
                    )
                ) > %s
                RETURNING TRUE
                """,
                monitor_state_interval_seconds,
            )
        return bool(value) if value is not None else None

    async def count_job_states(self) -> Dict[str, Dict[str, int]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(count_job_states(DEFAULT_SCHEMA))
        return self._format_state_counts(rows)

    async def count_dag_states(self) -> Dict[str, Dict[str, int]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(count_dag_states(DEFAULT_SCHEMA))
        return self._format_state_counts(rows)

    @staticmethod
    def _format_state_counts(rows: Sequence[Any]) -> Dict[str, Dict[str, int]]:
        state_defaults = {state.value: 0 for state in WorkState}
        queues: dict[str, dict[str, int]] = {}
        for name, state, size in rows:
            if not name:
                continue
            queue = queues.setdefault(str(name), state_defaults.copy())
            queue[state or "all"] = int(size)
        for queue in queues.values():
            queue["all"] = sum(
                count for state, count in queue.items() if state != "all"
            )
        return {"queues": queues}

    async def create_dag_with_jobs(
        self,
        dag_id: str,
        plan: QueryPlan,
        dag_nodes: List[WorkInfo],
        work_info: WorkInfo,
        llm_routes: Sequence[PlannedLlmRoute] = (),
        *,
        transaction_callback: (
            Callable[[AsyncPostgresConnection], Awaitable[None]] | None
        ) = None,
    ) -> Tuple[bool, Optional[str]]:
        if not work_info.name or not dag_nodes:
            raise ValueError("A DAG requires a nonempty submission queue and children")
        if any(
            str(node.dag_id) != str(dag_id) or node.name != work_info.name
            for node in dag_nodes
        ):
            raise ValueError("Every child must match the submitted DAG ID and queue")
        dag_name = f"{dag_id}_dag"
        metadata = work_info.data.get("metadata", {})
        planner = metadata.get("planner")
        route_records = self._routing_records(dag_id, dag_nodes, llm_routes)
        routed_ids = {record['work_unit_id'] for record in route_records}
        serialized_nodes = []
        for node in dag_nodes:
            payload = self._job_payload(node, work_info)
            payload['llm_routing_ready'] = node.id not in routed_ids
            serialized_nodes.append(payload)
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    insert_dag(DEFAULT_SCHEMA),
                    dag_id,
                    dag_name,
                    Jsonb(plan.model_dump(mode="json")),
                    work_info.soft_sla,
                    work_info.hard_sla,
                    planner,
                    work_info.priority,
                    work_info.name,
                    metadata.get("project_id"),
                    metadata.get("ref_type"),
                    metadata.get("ref_id"),
                    work_info.policy,
                    len(dag_nodes),
                    work_info._organization_id,
                    work_info._job_event_depth,
                )
                if row is None:
                    return False, None
                search_documents = build_job_search_documents(
                    plan=plan, dag_nodes=dag_nodes, planner=planner
                )
                async with bind_agent_submission(
                    conn,
                    serialized_nodes,
                    metadata=metadata,
                    has_routes=bool(llm_routes),
                    fabric_group_id=work_info.routing_fabric_group_id,
                    schema=DEFAULT_SCHEMA,
                ) as thread_id:
                    await conn.execute(
                        insert_jobs(DEFAULT_SCHEMA), Jsonb(serialized_nodes)
                    )
                await conn.execute(
                    insert_job_search_documents(DEFAULT_SCHEMA),
                    Jsonb([asdict(document) for document in search_documents]),
                )
                if transaction_callback is not None:
                    await transaction_callback(conn)
                if self.event_bus_enabled and work_info._job_event_scope is not None:
                    if work_info._publish_accepted_event:
                        await self._publish_dag_event(conn, dag_id, 'accepted')
                    await self._publish_dag_event(conn, dag_id, 'scheduled')
                if route_records:
                    inserted = await conn.fetch(
                        insert_llm_routes(DEFAULT_SCHEMA), Jsonb(route_records)
                    )
                    if len(inserted) != len(route_records):
                        raise RuntimeError('routing_manifest_insert_incomplete')
        work_info._agent_thread_id = thread_id
        return True, str(row[0])

    async def read_llm_job_route(self, work_unit_id: str) -> Dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT work_unit_id, job_id, fabric_group_id, policy_generation,
                       policy_digest, rule_digest, normalized_fact_digest,
                       effective_page_count, pool_id,
                       logical_endpoint_group_id, endpoint_revision,
                       estimator_version, routing_source, routing_actor,
                       routing_reason, projection_state,
                       projected_on, created_on
                FROM {DEFAULT_SCHEMA}.llm_job_route
                WHERE work_unit_id = %s::uuid
                """,
                work_unit_id,
            )
        if row is None:
            return None
        names = (
            'work_unit_id',
            "job_id",
            'fabric_group_id',
            'policy_generation',
            'policy_digest',
            'rule_digest',
            'normalized_fact_digest',
            'effective_page_count',
            'pool_id',
            'logical_endpoint_group_id',
            'endpoint_revision',
            'estimator_version',
            'routing_source',
            'routing_actor',
            'routing_reason',
            'projection_state',
            'projected_on',
            'created_on',
        )
        return dict(zip(names, row, strict=True))

    async def read_llm_routing_diagnostics(
        self, fabric_group_id: str, *, limit: int = 50
    ) -> dict[str, Any]:
        """Return bounded durable routing and drain state for one fabric."""
        if not 1 <= limit <= 250:
            raise ValueError('Invalid routing diagnostic limit')
        async with self._pool.acquire() as conn:
            policy = await conn.fetchrow(
                f"""
                SELECT config.active_policy_generation, generation.policy_digest
                FROM {DEFAULT_SCHEMA}.llm_queue_fabric_config config
                LEFT JOIN {DEFAULT_SCHEMA}.llm_queue_policy_generation generation
                  ON generation.fabric_group_id = config.fabric_group_id
                 AND generation.generation = config.active_policy_generation
                WHERE config.fabric_group_id = %s
                """,
                fabric_group_id,
            )
            if policy is None:
                raise ValueError('routing_policy_unavailable')
            routing = await conn.fetchrow(
                f"""
                SELECT
                    COUNT(*) FILTER (WHERE projection_state <> 'projected'),
                    COUNT(*) FILTER (WHERE routing_source = 'automatic'),
                    COUNT(*) FILTER (WHERE routing_source = 'operator-override')
                FROM {DEFAULT_SCHEMA}.llm_job_route
                WHERE fabric_group_id = %s
                """,
                fabric_group_id,
            )
            rows = await conn.fetch(
                f"""
                SELECT pool.pool_id,
                       COUNT(route.work_unit_id) AS accepted,
                       COUNT(route.work_unit_id) FILTER (
                           WHERE job.state = 'completed'
                       ) AS completed,
                       COUNT(route.work_unit_id) FILTER (
                           WHERE route.projection_state <> 'projected'
                       ) AS projection_pending,
                       COUNT(route.work_unit_id) FILTER (
                           WHERE job.state NOT IN (
                               'completed', 'skipped', 'expired', 'cancelled', 'failed'
                           )
                       ) AS drain_references,
                       COUNT(*) OVER() AS pool_count
                FROM {DEFAULT_SCHEMA}.llm_queue_pool pool
                LEFT JOIN {DEFAULT_SCHEMA}.llm_job_route route
                  ON route.fabric_group_id = pool.fabric_group_id
                 AND route.pool_id = pool.pool_id
                LEFT JOIN {DEFAULT_SCHEMA}.job job
                  ON job.id = route.work_unit_id
                WHERE pool.fabric_group_id = %s
                GROUP BY pool.pool_id, pool.sort_order
                ORDER BY pool.sort_order, pool.pool_id
                LIMIT %s
                """,
                fabric_group_id,
                limit + 1,
            )
            route_rows = await conn.fetch(
                f"""
                SELECT job_id, work_unit_id, policy_generation, policy_digest,
                       rule_digest, effective_page_count, pool_id,
                       logical_endpoint_group_id, endpoint_revision,
                       estimator_version, routing_source, routing_actor,
                       routing_reason, projection_state
                FROM {DEFAULT_SCHEMA}.llm_job_route
                WHERE fabric_group_id = %s
                ORDER BY created_on DESC, work_unit_id
                LIMIT %s
                """,
                fabric_group_id,
                limit + 1,
            )
        visible = rows[:limit]
        visible_routes = route_rows[:limit]
        return {
            'policy': {
                'desired_generation': int(policy[0]) if policy[0] is not None else None,
                'desired_digest': str(policy[1]) if policy[1] is not None else None,
            },
            'routing': {
                'projection_pending_count': int(routing[0]),
                'matched': {
                    'automatic': int(routing[1]),
                    'operator_override': int(routing[2]),
                },
                'rejected': {},
            },
            'pools': [
                {
                    'pool_id': str(row[0]),
                    'accepted': int(row[1]),
                    "completed": int(row[2]),
                    'projection_pending': int(row[3]),
                    'drain_references': int(row[4]),
                }
                for row in visible
            ],
            'pool_count': int(rows[0][5]) if rows else 0,
            'pools_truncated': len(rows) > limit,
            'recent_routes': [
                {
                    "job_id": str(row[0]),
                    'work_unit_id': str(row[1]),
                    'policy_generation': int(row[2]),
                    'policy_digest': str(row[3]),
                    'rule_digest': str(row[4]),
                    'effective_page_count': (
                        int(row[5]) if row[5] is not None else None
                    ),
                    'pool_id': str(row[6]),
                    'endpoint_group_id': str(row[7]),
                    'endpoint_revision': str(row[8]),
                    'estimator_version': str(row[9]),
                    'routing_source': str(row[10]),
                    'routing_actor': str(row[11]) if row[11] is not None else None,
                    'routing_reason': str(row[12]) if row[12] is not None else None,
                    'projection_state': str(row[13]),
                }
                for row in visible_routes
            ],
            'recent_routes_truncated': len(route_rows) > limit,
        }

    async def routing_resource_references(
        self,
        *,
        fabric_group_id: str,
        resource_type: str,
        resource_id: str,
        revision: str | None,
        limit: int,
    ) -> dict[str, Any]:
        """Count durable route references without treating read failure as zero."""
        if not 1 <= limit <= 250:
            raise ValueError('Invalid routing reference limit')
        where, params = _llm_routing_reference_predicate(
            resource_type, resource_id, revision
        )
        base = f"""
            FROM {DEFAULT_SCHEMA}.llm_job_route route
            LEFT JOIN {DEFAULT_SCHEMA}.llm_queue_policy_generation policy
              ON policy.fabric_group_id = route.fabric_group_id
             AND policy.generation = route.policy_generation
            LEFT JOIN {DEFAULT_SCHEMA}.job job
              ON job.id = route.work_unit_id
            WHERE route.fabric_group_id = %s AND {where}
              AND (
                %s = 'policy_generation'
                OR job.state NOT IN (
                    'completed', 'skipped', 'expired', 'cancelled', 'failed'
                )
              )
        """
        values = (fabric_group_id, *params, resource_type)
        async with self._pool.acquire() as conn:
            count = int(await conn.fetchval(f'SELECT COUNT(*) {base}', *values))
            rows = await conn.fetch(
                f"""
                SELECT route.work_unit_id {base}
                ORDER BY route.created_on DESC, route.work_unit_id
                LIMIT %s
                """,
                *values,
                limit,
            )
        samples = [str(row[0]) for row in rows]
        return {
            'postgres': count,
            'samples': samples,
            'truncated': count > len(samples),
        }

    async def load_active_admission_policy(
        self, fabric_group_id: str
    ) -> AdmissionPolicy:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT config.active_policy_generation, generation.policy_digest,
                       generation.policy_snapshot
                FROM {DEFAULT_SCHEMA}.llm_queue_fabric_config config
                LEFT JOIN {DEFAULT_SCHEMA}.llm_queue_policy_generation generation
                  ON generation.fabric_group_id = config.fabric_group_id
                 AND generation.generation = config.active_policy_generation
                WHERE config.fabric_group_id = %s AND config.enabled = true
                """,
                fabric_group_id,
            )
        if row is None:
            raise ValueError('routing_policy_unavailable')
        if row[0] is None or not isinstance(row[2], dict):
            raise ValueError('routing_policy_unavailable')
        generation, digest, snapshot = int(row[0]), str(row[1]), row[2]
        if _routing_digest(snapshot) != digest:
            raise ValueError('routing_policy_digest_mismatch')
        dispatch_lanes = {
            lane['pool_id']: lane
            for lane in snapshot.get('dispatch', {}).get('lanes', [])
            if isinstance(lane, dict) and isinstance(lane.get('pool_id'), str)
        }
        admission = snapshot.get('admission')
        if not isinstance(admission, dict):
            raise ValueError('routing_policy_unavailable')
        rows = []
        for rule in admission.get('rules', []):
            lane = dispatch_lanes.get(rule.get('pool_id'))
            if lane is None:
                raise ValueError('routing_endpoint_binding_missing')
            rows.append(
                {
                    'pool_id': rule['pool_id'],
                    'enabled': rule['enabled'],
                    "metadata": {
                        'admission': rule['admission'],
                        'llm_dispatch': {
                            "schema_version": 1,
                            'endpoint_id': lane.get('endpoint_group_id')
                            or lane['endpoint_id'],
                            'revision': lane['revision'],
                        },
                    },
                }
            )
        policy = AdmissionPolicy.from_rows(fabric_group_id, generation, rows)
        return replace(policy, policy_digest=digest)

    async def get_submission_document_for_routing(
        self, *, document_id: str | None, storage_key: str | None
    ) -> SubmissionDocument | None:
        if document_id:
            predicate = 'id = %s::uuid'
            value = document_id
        elif storage_key:
            predicate = 'storage_key = %s'
            value = storage_key
        else:
            return None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT id, submission_id, file_name, file_size, content_type,
                       storage_key, status, page_count, document_type,
                       error_message, confidence_score, extracted_fields,
                       dag_id, job_id, hitl_request_id, indexing_status,
                       indexing_error, indexed_at, created_at, updated_at
                FROM {DEFAULT_SCHEMA}.submission_documents
                WHERE {predicate}
                """,
                value,
            )
        if row is None:
            return None
        names = (
            "id",
            'submission_id',
            'file_name',
            'file_size',
            'content_type',
            'storage_key',
            "status",
            'page_count',
            'document_type',
            'error_message',
            'confidence_score',
            'extracted_fields',
            "dag_id",
            "job_id",
            'hitl_request_id',
            'indexing_status',
            'indexing_error',
            'indexed_at',
            "created_at",
            "updated_at",
        )
        return SubmissionDocument.from_row(dict(zip(names, row, strict=True)))

    async def claim_pending_routing_outbox(
        self, *, limit: int = 100, lease_seconds: int = 30
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 1000 or not 1 <= lease_seconds <= 300:
            raise ValueError('Invalid routing outbox claim bounds')
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    f"""
                    WITH candidates AS (
                        SELECT event_id
                        FROM {DEFAULT_SCHEMA}.llm_routing_outbox
                        WHERE published_on IS NULL AND available_on <= NOW()
                        ORDER BY available_on, event_id
                        FOR UPDATE SKIP LOCKED
                        LIMIT %s
                    )
                    UPDATE {DEFAULT_SCHEMA}.llm_routing_outbox outbox
                    SET attempt_count = outbox.attempt_count + 1,
                        available_on = NOW() + make_interval(secs => %s),
                        last_error_category = NULL
                    FROM candidates
                    WHERE outbox.event_id = candidates.event_id
                    RETURNING outbox.event_id, outbox.work_unit_id,
                              outbox.route_digest, outbox.payload,
                              outbox.attempt_count
                    """,
                    limit,
                    lease_seconds,
                )
        names = (
            "event_id",
            'work_unit_id',
            'route_digest',
            'payload',
            'attempt_count',
        )
        return [dict(zip(names, row, strict=True)) for row in rows]

    async def acknowledge_routing_projection(
        self, *, event_id: str, route_digest: str
    ) -> bool:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    f"""
                    UPDATE {DEFAULT_SCHEMA}.llm_routing_outbox outbox
                    SET published_on = NOW(), last_error_category = NULL
                    FROM {DEFAULT_SCHEMA}.llm_job_route route
                    WHERE outbox.event_id = %s::uuid
                      AND outbox.route_digest = %s
                      AND outbox.published_on IS NULL
                      AND route.work_unit_id = outbox.work_unit_id
                    RETURNING route.work_unit_id, route.job_id
                    """,
                    event_id,
                    route_digest,
                )
                if row is None:
                    return False
                work_unit_id, job_id = str(row[0]), str(row[1])
                locked_dag = await conn.fetchval(
                    f"""
                    SELECT id
                    FROM {DEFAULT_SCHEMA}.dag
                    WHERE id = %s::uuid
                    FOR UPDATE
                    """,
                    job_id,
                )
                if locked_dag is None:
                    raise RuntimeError('routing_projection_dag_missing')
                await conn.execute(
                    f"""
                    UPDATE {DEFAULT_SCHEMA}.llm_job_route
                    SET projection_state = 'projected', projected_on = NOW()
                    WHERE work_unit_id = %s::uuid
                    """,
                    work_unit_id,
                )
                pending = await conn.fetchval(
                    f"""
                    SELECT EXISTS (
                        SELECT 1 FROM {DEFAULT_SCHEMA}.llm_job_route
                        WHERE job_id = %s::uuid AND projection_state <> 'projected'
                    )
                    """,
                    job_id,
                )
                if not pending:
                    await conn.execute(
                        f"""
                        UPDATE {DEFAULT_SCHEMA}.job job
                        SET llm_routing_ready = true
                        FROM {DEFAULT_SCHEMA}.llm_job_route route
                        WHERE route.job_id = %s::uuid
                          AND job.id = route.work_unit_id
                        """,
                        job_id,
                    )
        return True

    async def record_routing_projection_failure(
        self,
        *,
        event_id: str,
        route_digest: str,
        category: str,
        retry_seconds: int = 5,
    ) -> bool:
        if not re.fullmatch(r'[a-z0-9_]{1,128}', category):
            raise ValueError('Invalid routing projection failure category')
        if not 1 <= retry_seconds <= 300:
            raise ValueError('Invalid routing projection retry interval')
        async with self._pool.acquire() as conn:
            value = await conn.fetchval(
                f"""
                UPDATE {DEFAULT_SCHEMA}.llm_routing_outbox
                SET available_on = NOW() + make_interval(secs => %s),
                    last_error_category = %s
                WHERE event_id = %s::uuid
                  AND route_digest = %s
                  AND published_on IS NULL
                RETURNING true
                """,
                retry_seconds,
                category,
                event_id,
                route_digest,
            )
        return bool(value)

    @staticmethod
    def _routing_records(
        dag_id: str,
        dag_nodes: Sequence[WorkInfo],
        routes: Sequence[PlannedLlmRoute],
    ) -> list[dict[str, Any]]:
        node_ids = {node.id for node in dag_nodes}
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for route in routes:
            if (
                route.job_id != dag_id
                or route.work_unit_id not in node_ids
                or route.work_unit_id in seen
            ):
                raise ValueError('routing_manifest_invalid')
            payload = route.model_dump(mode="json")
            route_digest = _routing_digest(payload)
            records.append(
                {
                    **payload,
                    'route_digest': route_digest,
                    'payload': payload,
                }
            )
            seen.add(route.work_unit_id)
        return records

    async def create_dag(self, dag: QueryPlan, jobs: List[WorkInfo]) -> bool:
        """Create a DAG and jobs through the transactional submission path."""
        if not jobs:
            raise ValueError("Cannot create DAG without jobs")
        first_job = jobs[0]
        if not first_job.dag_id:
            raise ValueError("Jobs must have dag_id set")
        created, _ = await self.create_dag_with_jobs(
            str(first_job.dag_id), dag, jobs, first_job
        )
        return created

    async def diagnose_dag_activation_failure(self, dag_id: str) -> Dict[str, Any]:
        query = f"""
            SELECT d.state, d.started_on, d.completed_on,
                   COUNT(j.id),
                   COUNT(j.id) FILTER (WHERE j.state IN ('created', 'retry')),
                   COUNT(j.id) FILTER (WHERE j.state = 'active')
            FROM {DEFAULT_SCHEMA}.dag d
            LEFT JOIN {DEFAULT_SCHEMA}.job j ON j.dag_id = d.id
            WHERE d.id = %s::uuid
            GROUP BY d.id, d.state, d.started_on, d.completed_on
        """
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(query, dag_id)
            if row is None:
                return {"reason": "dag_missing", "dag_id": dag_id}
            state_rows = await conn.fetch(
                f"""
                SELECT state::text, COUNT(*)
                FROM {DEFAULT_SCHEMA}.job
                WHERE dag_id = %s::uuid
                GROUP BY state
                ORDER BY state
                """,
                dag_id,
            )
            blocker_rows = await conn.fetch(
                f"""
                SELECT j.id, j.name, j.state::text, j.retry_count, j.retry_limit,
                       j.completed_on, j.output, j.run_attempt_id,
                       attempt.attempt_state, attempt.terminal_source,
                       attempt.terminal_work_state,
                       attempt.recovery_reason, attempt.gateway_instance_id,
                       attempt.executor, attempt.terminal_gateway_instance_id,
                       attempt.terminal_reject_reason
                FROM {DEFAULT_SCHEMA}.job j
                LEFT JOIN LATERAL (
                    SELECT a.attempt_state, a.terminal_source,
                           a.terminal_work_state,
                           a.recovery_reason, a.gateway_instance_id,
                           a.executor, a.terminal_gateway_instance_id,
                           a.terminal_reject_reason
                    FROM {DEFAULT_SCHEMA}.job_attempt a
                    WHERE a.job_id = j.id
                    ORDER BY a.updated_on DESC
                    LIMIT 1
                ) attempt ON TRUE
                WHERE j.dag_id = %s::uuid
                  AND j.state::text IN ('failed', 'expired', 'cancelled')
                  AND (
                      j.state::text <> 'cancelled'
                      OR j.output->>'cancel_reason' IS DISTINCT FROM 'dag_failed'
                  )
                ORDER BY j.completed_on NULLS LAST, j.id
                """,
                dag_id,
            )
            historical_blocker_rows = await conn.fetch(
                f"""
                SELECT DISTINCT ON (h.id)
                       h.id, h.name, h.state::text, h.retry_count, h.retry_limit,
                       h.completed_on, h.output, h.run_attempt_id,
                       h.history_created_on
                FROM {DEFAULT_SCHEMA}.job_history h
                WHERE h.dag_id = %s::uuid
                  AND h.state::text IN ('failed', 'expired', 'cancelled')
                  AND (
                      h.state::text <> 'cancelled'
                      OR h.output->>'cancel_reason' IS DISTINCT FROM 'dag_failed'
                  )
                ORDER BY h.id, h.history_created_on DESC
                """,
                dag_id,
            )
            history_rows = await conn.fetch(
                f"""
                SELECT state, history_created_on
                FROM {DEFAULT_SCHEMA}.dag_history
                WHERE id = %s::uuid
                ORDER BY history_created_on DESC
                LIMIT 5
                """,
                dag_id,
            )
        state, started_on, completed_on, total, hydratable, active = row
        if state not in {WorkState.CREATED.value, WorkState.ACTIVE.value}:
            reason = "dag_state_not_activatable"
        elif int(hydratable or 0) == 0:
            reason = "no_hydratable_jobs"
        else:
            reason = "activation_update_returned_zero_rows"
        blocking_jobs = [
            {
                "job_id": str(blocker[0]),
                "queue": blocker[1],
                "state": blocker[2],
                "retry_count": int(blocker[3]),
                "retry_limit": int(blocker[4]),
                "completed_on": blocker[5],
                "output": blocker[6],
                "run_attempt_id": str(blocker[7]) if blocker[7] else None,
                "attempt_state": blocker[8],
                "terminal_source": blocker[9],
                "terminal_work_state": blocker[10],
                "recovery_reason": blocker[11],
                "gateway_instance_id": blocker[12],
                "executor": blocker[13],
                "terminal_gateway_instance_id": blocker[14],
                "terminal_reject_reason": blocker[15],
            }
            for blocker in blocker_rows
        ]
        historical_blocking_jobs = [
            {
                "job_id": str(blocker[0]),
                "queue": blocker[1],
                "state": blocker[2],
                "retry_count": int(blocker[3]),
                "retry_limit": int(blocker[4]),
                "completed_on": blocker[5],
                "output": blocker[6],
                "run_attempt_id": str(blocker[7]) if blocker[7] else None,
                "changed_on": blocker[8],
            }
            for blocker in historical_blocker_rows
        ]
        return {
            "reason": reason,
            "dag_id": dag_id,
            "dag_state": state,
            "started_on": started_on,
            "completed_on": completed_on,
            "total_jobs": int(total or 0),
            "hydratable_jobs": int(hydratable or 0),
            "active_jobs": int(active or 0),
            "job_states": {str(item[0]): int(item[1]) for item in state_rows},
            "blocking_jobs": blocking_jobs,
            "historical_blocking_jobs": historical_blocking_jobs,
            "dag_state_history": [
                {"state": item[0], "changed_on": item[1]} for item in history_rows
            ],
        }

    async def get_guardrail_report_decision(
        self,
        *,
        job_id: str,
        run_attempt_id: str,
        schema: str = DEFAULT_SCHEMA,
    ) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT DISTINCT
                    asset_key,
                    asset_version,
                    partition_key,
                    metadata->>'outcome',
                    metadata->>'evaluated_at'
                FROM {schema}.asset_materialization
                WHERE asset_key = %s
                  AND job_id = %s::uuid
                  AND node_task_id = %s
                  AND metadata->>'schema' = 'marie.guardrail-report/v1'
                  AND metadata->>'run_attempt_id' = %s
                """,
                f"guardrail/report/{job_id}",
                job_id,
                job_id,
                run_attempt_id,
            )
        if not rows:
            return None
        if len(rows) != 1:
            raise RuntimeError(
                f"Guardrail attempt {run_attempt_id} produced conflicting reports"
            )
        asset_key, version, partition_key, outcome, evaluated_at = rows[0]
        if outcome not in {"VALID", "INVALID"}:
            raise ValueError(f"Guardrail report has invalid outcome: {outcome!r}")
        return {
            "outcome": outcome,
            "evaluated_at": evaluated_at,
            "report_asset": {
                "asset_key": asset_key,
                "asset_version": version,
                "partition_key": partition_key,
            },
        }

    async def commit_guardrail_route(
        self,
        *,
        job_id: str,
        queue_name: str,
        run_owner: str,
        run_attempt_id: str,
        branch_metadata: Dict[str, Any],
        skipped_job_ids: list[str],
        schema: str = DEFAULT_SCHEMA,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        try:
            return await self._commit_guardrail_route_transaction(
                job_id=job_id,
                queue_name=queue_name,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                branch_metadata=branch_metadata,
                skipped_job_ids=skipped_job_ids,
                schema=schema,
            )
        except _GuardrailRouteConflict as error:
            return False, set(), str(error)

    async def _commit_guardrail_route_transaction(
        self,
        *,
        job_id: str,
        queue_name: str,
        run_owner: str,
        run_attempt_id: str,
        branch_metadata: Dict[str, Any],
        skipped_job_ids: list[str],
        schema: str = DEFAULT_SCHEMA,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        report_asset = branch_metadata["report_asset"]
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                report = await conn.fetchrow(
                    f"""
                    SELECT 1
                    FROM {schema}.asset_materialization
                    WHERE asset_key = %s
                      AND asset_version = %s
                      AND partition_key IS NOT DISTINCT FROM %s
                      AND job_id = %s::uuid
                      AND node_task_id = %s
                      AND metadata->>'schema' = 'marie.guardrail-report/v1'
                      AND metadata->>'outcome' = %s
                      AND metadata->>'evaluated_at' = %s
                      AND metadata->>'run_attempt_id' = %s
                    LIMIT 1
                    """,
                    report_asset["asset_key"],
                    report_asset["asset_version"],
                    report_asset.get("partition_key"),
                    job_id,
                    job_id,
                    branch_metadata["outcome"],
                    branch_metadata["evaluated_at"],
                    run_attempt_id,
                )
                if report is None:
                    return False, set(), "report_asset_not_materialized"

                completed = await conn.fetchrow(
                    f"""
                    UPDATE {schema}.job
                    SET completed_on = NOW(),
                        state = 'completed',
                        output = %s,
                        branch_metadata = %s,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        run_owner = NULL,
                        run_attempt_id = NULL,
                        run_lease_expires_at = NULL
                    WHERE name = %s
                      AND id = %s::uuid
                      AND state = 'active'
                      AND run_owner = %s
                      AND run_attempt_id = %s::uuid
                      AND sandbox IS NULL
                    RETURNING id
                    """,
                    Jsonb({"on_complete": "done"}),
                    Jsonb(branch_metadata),
                    queue_name,
                    job_id,
                    run_owner,
                    run_attempt_id,
                )
                if completed is None:
                    return False, set(), "stale_attempt"

                skipped_ids: set[str] = set()
                if skipped_job_ids:
                    rows = await conn.fetch(
                        f"""
                        UPDATE {schema}.job
                        SET completed_on = NOW(),
                            state = 'skipped',
                            output = %s,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            run_owner = NULL,
                            run_attempt_id = NULL,
                            run_lease_expires_at = NULL
                        WHERE name = %s
                          AND id = ANY(%s::uuid[])
                          AND state IN ('created', 'retry')
                        RETURNING id
                        """,
                        Jsonb(
                            {
                                "on_skip": "skipped",
                                "skip_reason": {
                                    "guardrail_node_id": job_id,
                                    "selected_path_ids": branch_metadata[
                                        "selected_path_ids"
                                    ],
                                },
                            }
                        ),
                        queue_name,
                        skipped_job_ids,
                    )
                    skipped_ids = {str(row[0]) for row in rows}
                    if skipped_ids != set(skipped_job_ids):
                        raise _GuardrailRouteConflict("skip_state_conflict")
        return True, skipped_ids, None

    async def is_installed(self, schema: str = DEFAULT_SCHEMA) -> bool:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT
                    to_regclass('{schema}.version'),
                    to_regclass('{schema}.sensor_tick'),
                    to_regclass('{schema}.job_attempt'),
                    to_regclass('{schema}.llm_queue_fabric_config')
                """
            )
            if not row or not all(row):
                return False
            return bool(
                await conn.fetchval(
                    f"SELECT EXISTS (SELECT 1 FROM {schema}.version WHERE version = %s)",
                    SCHEDULER_SCHEMA_VERSION,
                )
            )

    async def get_defined_queues(self, schema: str = DEFAULT_SCHEMA) -> set[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(f"SELECT name FROM {schema}.queue")
        return {str(row[0]) for row in rows}

    async def create_queue(self, queue_name: str) -> bool:
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(create_queue(DEFAULT_SCHEMA, queue_name, {}))
        except Exception as error:
            raise RuntimeFailToStart(
                f"Failed to create queue '{queue_name}' during bootstrap: {error}"
            ) from error
        return True

    async def create_tables(self, schema: str = DEFAULT_SCHEMA) -> None:
        _, schema_dir = _scheduler_sql_paths()
        numbered = sorted(
            os.path.basename(path)
            for path in glob.glob(os.path.join(schema_dir, "*.sql"))
            if re.match(r"^\d{3}_", os.path.basename(path))
        )
        if not any(
            name.startswith(f"{SCHEDULER_SCHEMA_VERSION:03}_") for name in numbered
        ):
            raise RuntimeFailToStart(
                f"Scheduler schema revision {SCHEDULER_SCHEMA_VERSION} is missing from {schema_dir}. "
                "Deploy the complete SQL bundle matching this gateway revision."
            )
        migrations = [
            (name, create_sql_from_file(schema, os.path.join(schema_dir, name)))
            for name in numbered
        ]
        lease_dir = os.path.join(schema_dir, "lease")
        lease_paths = sorted(glob.glob(os.path.join(lease_dir, "*.sql")))
        migrations.extend(
            (os.path.relpath(path, schema_dir), create_sql_from_file(schema, path))
            for path in lease_paths
        )
        # Verify that a stale file later in the mount cannot silently replace
        # a core function after its owning file ran.
        owners = {
            "hydrate_frontier_dags()": "lease/008_hydrate_frontier.sql",
            "admission_candidate_dags(text[],integer,integer,uuid[],text)": "lease/018_queue_scoped_admission.sql",
            "resolve_dag_state(uuid)": "021_resolve_dag_state.sql",
            "event_bus_publish_dag_phase(uuid,text)": "115_job_event_scope.sql",
            "notify_dag_state_change()": "039_notify_dag_state_change.sql",
        }
        commands = dict(migrations)
        missing = set(owners.values()).difference(commands)
        if missing:
            raise RuntimeFailToStart(
                f"Missing {', '.join(sorted(missing))} in {schema_dir}. "
                "Deploy the complete SQL bundle matching this gateway revision."
            )
        migrations.append(
            (
                "monitoring/throughput_analysis.sql",
                create_sql_from_file(
                    schema,
                    os.path.join(schema_dir, "monitoring", "throughput_analysis.sql"),
                ),
            )
        )
        self.logger.info(
            f"Applying {len(numbered)} scheduler schema files from {schema_dir}"
        )
        source = "advisory lock"
        try:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    locked = await conn.fetchval("SELECT pg_try_advisory_lock(1)")
                if not locked:
                    raise RuntimeFailToStart(
                        "Scheduler schema installation lock is already held"
                    )
                try:
                    source = "schema version"
                    async with conn.transaction():
                        has_version_table = await conn.fetchval(
                            "SELECT to_regclass(%s) IS NOT NULL", f"{schema}.version"
                        )
                        installed = has_version_table and await conn.fetchval(
                            f"SELECT EXISTS (SELECT 1 FROM {schema}.version)"
                        )
                    seed_source = "bootstrap/default_llm_dispatch.sql"
                    seed_sql = None
                    if not installed:
                        source = seed_source
                        seed_sql = create_sql_from_file(
                            schema, os.path.join(schema_dir, seed_source)
                        )
                    for source, command in migrations:
                        async with conn.transaction():
                            await conn.execute("SET LOCAL statement_timeout = '30s'")
                            await conn.execute(command)
                    source = "schema version"
                    async with conn.transaction():
                        await conn.execute("SET LOCAL statement_timeout = '30s'")
                        if not await conn.fetchval(
                            """
                            SELECT bool_and(COALESCE(strpos(f.command, p.prosrc) > 0, false))
                            FROM unnest(%s::text[], %s::text[]) AS f(signature, command)
                            LEFT JOIN pg_proc p ON p.oid = to_regprocedure(%s || '.' || f.signature)
                            """,
                            list(owners),
                            [commands[name] for name in owners.values()],
                            schema,
                        ):
                            raise RuntimeFailToStart(
                                f"Stale DAG functions after applying {schema_dir}. "
                                "Deploy the complete SQL bundle matching this gateway revision."
                            )
                        if seed_sql is not None:
                            source = seed_source
                            await conn.execute(seed_sql)
                        source = "schema version"
                        await conn.execute(
                            insert_version(schema, str(SCHEDULER_SCHEMA_VERSION))
                        )
                finally:
                    async with conn.transaction():
                        await conn.fetchval("SELECT pg_advisory_unlock(1)")
        except FileNotFoundError as error:
            raise RuntimeFailToStart(
                f"First scheduler installation requires '{source}' in '{schema_dir}'. "
                "Deploy the SQL bundle from the same gateway revision and retry."
            ) from error
        except (OSError, psycopg.Error) as error:
            raise RuntimeFailToStart(
                f"Failed to apply scheduler schema file '{source}' "
                f"from '{schema_dir}': {error}"
            ) from error

    async def validate_durable_scheduler_schema(
        self, schema: str = DEFAULT_SCHEMA
    ) -> None:
        checks = (
            (
                "SELECT to_regclass(%s) IS NOT NULL "
                "AND to_regclass('marie_runtime.agent_thread') IS NOT NULL "
                "AND to_regclass('marie_runtime.agent_message') IS NOT NULL AND EXISTS ("
                "SELECT FROM information_schema.columns WHERE table_schema=%s "
                "AND table_name='job' AND column_name IN ('sandbox','organization_id') HAVING count(*)=2)",
                (f"{schema}.execution_resource", schema),
                f"{schema} execution resource or runtime agent schema is incomplete",
            ),
            (
                "SELECT to_regclass(%s) IS NOT NULL",
                (f"{schema}.job_suspension",),
                f"{schema}.job_suspension is missing",
            ),
            (
                """SELECT EXISTS (SELECT FROM information_schema.columns WHERE table_schema=%s
                   AND table_name='job_suspension' AND column_name='organization_id'
                   AND udt_name='uuid' AND is_nullable='NO')""",
                (schema,),
                f"{schema} job_suspension requires a non-null organization UUID",
            ),
            (
                "SELECT count(*)=3 FROM information_schema.columns WHERE table_schema=%s AND table_name='job' AND column_name IN ('session_id','current_suspension_id','continuation_pending')",
                (schema,),
                f"{schema} durable suspension job identity is incomplete",
            ),
            (
                "SELECT EXISTS(SELECT FROM pg_enum e JOIN pg_type t ON t.oid=e.enumtypid JOIN pg_namespace n ON n.oid=t.typnamespace WHERE n.nspname=%s AND t.typname='job_state' AND e.enumlabel='suspended')",
                (schema,),
                f"{schema} durable suspension state is missing",
            ),
            (
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = 'job'
                      AND column_name = 'run_attempt_id'
                )
                """,
                (schema,),
                f"{schema}.job.run_attempt_id is missing",
            ),
            (
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_enum e
                    JOIN pg_type t ON t.oid = e.enumtypid
                    JOIN pg_namespace n ON n.oid = t.typnamespace
                    WHERE n.nspname = %s AND t.typname = 'job_state'
                      AND e.enumlabel = 'skipped'
                )
                """,
                (schema,),
                f"{schema}.job_state is missing value 'skipped'",
            ),
            (
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_schema = %s AND table_name = 'job_attempt'
                )
                """,
                (schema,),
                f"{schema}.job_attempt is missing",
            ),
            (
                """
                SELECT COUNT(*) = 14
                FROM information_schema.columns
                WHERE table_schema = %s
                  AND table_name IN ('dag', 'dag_history')
                  AND column_name = ANY(%s)
                """,
                (
                    schema,
                    [
                        "priority",
                        "submission_name",
                        "project_id",
                        "ref_type",
                        "ref_id",
                        'policy',
                        "task_count",
                    ],
                ),
                f"{schema} DAG admission projection is incomplete",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.admission_candidate_dags(text[],integer,integer,uuid[])",),
                f"{schema}.admission_candidate_dags is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NULL",
                (f"{schema}.admission_candidate_dags(integer,integer,uuid[])",),
                f"{schema}.admission_candidate_dags retired signature is present",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.claim_expired_run_leases(text[],integer)",),
                f"{schema}.claim_expired_run_leases is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NULL",
                (f"{schema}.claim_expired_run_leases(integer)",),
                f"{schema}.claim_expired_run_leases retired signature is present",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.monitor_system_throughput(integer,text)",),
                f"{schema}.monitor_system_throughput is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.monitor_planner_throughput(integer,text)",),
                f"{schema}.monitor_planner_throughput is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.monitor_task_throughput(integer,text)",),
                f"{schema}.monitor_task_throughput is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.get_operational_dag(uuid,integer,integer,integer)",),
                f"{schema}.get_operational_dag is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (
                    f"{schema}.list_operational_jobs(integer,integer,text[],text,"
                    "text,text,text,uuid,integer,integer,integer)",
                ),
                f"{schema}.list_operational_jobs is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (
                    f"{schema}.list_operational_attempts(integer,integer,text[],"
                    "text,text,text,text,text,integer,integer)",
                ),
                f"{schema}.list_operational_attempts is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (
                    f"{schema}.list_operational_events(integer,timestamptz,text,"
                    "integer,text,text,text)",
                ),
                f"{schema}.list_operational_events is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.get_operational_flow(integer,text,integer)",),
                f"{schema}.get_operational_flow is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (f"{schema}.get_operational_database_health()",),
                f"{schema}.get_operational_database_health is missing",
            ),
            (
                "SELECT to_regprocedure(%s) IS NOT NULL",
                (
                    f"{schema}.list_operational_execution_history(uuid,uuid,"
                    "integer,integer)",
                ),
                f"{schema}.list_operational_execution_history is missing",
            ),
        )
        async with self._pool.acquire() as conn:
            for query, params, message in checks:
                if not await conn.fetchval(query, *params):
                    raise RuntimeFailToStart(message)
            activation = await conn.fetchval(
                """
                SELECT pg_get_functiondef(p.oid)
                FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = %s AND p.proname = 'activate_from_lease'
                  AND p.pronargs = 5
                ORDER BY p.oid DESC LIMIT 1
                """,
                schema,
            )
            if (
                not activation
                or "run_attempt_id" not in activation
                or "lease_owner = _run_owner" not in activation
                or "INSERT INTO" not in activation
                or ".job_attempt" not in activation
                or "_gateway_instance_id" not in activation
                or "_run_attempt_ids" not in activation
                or "continuation_pending" not in activation
            ):
                raise RuntimeFailToStart(
                    f"{schema}.activate_from_lease is not attempt-audited"
                )
            if self.dag_owner is not None:
                for signature in (
                    "claim_dag(uuid,text[],text,interval,boolean)",
                    "admission_candidate_dags(text[],integer,integer,uuid[],text)",
                    "lease_jobs_by_id(uuid[],interval,text,text,boolean)",
                    "resolve_owned_dag(uuid,text,bigint,boolean)",
                ):
                    if not await conn.fetchval(
                        "SELECT to_regprocedure(%s) IS NOT NULL",
                        f"{schema}.{signature}",
                    ):
                        raise RuntimeFailToStart(
                            f"Scheduler ownership function is missing: {signature}"
                        )
                if "dag_owner_epoch" not in activation:
                    raise RuntimeFailToStart(
                        f"{schema}.activate_from_lease is missing the DAG ownership check"
                    )
            if (
                "FOR NO KEY UPDATE OF j" not in activation
                or "clock_timestamp()" not in activation
            ):
                raise RuntimeFailToStart(
                    f"{schema}.activate_from_lease must recheck lease eligibility after locking "
                    "(lease/002_activate_from_lease.sql)"
                )
            extension = await conn.fetchval(
                """
                SELECT pg_get_functiondef(p.oid)
                FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
                WHERE n.nspname = %s AND p.proname = 'extend_run_lease'
                ORDER BY p.oid DESC LIMIT 1
                """,
                schema,
            )
            if not extension or "_run_attempt_id" not in extension:
                raise RuntimeFailToStart(
                    f"{schema}.extend_run_lease is not attempt-aware"
                )
            rows = await conn.fetch(
                f"""
                SELECT id FROM {schema}.job
                WHERE state::text = 'active' AND run_attempt_id IS NULL
                LIMIT 10
                """
            )
        if rows:
            raise RuntimeFailToStart(
                "Active jobs without run_attempt_id found: "
                f"{[str(row[0]) for row in rows]}"
            )

    async def wipe(self, schema: str = DEFAULT_SCHEMA) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(f"TRUNCATE {schema}.job, {schema}.archive")

    def _record_to_work_info(self, record: Any) -> WorkInfo:
        # Older projections omit organization_id and sometimes branch_metadata.
        if len(record) in (17, 18):
            record = tuple(record) + (None,) * (19 - len(record))
        (
            id_,
            name,
            priority,
            state,
            retry_limit,
            start_after,
            expire_in,
            data,
            retry_delay,
            retry_backoff,
            keep_until,
            dag_id,
            job_level,
            soft_sla,
            hard_sla,
            run_owner,
            run_attempt_id,
            branch_metadata,
            organization_id,
        ) = record
        work = WorkInfo(
            id=str(id_),
            name=name,
            priority=priority,
            state=WorkState(state) if state else None,
            retry_limit=retry_limit,
            start_after=start_after,
            expire_in_seconds=int(expire_in.total_seconds()) if expire_in else 0,
            data=data,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
            keep_until=keep_until,
            dag_id=str(dag_id) if dag_id is not None else None,
            job_level=job_level,
            soft_sla=soft_sla,
            hard_sla=hard_sla,
            run_owner=run_owner,
            run_attempt_id=str(run_attempt_id) if run_attempt_id else None,
            branch_metadata=branch_metadata,
        )
        work._organization_id = organization_id
        return work

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_pool:
            await self._pool.close()
