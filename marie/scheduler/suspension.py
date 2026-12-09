"""Durable waits bound to an existing job, session and execution attempt."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4, uuid5

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from marie.events.json_codec import dumps, loads
from marie.events.pattern import compile_pattern
from marie.events.publish import publish_tenant
from marie.scheduler.repository.plans import cancel_pending_jobs_for_dag
from marie.storage.database.postgres_pool import (
    AsyncPostgresConnection,
    AsyncPostgresConnectionPool,
)

_REASONS = frozenset(
    {
        'human_approval',
        'external_event',
        'timer',
        'webhook',
        'external_dependency',
        'manual_pause',
    }
)
_TERMINAL = frozenset({'completed', 'failed', 'cancelled', 'expired', 'skipped'})
_TABLE = 'marie_scheduler.job_suspension'


class SuspensionConflict(ValueError):
    """The wait is unavailable or conflicts with current execution authority."""


def _json(value: Any) -> bytes:
    return dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


async def _read_record(
    conn: AsyncPostgresConnection, query: str, *args: Any
) -> dict | None:
    value = await conn.fetchval(query, *args)
    return loads(value) if value is not None else None


def _scope(
    record: dict, organization_id: str, tenant_id: str, workspace_id: str | None
) -> None:
    if (record['organization_id'], record['tenant_id'], record['workspace_id']) != (
        str(organization_id),
        str(tenant_id),
        str(workspace_id) if workspace_id else None,
    ):
        raise SuspensionConflict('Suspension unavailable in this scope')


class SuspensionStore:
    """Persist waits and admit same-job continuations under database fences."""

    def __init__(self, pool: AsyncPostgresConnectionPool) -> None:
        self.pool = pool

    @asynccontextmanager
    async def _transaction(
        self, connection: AsyncPostgresConnection | None = None
    ) -> AsyncIterator[AsyncPostgresConnection]:
        if connection is not None:
            async with connection.transaction():
                yield connection
        else:
            async with self.pool.acquire() as conn, conn.transaction():
                yield conn

    async def _job(
        self, conn: AsyncPostgresConnection, job_id: str, *, require_active: bool = True
    ) -> tuple[dict, str, datetime]:
        scope = await conn.fetchval(
            "SELECT data->'hitl_scope' FROM marie_scheduler.job WHERE id=%s", job_id
        )
        if (
            not isinstance(scope, dict)
            or not {'organization_id', 'tenant_id'} <= scope.keys()
        ):
            raise SuspensionConflict('Job has no authoritative tenant scope')
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || %s::text,0))",
            scope['organization_id'],
        )
        tenant = await conn.fetchval(
            "SELECT status FROM marie_runtime.tenant WHERE organization_id=%s AND id=%s FOR SHARE",
            scope['organization_id'],
            scope['tenant_id'],
        )
        if tenant is None or (require_active and tenant != 'active'):
            raise SuspensionConflict('Tenant unavailable')
        dag_state = await conn.fetchval(
            'SELECT state FROM marie_scheduler.dag WHERE id=(SELECT dag_id FROM marie_scheduler.job WHERE id=%s) FOR UPDATE',
            job_id,
        )
        job = await _read_record(
            conn,
            'SELECT to_jsonb(j)::text FROM marie_scheduler.job j WHERE id=%s FOR UPDATE',
            job_id,
        )
        if not job or job['data'].get('hitl_scope') != scope:
            raise SuspensionConflict('Job authority changed')
        return job, dag_state, await conn.fetchval('SELECT clock_timestamp()')

    async def _wait(
        self,
        conn: AsyncPostgresConnection,
        suspension_id: str,
        *,
        require_active: bool = True,
    ) -> tuple[dict, dict, str, datetime]:
        job_id = await conn.fetchval(
            f'SELECT job_id FROM {_TABLE} WHERE id=%s', suspension_id
        )
        if job_id is None:
            raise SuspensionConflict('Suspension unavailable')
        job, dag_state, now = await self._job(
            conn, str(job_id), require_active=require_active
        )
        record = await _read_record(
            conn,
            f"SELECT (to_jsonb(s)-'checkpoint')::text FROM {_TABLE} s WHERE id=%s FOR UPDATE",
            suspension_id,
        )
        if record is None:
            raise SuspensionConflict('Suspension unavailable')
        return record, job, dag_state, now

    async def suspend(
        self,
        *,
        job_id: str,
        run_owner: str,
        run_attempt_id: str,
        reason: str,
        checkpoint: bytes,
        wait_pattern: dict,
        interrupt: dict,
        proposal: dict,
        expires_at: datetime,
        wake_at: datetime | None = None,
    ) -> dict:
        """Close the active segment and durably retain its checkpoint before teardown."""
        if reason not in _REASONS or (reason == 'timer') != (wake_at is not None):
            raise ValueError('Invalid suspension reason or timer')
        if not isinstance(checkpoint, bytes) or len(checkpoint) > 1024 * 1024:
            raise ValueError('Expected at most 1 MiB of encrypted checkpoint bytes')
        if expires_at.utcoffset() is None or wake_at and wake_at.utcoffset() is None:
            raise ValueError('Suspension deadlines require a timezone')
        if wake_at and wake_at >= expires_at:
            raise ValueError('Timer must precede suspension expiry')
        if not all(
            isinstance(value, dict) for value in (wait_pattern, interrupt, proposal)
        ):
            raise ValueError('Wait, interrupt and proposal must be objects')
        if reason == 'timer' and wait_pattern:
            raise ValueError('Timer event correlation is assigned by the scheduler')
        if reason != 'timer' and not {'source', 'type'} <= wait_pattern.keys():
            raise ValueError('A suspension requires an event source and type')
        compile_pattern(wait_pattern)
        metadata = {
            'reason': reason,
            'checkpoint_sha256': hashlib.sha256(checkpoint).hexdigest(),
            'wait_pattern': wait_pattern,
            'interrupt': interrupt,
            'proposal': proposal,
            'expires_at': expires_at.isoformat(),
            'wake_at': wake_at.isoformat() if wake_at else None,
        }
        encoded = _json(metadata)
        if len(encoded) > 64 * 1024:
            raise ValueError('Suspension metadata exceeds 64 KiB')
        digest = hashlib.sha256(encoded).hexdigest()
        ident = str(uuid5(UUID(run_attempt_id), 'marie:job-suspension'))
        async with self.pool.acquire() as conn, conn.transaction():
            job, dag_state, now = await self._job(conn, job_id)
            existing = await _read_record(
                conn,
                f"SELECT (to_jsonb(s)-'checkpoint')::text FROM {_TABLE} s WHERE run_attempt_id=%s",
                run_attempt_id,
            )
            if existing:
                if (
                    existing['job_id'],
                    existing['run_owner'],
                    existing['request_digest'],
                ) != (str(job_id), run_owner, digest):
                    raise SuspensionConflict('Conflicting suspension for this attempt')
                return existing
            if (
                job['state'] != 'active'
                or dag_state in _TERMINAL
                or job['run_owner'] != run_owner
                or job['run_attempt_id'] != str(run_attempt_id)
                or not job['run_lease_expires_at']
                or datetime.fromisoformat(job['run_lease_expires_at']) <= now
            ):
                raise SuspensionConflict(
                    'Suspension requires the active leased attempt'
                )
            deadline = (
                min(expires_at, datetime.fromisoformat(job['hard_sla']))
                if job['hard_sla']
                else expires_at
            )
            if deadline <= now or wake_at and wake_at >= deadline:
                raise SuspensionConflict('Suspension deadline has elapsed')
            scope = job['data']['hitl_scope']
            if job['session_id'] is None:
                job['session_id'] = str(uuid4())
                await conn.execute(
                    'UPDATE marie_scheduler.job SET session_id=%s WHERE id=%s',
                    job['session_id'],
                    job_id,
                )
            if reason == 'timer':
                wait_pattern = {
                    'source': [
                        f'urn:marie:timer:{scope["organization_id"]}:{scope["tenant_id"]}'
                    ],
                    'type': ['ai.marie.timer.elapsed.v1'],
                    'id': [ident],
                    'data': {
                        'suspension_id': [ident],
                        'generation': [job['suspension_generation'] + 1],
                    },
                }
            closed = await conn.fetchval(
                """UPDATE marie_scheduler.job_attempt SET attempt_state='suspended',terminal_status='SUSPENDED',
                    terminal_work_state='suspended',terminal_accepted=true,terminal_at=clock_timestamp(),
                    terminal_source='suspension',updated_on=clock_timestamp()
                    WHERE job_id=%s AND run_attempt_id=%s AND run_owner=%s
                      AND terminal_at IS NULL AND recovery_at IS NULL RETURNING true""",
                job_id,
                run_attempt_id,
                run_owner,
            )
            if not closed:
                raise SuspensionConflict('Execution attempt is no longer active')
            await conn.execute(
                f"""INSERT INTO {_TABLE}(id,job_id,dag_id,session_id,generation,run_attempt_id,run_owner,
                    organization_id,tenant_id,workspace_id,reason,checkpoint,request_digest,wait_pattern,
                    interrupt,proposal,expires_at,wake_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                ident,
                job_id,
                job['dag_id'],
                job['session_id'],
                job['suspension_generation'] + 1,
                run_attempt_id,
                run_owner,
                scope['organization_id'],
                scope['tenant_id'],
                scope.get('workspace_id'),
                reason,
                checkpoint,
                digest,
                Jsonb(wait_pattern, dumps=dumps),
                Jsonb(interrupt, dumps=dumps),
                Jsonb(proposal, dumps=dumps),
                deadline,
                wake_at,
            )
            await conn.execute(
                """UPDATE marie_scheduler.job SET state='suspended',suspension_generation=suspension_generation+1,
                    continuation_pending=false,run_owner=NULL,run_attempt_id=NULL,run_lease_expires_at=NULL,
                    lease_owner=NULL,lease_expires_at=NULL WHERE id=%s""",
                job_id,
            )
            await conn.execute(
                'SELECT marie_scheduler.resolve_dag_state(%s)', job['dag_id']
            )
            record = await _read_record(
                conn,
                f"SELECT (to_jsonb(s)-'checkpoint')::text FROM {_TABLE} s WHERE id=%s",
                ident,
            )
            await self._emit(conn, record, 'suspended', data=proposal)
            return record

    async def _emit(
        self,
        conn: AsyncPostgresConnection,
        record: dict,
        phase: str,
        *,
        data: dict | None = None,
    ) -> None:
        timer = phase == 'timer'
        await publish_tenant(
            conn,
            organization_id=UUID(record['organization_id']),
            tenant_id=UUID(record['tenant_id']),
            workspace_id=(
                UUID(record['workspace_id']) if record['workspace_id'] else None
            ),
            source=f'urn:marie:{"timer" if timer else "suspension"}:{record["organization_id"]}:{record["tenant_id"]}',
            type='ai.marie.timer.elapsed.v1' if timer else f'ai.marie.job.{phase}.v1',
            id=(
                record['id']
                if phase != 'resumed'
                else str(uuid5(UUID(record['id']), 'ready'))
            ),
            subject=record['job_id'],
            correlationid=record['dag_id'],
            data={
                **(data or {}),
                'job_id': record['job_id'],
                'dag_id': record['dag_id'],
                'session_id': record['session_id'],
                'suspension_id': record['id'],
                'generation': record['generation'],
                'reason': record['reason'],
            },
        )

    async def _ready(
        self,
        conn: AsyncPostgresConnection,
        record: dict,
        job: dict,
        dag_state: str,
        now: datetime,
    ) -> None:
        if record['cleanup_confirmed_at'] is None or record['resumed_at'] is None:
            return
        if (
            job['state'] != 'suspended'
            or dag_state in _TERMINAL
            or job['session_id'] != record['session_id']
            or job['suspension_generation'] != record['generation']
            or datetime.fromisoformat(record['expires_at']) <= now
        ):
            return
        active_tenant = await conn.fetchval(
            "SELECT status='active' FROM marie_runtime.tenant WHERE organization_id=%s AND id=%s",
            record['organization_id'],
            record['tenant_id'],
        )
        if not active_tenant:
            return
        await conn.execute("SET LOCAL marie.suspension_resume = 'on'")
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='created',continuation_pending=true,start_after=clock_timestamp() WHERE id=%s",
            job['id'],
        )
        await conn.execute(
            "UPDATE marie_scheduler.dag SET state='created' WHERE id=%s AND state='suspended'",
            job['dag_id'],
        )
        await self._emit(conn, record, 'resumed')
        if dag_state != 'suspended':
            await conn.execute(
                "SELECT pg_notify('dag_state_changed',json_build_object('dag_id',%s::text,'state',%s::text,'op','UPDATE')::text)",
                job['dag_id'],
                dag_state,
            )

    async def confirm_cleanup(self, suspension_id: str, *, run_attempt_id: str) -> dict:
        """Record the trusted supervisor's positive teardown acknowledgement."""
        async with self.pool.acquire() as conn, conn.transaction():
            record, job, dag_state, now = await self._wait(
                conn, suspension_id, require_active=False
            )
            if record['run_attempt_id'] != str(run_attempt_id):
                raise SuspensionConflict('Cleanup does not match the suspended attempt')
            if record['cleanup_confirmed_at'] is not None:
                return record
            record = await _read_record(
                conn,
                f"UPDATE {_TABLE} s SET cleanup_confirmed_at=clock_timestamp() WHERE id=%s RETURNING (to_jsonb(s)-'checkpoint')::text",
                suspension_id,
            )
            if record['state'] == 'resumed':
                await self._ready(conn, record, job, dag_state, now)
            return record

    async def resume(
        self,
        suspension_id: str,
        *,
        event: dict,
        organization_id: str,
        tenant_id: str,
        workspace_id: str | None = None,
        connection: AsyncPostgresConnection | None = None,
    ) -> dict:
        """Record an authorized event once and ready the existing job after cleanup."""
        if (
            not isinstance(event, dict)
            or event.get('specversion') != '1.0'
            or any(
                not isinstance(event.get(key), str) or not event[key]
                for key in ('id', 'source', 'type')
            )
            or len(_json(event)) > 64 * 1024
        ):
            raise ValueError('Expected a bounded CloudEvent')
        try:
            async with self._transaction(connection) as conn:
                record, job, dag_state, now = await self._wait(conn, suspension_id)
                _scope(record, organization_id, tenant_id, workspace_id)
                receipt = {
                    'suspension_id': record['id'],
                    'job_id': record['job_id'],
                    'generation': record['generation'],
                }
                if record['resume_event'] is not None:
                    if not await conn.fetchval(
                        f'SELECT resume_event=%s::jsonb FROM {_TABLE} WHERE id=%s',
                        Jsonb(event, dumps=dumps),
                        suspension_id,
                    ):
                        raise SuspensionConflict(
                            'Suspension already has a different wake event'
                        )
                    if record['state'] == 'resumed' and job['state'] == 'suspended':
                        await self._ready(conn, record, job, dag_state, now)
                    return receipt
                if (
                    record['state'] != 'waiting'
                    or job['state'] != 'suspended'
                    or dag_state in _TERMINAL
                    or job['suspension_generation'] != record['generation']
                    or job['session_id'] != record['session_id']
                    or datetime.fromisoformat(record['expires_at']) <= now
                    or not compile_pattern(record['wait_pattern'])(event)
                ):
                    raise SuspensionConflict('Event does not match a live suspension')
                record = await _read_record(
                    conn,
                    f"""UPDATE {_TABLE} s SET state='resumed',resume_event=%s,resumed_at=clock_timestamp()
                        WHERE id=%s RETURNING (to_jsonb(s)-'checkpoint')::text""",
                    Jsonb(event, dumps=dumps),
                    suspension_id,
                )
                await self._ready(conn, record, job, dag_state, now)
                return receipt
        except UniqueViolation as error:
            raise SuspensionConflict(
                'Event was already consumed by another wait generation'
            ) from error

    async def load(
        self,
        suspension_id: str,
        *,
        organization_id: str,
        tenant_id: str,
        run_owner: str,
        run_attempt_id: str,
        workspace_id: str | None = None,
    ) -> tuple[dict, bytes]:
        """Read a checkpoint only for the current, leased authorized continuation."""
        async with self.pool.acquire() as conn, conn.transaction():
            record, job, dag_state, now = await self._wait(conn, suspension_id)
            _scope(record, organization_id, tenant_id, workspace_id)
            self._continuation(record, job, dag_state, now, run_owner, run_attempt_id)
            checkpoint = await conn.fetchval(
                f'SELECT checkpoint FROM {_TABLE} WHERE id=%s', suspension_id
            )
            return record, bytes(checkpoint)

    @staticmethod
    def _continuation(
        record: dict,
        job: dict,
        dag_state: str,
        now: datetime,
        run_owner: str,
        run_attempt_id: str,
    ) -> None:
        if (
            record['state'] != 'resumed'
            or record['cleanup_confirmed_at'] is None
            or record['resume_event'] is None
            or job['state'] != 'active'
            or dag_state in _TERMINAL
            or job['session_id'] != record['session_id']
            or job['suspension_generation'] != record['generation']
            or job['run_owner'] != run_owner
            or job['run_attempt_id'] != str(run_attempt_id)
            or not job['run_lease_expires_at']
            or datetime.fromisoformat(job['run_lease_expires_at']) <= now
        ):
            raise SuspensionConflict(
                'Checkpoint requires the active authorized continuation'
            )

    async def execution(
        self, job_id: str, *, run_owner: str, run_attempt_id: str
    ) -> tuple[dict, dict | None]:
        """Read immutable task and session authority for the currently leased attempt."""
        async with self.pool.acquire() as conn, conn.transaction():
            job, dag_state, now = await self._job(conn, job_id)
            if (
                job['state'] != 'active'
                or dag_state in _TERMINAL
                or job['run_owner'] != run_owner
                or job['run_attempt_id'] != str(run_attempt_id)
                or not job['run_lease_expires_at']
                or datetime.fromisoformat(job['run_lease_expires_at']) <= now
            ):
                raise SuspensionConflict('Execution requires the active leased attempt')
            if job['session_id'] is None:
                job['session_id'] = str(uuid4())
                await conn.execute(
                    'UPDATE marie_scheduler.job SET session_id=%s WHERE id=%s',
                    job['session_id'],
                    job_id,
                )
            record = await _read_record(
                conn,
                f"SELECT (to_jsonb(s)-'checkpoint')::text FROM {_TABLE} s WHERE job_id=%s AND session_id=%s AND generation=%s",
                job_id,
                job['session_id'],
                job['suspension_generation'],
            )
            if record is not None:
                self._continuation(
                    record, job, dag_state, now, run_owner, run_attempt_id
                )
            job['effects'] = loads(
                await conn.fetchval(
                    "SELECT COALESCE(jsonb_agg(receipt ORDER BY created_at,id),'[]'::jsonb)::text FROM marie_scheduler.job_tool_effect WHERE job_id=%s AND session_id=%s",
                    job['id'],
                    job['session_id'],
                )
            )
            return job, record

    async def publish_effect(
        self,
        suspension_id: str,
        *,
        run_owner: str,
        run_attempt_id: str,
        tool_use_id: str,
        name: str,
        arguments: dict,
        organization_id: str,
        tenant_id: str,
        workspace_id: str | None = None,
    ) -> dict:
        """Publish an approved tool artifact once, atomically with its replay receipt."""
        async with self.pool.acquire() as conn, conn.transaction():
            record, job, dag_state, now = await self._wait(conn, suspension_id)
            _scope(record, organization_id, tenant_id, workspace_id)
            self._continuation(record, job, dag_state, now, run_owner, run_attempt_id)
            pending = record['interrupt']
            event = record['resume_event']
            decision = event.get('data')
            if (
                record['reason'] != 'human_approval'
                or event.get('source')
                != f'urn:marie:review:{record["organization_id"]}:{record["tenant_id"]}'
                or event.get('type') != 'ai.marie.review.completed.v1'
                or not isinstance(decision, dict)
                or decision.get('decision') != 'approve'
                or pending.get('tool_use_id') != tool_use_id
                or pending.get('name') != name
                or not await conn.fetchval(
                    f"SELECT interrupt->'arguments'=%s::jsonb FROM {_TABLE} WHERE id=%s",
                    Jsonb(arguments, dumps=dumps),
                    suspension_id,
                )
            ):
                raise SuspensionConflict(
                    'Tool effect does not match the approved interrupted call'
                )
            receipt = {
                'effect_id': str(uuid5(UUID(record['session_id']), tool_use_id)),
                'job_id': job['id'],
                'session_id': record['session_id'],
                'generation': record['generation'],
                'name': name,
                'arguments': pending['arguments'],
            }
            prior = await _read_record(
                conn,
                'SELECT receipt::text FROM marie_scheduler.job_tool_effect WHERE job_id=%s AND session_id=%s AND tool_use_id=%s',
                job['id'],
                record['session_id'],
                tool_use_id,
            )
            if prior is not None:
                if prior != receipt:
                    raise SuspensionConflict('Conflicting tool effect identity')
                return prior
            await conn.execute(
                '''INSERT INTO marie_scheduler.job_tool_effect(id,suspension_id,job_id,session_id,run_attempt_id,tool_use_id,receipt)
                VALUES (%s,%s,%s,%s,%s,%s,%s)''',
                receipt['effect_id'],
                suspension_id,
                job['id'],
                record['session_id'],
                run_attempt_id,
                tool_use_id,
                Jsonb(receipt, dumps=dumps),
            )
            return receipt

    async def receipt(
        self,
        job_id: str,
        *,
        run_owner: str | None = None,
        run_attempt_id: str | None = None,
    ) -> dict | None:
        """Recover a closed segment when its worker response or volatile status was lost."""
        if (run_owner is None) != (run_attempt_id is None):
            raise ValueError('Receipt lookup requires both attempt identity fields')
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                f"""SELECT jsonb_build_object('id',s.id,'generation',s.generation,'run_owner',s.run_owner,'run_attempt_id',s.run_attempt_id)
                    FROM {_TABLE} s JOIN marie_scheduler.job j ON j.id=s.job_id AND j.session_id=s.session_id
                    JOIN marie_scheduler.job_attempt a ON a.run_attempt_id=s.run_attempt_id
                    AND a.job_id=s.job_id AND a.run_owner=s.run_owner
                    WHERE s.job_id=%s AND s.cleanup_confirmed_at IS NOT NULL
                      AND a.attempt_state='suspended' AND a.terminal_accepted
                      AND ((%s::text IS NULL AND j.state='suspended' AND j.suspension_generation=s.generation)
                           OR (s.run_owner=%s AND s.run_attempt_id=%s::uuid))
                    ORDER BY s.generation DESC LIMIT 1""",
                job_id,
                run_owner,
                run_owner,
                run_attempt_id,
            )

    async def acknowledge(
        self,
        suspension_id: str,
        *,
        job_id: str,
        run_owner: str,
        run_attempt_id: str,
        generation: int,
    ) -> dict | None:
        """Verify a persisted closed segment without overwriting its successor."""
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                f"""SELECT jsonb_build_object('id',j.id,'state',j.state,'run_owner',j.run_owner,
                    'run_attempt_id',j.run_attempt_id,'suspension_generation',j.suspension_generation)
                    FROM {_TABLE} s JOIN marie_scheduler.job j ON j.id=s.job_id
                    JOIN marie_scheduler.job_attempt a ON a.run_attempt_id=s.run_attempt_id
                    WHERE s.id=%s AND s.job_id=%s AND s.run_owner=%s AND s.run_attempt_id=%s
                      AND s.generation=%s AND s.cleanup_confirmed_at IS NOT NULL
                      AND a.attempt_state='suspended' AND a.terminal_accepted
                      AND a.job_id=s.job_id AND a.run_owner=s.run_owner AND j.session_id=s.session_id""",
                suspension_id,
                job_id,
                run_owner,
                run_attempt_id,
                generation,
            )

    async def expire(
        self, limit: int = 100, *, queue_names: list[str] | None = None
    ) -> int:
        """Expire durable waits independently of active run-lease recovery."""
        async with self.pool.acquire() as conn:
            ids = await conn.fetch(
                f"""SELECT s.id FROM {_TABLE} s JOIN marie_scheduler.job j ON j.id=s.job_id
                    AND j.suspension_generation=s.generation AND j.state='suspended'
                    WHERE s.state IN ('waiting','resumed') AND s.expires_at<=clock_timestamp()
                    AND (%s::text[] IS NULL OR j.name=ANY(%s::text[])) ORDER BY s.expires_at LIMIT %s""",
                queue_names,
                queue_names,
                limit,
            )
        count = 0
        for row in ids:
            ident = row['id'] if isinstance(row, Mapping) else row[0]
            async with self.pool.acquire() as conn, conn.transaction():
                try:
                    record, job, _, now = await self._wait(
                        conn, str(ident), require_active=False
                    )
                except SuspensionConflict:
                    continue
                if (
                    record['state'] not in {'waiting', 'resumed'}
                    or job['state'] != 'suspended'
                    or job['suspension_generation'] != record['generation']
                    or datetime.fromisoformat(record['expires_at']) > now
                ):
                    continue
                await conn.execute(
                    "UPDATE marie_scheduler.job SET state='expired',completed_on=clock_timestamp() WHERE id=%s",
                    job['id'],
                )
                await conn.execute(
                    cancel_pending_jobs_for_dag(
                        'marie_scheduler',
                        job['dag_id'],
                        {
                            'on_complete': 'failed',
                            'cancel_reason': 'dag_failed',
                            'terminal_dag_state': 'failed',
                            'resolved_by_job_id': job['id'],
                        },
                    )
                )
                await conn.execute(
                    'SELECT marie_scheduler.resolve_dag_state(%s)', job['dag_id']
                )
                count += 1
        return count

    async def publish_due_timers(
        self, limit: int = 100, *, queue_names: list[str] | None = None
    ) -> int:
        """Publish due timer occurrences durably; the event router admits continuation."""
        async with self.pool.acquire() as conn:
            ids = await conn.fetch(
                f"""SELECT s.id FROM {_TABLE} s JOIN marie_scheduler.job j ON j.id=s.job_id
                    AND j.suspension_generation=s.generation AND j.state='suspended'
                    JOIN marie_runtime.tenant t ON t.id=s.tenant_id AND t.organization_id=s.organization_id
                    WHERE s.state='waiting' AND s.reason='timer' AND s.timer_emitted_at IS NULL
                    AND t.status='active' AND s.wake_at<=clock_timestamp() AND s.expires_at>clock_timestamp()
                    AND (%s::text[] IS NULL OR j.name=ANY(%s::text[])) ORDER BY s.wake_at LIMIT %s""",
                queue_names,
                queue_names,
                limit,
            )
        count = 0
        for row in ids:
            ident = row['id'] if isinstance(row, Mapping) else row[0]
            async with self.pool.acquire() as conn, conn.transaction():
                try:
                    record, job, dag_state, now = await self._wait(conn, str(ident))
                except SuspensionConflict:
                    continue
                if (
                    record['state'] != 'waiting'
                    or record['timer_emitted_at'] is not None
                    or job['state'] != 'suspended'
                    or dag_state in _TERMINAL
                    or job['suspension_generation'] != record['generation']
                    or datetime.fromisoformat(record['expires_at']) <= now
                ):
                    continue
                await self._emit(conn, record, 'timer')
                await conn.execute(
                    f'UPDATE {_TABLE} SET timer_emitted_at=clock_timestamp() WHERE id=%s',
                    ident,
                )
                count += 1
        return count
