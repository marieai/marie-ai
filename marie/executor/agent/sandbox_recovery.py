"""Persist launch settlement independently of ticket and result lifetime."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any, TypeVar
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from deploy.marie_sandbox.workload_contract import contract_for
from marie.executor.agent.sandbox_allocation import SandboxStore
from marie.executor.agent.sandbox_contracts import (
    GCE_DELETE_SUFFIXES,
    AttemptDeployment,
    Binding,
    Claim,
)
from marie.executor.agent.sandbox_provider import (
    Allocation,
    CleanupProvider,
    Observation,
    Provider,
    ToolDispatch,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

LOG = logging.getLogger(__name__)
_T = TypeVar('_T')
_FIELDS = set(
    """settled aws_arn aws_qualifier aws_session release_digest invoke_deadline max_lifetime invoke_started
gce_project gce_zone gce_name gce_image_id gce_owner insert_uuid insert_operation
instance_id disk_id guest_pin gce_error s3_input_version s3_output_version""".split()
) | {
    'delete_' + field + suffix
    for suffix in GCE_DELETE_SUFFIXES
    for field in ('started', 'uuid', 'operation', 'error')
}


class Lifecycle:
    def __init__(self, pool: AsyncPostgresConnectionPool, schema: str):
        self.pool = pool
        self.store = SandboxStore(schema)
        self.s = schema

    def restore(self, row: dict, expected: Claim | None = None) -> Allocation:
        """Validate a recorded allocation before using it for execution or cleanup."""
        claim = Claim.model_validate(row['claim'])
        if expected is not None and claim != expected:
            raise PermissionError('Claim mismatch')
        c = claim.claim_input
        b = Binding.model_validate(row['binding'])
        if (
            Claim.bind(c, b) != claim
            or str(c.job_id) != row['job_id']
            or str(c.run_attempt_id) != row['run_attempt_id']
        ):
            raise ValueError('Inconsistent execution resource')
        data = row['provider_data']

        async def remember(change: dict) -> None:
            if change.keys() - _FIELDS or any(
                type(v) not in (bool, int, str)
                or len(str(v)) > 1024
                or '://' in str(v)
                or '?' in str(v)
                for v in change.values()
            ):
                raise ValueError('Invalid provider metadata')
            if 'settled' in change and change['settled'] is not True:
                raise ValueError('Invalid launch settlement')
            intent = (
                'running'
                if 'invoke_started' in change
                else (
                    'launching'
                    if change.keys() & {'insert_uuid', 'aws_session'}
                    else None
                )
            )
            # Do not regress a late observation, even after cleanup takeover.
            if not await self.pool.fetchval(
                f"""UPDATE {self.s}.execution_resource
                SET provider_data=provider_data||%s,version=version+1
                WHERE run_attempt_id=%s AND claim=%s AND (%s OR (phase=%s AND cleanup='pending' AND deadline>clock_timestamp())) AND NOT EXISTS (
                  SELECT FROM jsonb_each(%s) kv WHERE provider_data ? kv.key AND provider_data->kv.key<>kv.value
                  AND kv.key<>'gce_error') RETURNING true""",
                Jsonb(change),
                c.run_attempt_id,
                Jsonb(row['claim']),
                intent is None,
                intent,
                Jsonb(change),
            ):
                raise PermissionError('Provider identity changed')
            data.update(change)

        return Allocation(
            claim,
            b,
            datetime.fromisoformat(row['deadline']).astimezone(UTC),
            data,
            remember,
        )

    async def check(self, claim: Claim, phase: str | None = None) -> dict:
        """Verify ownership, optionally advance one phase and return authorized metadata."""
        async with self.pool.acquire() as tx, tx.transaction():
            current = await self.store.revalidate(tx, claim)
            if current is None:
                raise PermissionError('Sandbox attempt lost authority')
            version, metadata = current
            if phase and not await self.store.advance(
                tx, claim.handle.attempt_id, version, phase
            ):
                raise PermissionError('Spent sandbox phase')
            return metadata

    async def load(self, claim: Claim) -> Allocation:
        """Rehydrate only the worker's recorded allocation."""
        row = await self.pool.fetchval(
            f"""SELECT to_jsonb(a) FROM {self.s}.execution_resource a
            WHERE run_attempt_id=%s""",
            claim.handle.attempt_id,
        )
        return self.restore(row, claim)

    async def run_claimed(
        self,
        item: Allocation,
        provider: Provider,
        payload: bytes,
        *,
        monitor: bool = True,
        tool_dispatch: ToolDispatch | None = None,
    ) -> bytes:
        """Run once, leaving validated publication to the worker callback."""

        async def run() -> bytes:
            await provider.start(item)
            await self.check(item.claim, 'ready')
            await self.check(item.claim, 'running')
            if tool_dispatch is not None:
                return await provider.invoke(item, payload, tool_dispatch=tool_dispatch)
            return await provider.invoke(item, payload)

        await self.check(item.claim, 'launching')
        if monitor:
            return await self.while_authorized(item, run())
        return await run()

    async def while_authorized(
        self, item: Allocation, operation: Coroutine[Any, Any, _T]
    ) -> _T:
        """Interrupt host or guest work when its claim or deadline expires."""
        task = asyncio.create_task(operation)
        try:
            async with asyncio.timeout(
                (item.deadline - datetime.now(UTC)).total_seconds()
            ):
                while not task.done():
                    await asyncio.wait((task,), timeout=0.8)
                    await self.check(item.claim)
                return task.result()
        finally:
            task.cancel()
            await asyncio.wait((task,), timeout=0.25)
            if task.done() and not task.cancelled():
                task.exception()

    async def cleanup(
        self,
        attempt: UUID,
        *,
        provider: CleanupProvider,
        worker: Claim | None = None,
        fallback: bool = False,
    ) -> bool:
        """Lease cleanup separately. A failed disposal cannot undo a winner."""
        token = uuid4()
        async with self.pool.acquire() as tx, tx.transaction():
            initial = await tx.fetchval(
                f"""SELECT to_jsonb(a) FROM {self.s}.execution_resource a
                 WHERE run_attempt_id=%s AND cleanup='pending' AND (cleanup_until IS NULL OR cleanup_until<clock_timestamp())""",
                attempt,
            )
            if not initial:
                return False
            if fallback and (
                worker is None
                or initial['phase'] != 'running'
                or initial['plugin_disposition'] != 'not_extractable'
            ):
                raise PermissionError('No authenticated fallback disposition')
            item = self.restore(initial, worker)
            if initial['phase'] != 'terminal':
                active = await self.store.revalidate(tx, item.claim)
                if (active and worker is None) or (fallback and not active):
                    return False
            unstarted = initial['phase'] == 'intent'
            leased = await tx.fetchval(
                f"""UPDATE {self.s}.execution_resource a SET
                phase=CASE WHEN %s THEN phase ELSE 'terminal' END,
                cleanup_owner=%s,cleanup_until=clock_timestamp()+interval '30 seconds',version=version+1
                WHERE run_attempt_id=%s AND version=%s AND cleanup='pending'
                RETURNING true""",
                fallback,
                token,
                attempt,
                initial['version'],
            )
            if not leased:
                return False
        ok = unstarted
        if not ok:
            try:
                async with asyncio.timeout(20):
                    observation = await provider.dispose(item)
                    ok = observation == Observation.DISPOSED or (
                        observation == Observation.ABSENT
                        and item.provider_data.get('settled') is True
                    )
            except Exception as error:
                LOG.warning(
                    'Sandbox cleanup uncertain attempt=%s error=%s',
                    attempt,
                    type(error).__name__,
                )
        async with self.pool.acquire() as tx, tx.transaction():
            confirmed = await tx.fetchval(
                f"""UPDATE {self.s}.execution_resource SET
            cleanup=CASE WHEN %s THEN 'confirmed' ELSE 'pending' END,cleanup_owner=NULL,cleanup_until=NULL,
            first_failure=CASE WHEN %s THEN first_failure ELSE coalesce(first_failure,clock_timestamp()) END,
            cleanup_failures=cleanup_failures+%s,version=version+1,
            next_retry=clock_timestamp()+interval '1 second'*least(300,power(2,least(cleanup_failures,9)))
            WHERE run_attempt_id=%s AND cleanup_owner=%s AND cleanup_until>clock_timestamp() RETURNING cleanup='confirmed'""",
                ok,
                ok,
                int(not ok),
                attempt,
                token,
            )
            if confirmed and (
                contract_for(item.binding.target.selector).run_review
                or (
                    item.binding.target.contract == 'repository_agent'
                    and self.s == 'marie_scheduler'
                )
            ):
                wait = await tx.fetchval(
                    f'SELECT id FROM {self.s}.job_suspension WHERE run_attempt_id=%s AND cleanup_confirmed_at IS NULL',
                    attempt,
                )
                if wait:
                    from marie.scheduler.suspension import SuspensionStore

                    await SuspensionStore(self.pool).confirm_cleanup(
                        str(wait), run_attempt_id=str(attempt), connection=tx
                    )
        return bool(confirmed)

    async def recover(
        self,
        *,
        node: str | None = None,
        provider: CleanupProvider,
        cloud: AttemptDeployment | None = None,
    ) -> None:
        """Reconcile one node or an authorized cloud worker's installed runtime."""
        if node and cloud is None:
            scope = "a.claim->'handle'->>'provider'='self_hosted' AND a.claim->'handle'->>'target'=%s"
            params = (node,)
        elif node is None and cloud and cloud.runtime.provider != 'self_hosted':
            scope = "a.binding->'runtime'=%s AND a.binding->>'image_digest'=%s"
            params = (Jsonb(cloud.runtime.model_dump(mode='json')), cloud.image_digest)
        else:
            raise ValueError('Missing recovery scope')
        while True:
            try:
                due = await self.pool.fetchval(
                    f"""SELECT jsonb_agg(to_jsonb(d)) FROM (
                    SELECT a.run_attempt_id,clock_timestamp()>a.settlement_bound AS overdue,
                    extract(epoch from (clock_timestamp()-a.created_at))::int age
                    FROM {self.s}.execution_resource a LEFT JOIN {self.s}.job j ON j.id=a.job_id
                    LEFT JOIN {self.s}.job_attempt t ON t.run_attempt_id=a.run_attempt_id
                    WHERE a.cleanup='pending' AND a.next_retry<=clock_timestamp()
                    AND ({scope})
                    AND (a.cleanup_until IS NULL OR a.cleanup_until<clock_timestamp())
                    AND (a.phase='terminal' OR a.deadline<=clock_timestamp() OR t.run_attempt_id IS NULL
                         OR j.run_attempt_id IS DISTINCT FROM a.run_attempt_id OR j.state<>'active'
                         OR j.run_lease_expires_at<=clock_timestamp() OR t.terminal_at IS NOT NULL)
                    ORDER BY next_retry LIMIT 8) d""",
                    *params,
                )

                async def reap(entry: dict) -> None:
                    LOG.log(
                        logging.ERROR if entry['overdue'] else logging.INFO,
                        'Sandbox orphan attempt=%s age_seconds=%d overdue=%s',
                        entry['run_attempt_id'],
                        entry['age'],
                        entry['overdue'],
                    )
                    try:
                        await self.cleanup(
                            UUID(entry['run_attempt_id']), provider=provider
                        )
                    except Exception as exc:
                        # Quarantine malformed inventory without starving later rows.
                        LOG.error(
                            'Failed to recover sandbox attempt=%s error=%s',
                            entry['run_attempt_id'],
                            type(exc).__name__,
                        )
                        await self.pool.execute(
                            f"""UPDATE {self.s}.execution_resource
                            SET next_retry=clock_timestamp()+interval '1 minute',
                                first_failure=coalesce(first_failure,clock_timestamp()),
                                cleanup_failures=cleanup_failures+1
                            WHERE run_attempt_id=%s AND cleanup='pending'
                                AND (cleanup_until IS NULL OR cleanup_until<clock_timestamp())""",
                            entry['run_attempt_id'],
                        )

                await asyncio.gather(*(reap(entry) for entry in due or []))
            except Exception as error:
                LOG.warning(
                    'Sandbox recovery unavailable error=%s', type(error).__name__
                )
            await asyncio.sleep(2)
