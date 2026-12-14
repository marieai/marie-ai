"""Durable worker targeting for the single-delivery attempt protocol."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from marie.storage.database.postgres_pool import AsyncPostgresConnection as Tx
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


def digest(value: Any) -> str:
    """Return a canonical digest without storing task or document content."""
    raw = json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


class AttemptStore:
    def __init__(self, schema: str):
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', schema):
            raise ValueError('Invalid schema')
        self.schema = schema

    async def reserve(
        self,
        pool: AsyncPostgresConnectionPool,
        job: UUID | str,
        attempt: UUID | str,
        owner: str,
        epoch: int,
        worker: UUID | None,
        token: str,
    ) -> bool:
        """Commit the new target before sending a single-delivery RPC."""
        async with pool.acquire() as tx, tx.transaction():
            return await self.target(
                tx, job, attempt, owner, epoch, worker, proof=digest(token)
            )

    async def target(
        self,
        tx: Tx,
        job: UUID | str,
        attempt: UUID | str,
        owner: str,
        epoch: int,
        worker: UUID | None,
        *,
        proof: str | None = None,
    ) -> bool:
        """CAS a pending dispatch. A null target closes an all-busy attempt."""
        s = self.schema
        if not await tx.fetchval(
            f"""SELECT true FROM {s}.job WHERE id=%s AND run_attempt_id=%s AND run_owner=%s
                 AND organization_id IS NOT NULL
                 AND (sandbox IS NULL OR NOT sandbox ?| ARRAY['published','revoked'])
                 AND state='active' AND run_lease_expires_at>clock_timestamp() FOR UPDATE""",
            job,
            attempt,
            owner,
        ):
            return False
        new = {
            'proof': proof,
            'state': 'pending' if worker else 'closed',
            'epoch': epoch + 1,
            'worker': str(worker) if worker else None,
        }
        # A fresh attempt starts with empty metadata. Never overwrite another
        # execution protocol's claim. Retarget only our own pending epoch.
        targeted = await tx.fetchval(
            f"""UPDATE {s}.job_attempt SET metadata=jsonb_set(metadata,'{{sandbox}}',%s)
               WHERE job_id=%s AND run_attempt_id=%s AND run_owner=%s AND terminal_at IS NULL AND recovery_at IS NULL
               AND ((metadata='{{}}'::jsonb AND %s=0) OR metadata->'sandbox' @> %s)
               RETURNING true""",
            Jsonb(new),
            job,
            attempt,
            owner,
            epoch,
            Jsonb({'state': 'pending', 'epoch': epoch}),
        )
        if targeted and epoch == 0:
            # Fence legacy completion before the first delivery, including all-busy retries.
            await tx.execute(
                f"UPDATE {s}.job SET sandbox='{{}}'::jsonb WHERE id=%s AND sandbox IS NULL",
                job,
            )
        return bool(targeted)
