"""Append tenant-owned job lifecycle occurrences to the scheduler event log."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from marie.events.publish import publish_tenant
from marie.storage.database.postgres_pool import AsyncPostgresConnection

UNBOUND_JOB_EVENTS = (
    "unavailable: configure organization_id and tenant_id on the submitting credential"
)
DISABLED_JOB_EVENTS = "disabled: event_bus.enabled is false"

JobPhase = Literal['accepted', 'scheduled', 'started', 'failed', 'completed']


@dataclass(frozen=True)
class JobEventScope:
    organization_id: UUID
    tenant_id: UUID
    workspace_id: UUID | None = None

    @classmethod
    def from_binding(cls, binding: dict) -> JobEventScope:
        """Read UUIDs from an authenticated registration or deployment binding."""
        org = UUID(str(binding['organization_id']))
        tenant = UUID(str(binding['tenant_id']))
        workspace = binding.get('workspace_id')
        workspace = UUID(str(workspace)) if workspace is not None else None
        if not org.int or not tenant.int or workspace is not None and not workspace.int:
            raise ValueError('Job event ownership requires non-nil UUIDs')
        return cls(org, tenant, workspace)


async def publish_job_event(
    conn: AsyncPostgresConnection,
    scope: JobEventScope,
    job_id: str,
    queue: str,
    phase: JobPhase,
    depth: int = 0,
) -> None:
    """Append the phase once per submission, including across scheduler retries."""
    await publish_tenant(
        conn,
        organization_id=scope.organization_id,
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        source=f'urn:marie:job:{scope.organization_id}:{scope.tenant_id}',
        type=f'{queue}.{phase}',
        id=f'{job_id}/{phase}',
        subject=job_id,
        correlationid=job_id,
        data={'job_id': job_id, 'status': phase},
        extensions={'mariedepth': depth},
    )
