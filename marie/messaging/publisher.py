"""Append organization-owned job lifecycle occurrences to the scheduler event log."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from marie.events.publish import publish_organization
from marie.storage.database.postgres_pool import AsyncPostgresConnection

UNBOUND_JOB_EVENTS = (
    "unavailable: configure organization_id on the submitting credential"
)
DISABLED_JOB_EVENTS = "disabled: event_bus.enabled is false"

JobPhase = Literal['accepted', 'scheduled', 'started', 'failed', 'completed']


@dataclass(frozen=True)
class JobEventScope:
    organization_id: UUID

    @classmethod
    def from_binding(cls, binding: dict) -> JobEventScope:
        """Read the event owner from a trusted registration or credential."""
        if any(
            binding.get(field) is not None for field in ('tenant_id', 'workspace_id')
        ):
            raise ValueError(
                'Job event grants are organization-wide and cannot include tenant_id or workspace_id'
            )
        org = UUID(str(binding['organization_id']))
        if not org.int:
            raise ValueError('Job event ownership requires a non-nil organization UUID')
        return cls(org)


async def publish_job_event(
    conn: AsyncPostgresConnection,
    scope: JobEventScope,
    job_id: str,
    queue: str,
    phase: JobPhase,
    depth: int = 0,
) -> None:
    """Append the phase once per submission, including across scheduler retries."""
    await publish_organization(
        conn,
        organization_id=scope.organization_id,
        source=f'urn:marie:job:{scope.organization_id}',
        type=f'{queue}.{phase}',
        id=f'{job_id}/{phase}',
        subject=job_id,
        correlationid=job_id,
        data={'job_id': job_id, 'status': phase},
        extensions={'mariedepth': depth},
    )
