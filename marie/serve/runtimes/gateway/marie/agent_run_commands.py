"""Gateway command for cancelling an organization-owned agent invocation."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    StringConstraints,
    ValidationError,
    field_validator,
)

from marie.auth.api_key_manager import APIKeyManager
from marie.job.common import JobStatus
from marie.scheduler.repository.plans import cancel_jobs
from marie.scheduler.state import WorkState

if TYPE_CHECKING:
    from marie.scheduler.psql import PostgreSQLJobScheduler
    from marie.scheduler.repository import JobRepository


class _CancelAgentRun(BaseModel):
    model_config = ConfigDict(extra='forbid')

    organization_id: UUID
    job_id: UUID
    requested_by: UUID
    reason: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    run_attempt_id: UUID | None = None
    run_created_at: AwareDatetime | None = None

    @field_validator('organization_id', 'job_id', 'requested_by', 'run_attempt_id')
    @classmethod
    def non_nil(cls, value: UUID | None) -> UUID | None:
        if value is not None and value.int == 0:
            raise ValueError('Expected a non-nil ID')
        return value


async def request_agent_cancellation(
    repository: JobRepository,
    *,
    job_id: str | UUID,
    organization_id: str | UUID,
    requested_by: str | UUID,
    reason: str,
    run_attempt_id: str | UUID | None = None,
    run_created_at: datetime | None = None,
    schema: str = 'marie_scheduler',
) -> dict[str, str | None]:
    """Authorize a package invocation and apply the normal job transition atomically."""
    async with repository._pool.acquire() as tx, tx.transaction():
        # A queued or suspended DAG has no active resolution loop. Match the
        # suspension store's DAG-before-job lock order and leave active owners alone.
        inactive_dag = None
        if repository.dag_owner is not None:
            inactive_dag = await tx.fetchval(
                f"""SELECT d.id FROM {schema}.dag d JOIN {schema}.job j ON j.dag_id=d.id
                    WHERE j.id=%s AND j.organization_id=%s AND d.state IN ('created','suspended')
                    FOR NO KEY UPDATE OF d""",
                job_id,
                organization_id,
            )
        # Publication, claim, reset and cancellation all serialize on the same row.
        job = await tx.fetchval(
            f"""SELECT jsonb_build_object(
                  'name',j.name,'state',j.state,'dag',j.dag_id,'owner',j.run_owner,
                  'attempt',j.run_attempt_id,'published',j.sandbox->>'published',
                  'created',j.created_on,'matches',%s::timestamptz IS NULL OR j.created_on=%s,
                  'ref_type',j.data#>>'{{metadata,ref_type}}','turn',j.data#>>'{{metadata,ref_id}}')
                FROM {schema}.job j WHERE j.id=%s AND j.organization_id=%s
                  AND j.data#>>'{{metadata,on}}'='agent_executor://agent/execute'
                  AND j.data#>>'{{metadata,op_params,workload}}'='repository-agent'
                  AND j.data#>>'{{metadata,agent_package_digest}}' ~ '^[0-9a-f]{{64}}$'
                FOR UPDATE""",
            run_created_at,
            run_created_at,
            job_id,
            organization_id,
        )
        if not job:
            raise LookupError('Agent run is unavailable')
        if not job['matches']:
            raise ValueError('Selected agent run has changed')
        state, attempt = job['state'], job['attempt']
        run_owner = None
        if state == 'cancelled':
            receipt = await tx.fetchval(
                f"""SELECT jsonb_build_object('attempt',r.run_attempt_id,'owner',a.run_owner)
                   FROM marie_runtime.agent_run_cancellation r
                   LEFT JOIN {schema}.job_attempt a ON a.run_attempt_id=r.run_attempt_id
                     AND a.job_id=r.job_id AND a.terminal_status='STOPPED' AND a.terminal_accepted
                   WHERE r.organization_id=%s AND r.job_id=%s AND r.run_created_at=%s""",
                organization_id,
                job_id,
                job['created'],
            )
            if receipt:
                attempt, run_owner = receipt['attempt'], receipt['owner']
        if run_attempt_id is not None and str(run_attempt_id) != attempt:
            raise ValueError('Selected agent attempt has changed')
        if job['published'] and job['published'] == attempt:
            state = 'completed'
        if state not in ('created', 'retry', 'active', 'suspended'):
            return {
                'job_id': str(job_id),
                'run_attempt_id': attempt,
                'state': state,
                'run_owner': run_owner,
            }

        if state == 'active':
            if not attempt or not job['owner']:
                raise ValueError('Selected job has no active attempt')
            accepted, _ = await repository.transition_job_attempt_terminal(
                connection=tx,
                schema=schema,
                job_id=str(job_id),
                queue_name=job['name'],
                dag_id=job['dag'],
                run_owner=job['owner'],
                run_attempt_id=attempt,
                scheduler_lease_owner=job['owner'],
                gateway_instance_id=None,
                terminal_status=JobStatus.STOPPED.value,
                source='gateway',
            )
        else:
            accepted = await tx.fetchval(cancel_jobs(schema, job['name'], [job_id]))
        if not accepted:
            raise ValueError('Selected agent run has changed')
        await tx.execute(
            """INSERT INTO marie_runtime.agent_run_cancellation
                   (organization_id,job_id,run_created_at,run_attempt_id,requested_by,reason)
               VALUES (%s,%s,%s,%s,%s,%s)
               ON CONFLICT (organization_id,job_id,run_created_at) DO NOTHING""",
            organization_id,
            job_id,
            job['created'],
            attempt,
            requested_by,
            reason,
        )
        if inactive_dag and str(inactive_dag) == job['dag']:
            phase = await tx.fetchval(
                f'SELECT {schema}.resolve_dag_state(%s)', inactive_dag
            )
            if repository.event_bus_enabled and phase in ('completed', 'failed'):
                await tx.execute(
                    f'SELECT {schema}.event_bus_publish_dag_phase(%s,%s)',
                    inactive_dag,
                    phase,
                )
        if job['ref_type'] == 'agent_turn':
            await tx.execute(
                """UPDATE marie_runtime.agent_thread SET pending_job_id=NULL,pending_turn_id=NULL,
                       updated_at=clock_timestamp()
                   WHERE organization_id=%s AND pending_job_id=%s AND pending_turn_id=%s""",
                organization_id,
                job_id,
                job['turn'],
            )
        if state == 'suspended':
            await tx.execute(
                f"""UPDATE marie_runtime.hitl_request r SET status='cancelled',updated_at=clock_timestamp()
                    FROM {schema}.job_suspension s WHERE s.job_id=%s AND s.organization_id=%s
                      AND s.state='cancelled' AND s.proposal->>'kind'='agent_tool'
                      AND r.job_id=s.job_id AND r.dag_id=s.dag_id
                      AND r.context_data->>'suspension_id'=s.id::text
                      AND r.context_data->>'organization_id'=s.organization_id::text
                      AND r.status IN ('pending','in_review','escalated')""",
                job_id,
                organization_id,
            )
    return {
        'job_id': str(job_id),
        'run_attempt_id': attempt,
        'state': 'cancelled',
        'run_owner': job['owner'] if state == 'active' else None,
    }


async def cancel_agent_run(message: dict, scheduler: PostgreSQLJobScheduler) -> dict:
    """Accept the Studio actor assertion only from a scoped service credential."""
    repository = scheduler.repository
    key = message.get('api_key')
    forbidden = {
        'status': 'error',
        'code': 'forbidden',
        'msg': 'Agent run cancellation is unavailable for this credential or organization.',
    }
    if not APIKeyManager.can_delegate_job_cancellation(key):
        return forbidden
    try:
        command = _CancelAgentRun.model_validate(
            {
                k: v
                for k, v in message.items()
                if k not in {'action_type', 'command', 'action', 'api_key'}
            }
        )
    except ValidationError:
        return {
            'status': 'error',
            'code': 'invalid_request',
            'msg': 'Supply an organization, job, requester and a reason of up to 500 characters.',
        }
    scope = APIKeyManager.job_event_scope(key)
    if scope:
        owner = scope.organization_id
    elif APIKeyManager.uses_default_job_organization(key):
        try:
            owner = await repository.get_default_job_organization()
        except ValueError:
            return forbidden
    else:
        return forbidden
    if owner != command.organization_id:
        return forbidden
    try:
        result = await request_agent_cancellation(
            repository,
            job_id=command.job_id,
            organization_id=owner,
            requested_by=command.requested_by,
            reason=command.reason,
            run_attempt_id=command.run_attempt_id,
            run_created_at=command.run_created_at,
        )
    except LookupError:
        return {
            'status': 'error',
            'code': 'not_found',
            'msg': 'Agent run is unavailable.',
        }
    except ValueError as exc:
        return {'status': 'error', 'code': 'conflict', 'msg': str(exc)}
    run_owner = result.pop('run_owner', None)
    if result['state'] == 'cancelled':
        job_id = str(command.job_id)
        work = await repository.get_job_by_id(job_id)
        if work and work.state == WorkState.CANCELLED:
            await scheduler.dag_service.resolve_dag_status_with_retry(
                job_id, work, source='gateway'
            )
        if run_owner and result['run_attempt_id']:
            await scheduler.job_manager.job_info_client().put_status(
                job_id,
                JobStatus.STOPPED,
                expected_attempt=(run_owner, result['run_attempt_id']),
            )
    return {'status': 'ok', **result}
