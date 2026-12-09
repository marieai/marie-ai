"""Admit a human review into the existing assigned-user Studio queue."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from marie.events.json_codec import dumps, loads
from marie.events.targets import TargetRejected, lock_delivery_target
from marie.job.common import validate_job_suspension
from marie.storage.database.postgres_pool import AsyncPostgresConnection


async def lock_suspension(
    conn: AsyncPostgresConnection,
    suspension_id: str,
    org: str,
    tenant: str,
    workspace: str | None,
) -> dict[str, Any]:
    """Lock public continuation authority in tenant, DAG and job order."""
    await conn.execute(
        "SELECT pg_advisory_xact_lock_shared(hashtextextended('event-rule:'||%s::uuid::text,0))",
        org,
    )
    active = await conn.fetchval(
        "SELECT 1 FROM marie_runtime.tenant WHERE organization_id=%s AND id=%s AND status='active' FOR SHARE",
        org,
        tenant,
    )
    if not active:
        raise TargetRejected('Suspension tenant is unavailable')
    ids = await conn.fetchrow(
        '''SELECT job_id,dag_id FROM marie_scheduler.job_suspension
           WHERE id=%s AND organization_id=%s AND tenant_id=%s
             AND workspace_id IS NOT DISTINCT FROM %s::uuid''',
        suspension_id,
        org,
        tenant,
        workspace,
    )
    if not ids:
        raise TargetRejected('Suspension unavailable in this scope')
    await conn.fetchval(
        'SELECT id FROM marie_scheduler.dag WHERE id=%s FOR UPDATE', ids[1]
    )
    await conn.fetchval(
        'SELECT id FROM marie_scheduler.job WHERE id=%s FOR UPDATE', ids[0]
    )
    record = await conn.fetchval(
        '''SELECT jsonb_build_object('id',s.id,'job_id',s.job_id,'dag_id',s.dag_id,
            'session_id',s.session_id,'generation',s.generation,'reason',s.reason,'state',s.state,
            'proposal',s.proposal,'resume_event',s.resume_event,'unexpired',s.expires_at>clock_timestamp(),
            'job_state',j.state,'job_generation',j.suspension_generation,'job_session_id',j.session_id,
            'queue',j.name,'fabric_group_id',j.data#>>'{metadata,fabric_group_id}')
           FROM marie_scheduler.job_suspension s JOIN marie_scheduler.job j ON j.id=s.job_id
           WHERE s.id=%s AND j.dag_id=s.dag_id
             AND j.data#>>'{hitl_scope,organization_id}'=%s
             AND j.data#>>'{hitl_scope,tenant_id}'=%s
             AND (j.data#>>'{hitl_scope,workspace_id}') IS NOT DISTINCT FROM %s
           FOR SHARE OF s''',
        suspension_id,
        str(org),
        str(tenant),
        str(workspace) if workspace else None,
    )
    if not record:
        raise TargetRejected('Suspension job authority changed')
    return record


def suspension_marker(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TargetRejected('Resume input requires a suspension reference')
    try:
        return validate_job_suspension(
            {
                'id': payload['suspension_id'],
                'generation': payload['generation'],
            }
        )
    except (KeyError, ValueError):
        raise TargetRejected('Invalid suspension reference') from None


async def admit_review(pool, delivery_id, binding, event, payload, workspace_id):
    if not isinstance(payload, dict):
        raise TargetRejected(
            'Human review requires document and producing job references'
        )
    try:
        job_id = UUID(str(payload['job_id']))
        dag_id = UUID(str(payload['dag_id']))
        document = payload['document_id']
        revision = payload['document_revision']
        if (
            not isinstance(document, str)
            or not document
            or type(revision) is not int
            or revision < 1
        ):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise TargetRejected('Invalid human review references') from None
    assignee = UUID(str(binding['assigned_user_id']))
    org = binding['organization_id']
    tenant = binding['tenant_id']
    context = {
        'organization_id': org,
        'tenant_id': tenant,
        'workspace_id': workspace_id and str(workspace_id),
        'delivery_id': delivery_id,
        'source': event['source'],
        'event_id': event['id'],
        'document_id': document,
        'document_revision': revision,
    }
    marker = suspension_marker(payload) if 'suspension_id' in payload else None
    if marker:
        context.update(suspension_id=marker['id'], generation=marker['generation'])
    async with pool.acquire() as conn:
        async with conn.transaction():
            if marker:
                record = await lock_suspension(
                    conn, marker['id'], org, tenant, workspace_id
                )
                expected = {
                    **record['proposal'],
                    'job_id': record['job_id'],
                    'dag_id': record['dag_id'],
                    'suspension_id': record['id'],
                    'generation': record['generation'],
                    'reason': record['reason'],
                    'session_id': record['session_id'],
                }
                if (
                    record['reason'] != 'human_approval'
                    or payload != expected
                    or event.get('data') != expected
                    or event.get('id') != marker['id']
                    or event.get('source') != f'urn:marie:suspension:{org}:{tenant}'
                    or event.get('type') != 'ai.marie.job.suspended.v1'
                ):
                    raise TargetRejected(
                        'Producing suspension does not match the public review proposal'
                    )
            await lock_delivery_target(conn, delivery_id, org, tenant)
            # Keep assignment and producing-job authorization valid through the insert.
            member = await conn.fetchval(
                """SELECT 1 FROM marie_studio.organization_membership
                   WHERE organization_id=%s::uuid AND user_id=%s AND status='active' FOR SHARE""",
                org,
                assignee,
            )
            if not member:
                raise TargetRejected('Assigned reviewer is unavailable')
            existing = await conn.fetchrow(
                """SELECT id, context_data, job_id, dag_id, request_payload=%s::jsonb FROM marie_studio.hitl_request WHERE id=%s::uuid""",
                Jsonb(payload, dumps=dumps),
                delivery_id,
            )
            if not existing:
                if marker:
                    if (
                        record['state'] != 'waiting'
                        or record['job_state'] != 'suspended'
                        or not record['unexpired']
                        or record['job_generation'] != marker['generation']
                        or record['session_id'] != record['job_session_id']
                    ):
                        raise TargetRejected(
                            'Producing suspension is no longer awaiting review'
                        )
                    job = True
                else:
                    job = await conn.fetchval(
                        """SELECT 1 FROM marie_scheduler.job j
                       CROSS JOIN LATERAL (SELECT COALESCE(j.data->'hitl_scope',
                           CASE WHEN j.data ? 'event_binding'
                                  OR j.data ?& ARRAY['event_source_registration_id','event_credential_id']
                                THEN j.data->'metadata' END) AS scope) trusted
                       WHERE j.id=%s AND j.dag_id=%s AND j.state='completed'
                         AND j.output @> (%s::jsonb - 'job_id' - 'dag_id')
                         AND trusted.scope->>'organization_id'=%s AND trusted.scope->>'tenant_id'=%s
                         AND (%s::text IS NULL OR trusted.scope->>'workspace_id'=%s)
                       FOR SHARE OF j""",
                        job_id,
                        dag_id,
                        Jsonb(payload, dumps=dumps),
                        org,
                        tenant,
                        context['workspace_id'],
                        context['workspace_id'],
                    )
                if not job:
                    raise TargetRejected('Producing job unavailable in review scope')
                await conn.execute(
                    """INSERT INTO marie_studio.hitl_request
                        (id,job_id,dag_id,node_task_id,request_type,status,priority,title,assigned_user_ids,
                         assigned_roles,escalate_user_ids,context_data,request_payload,updated_at)
                       VALUES (%s::uuid,%s,%s,%s,'approval','pending','medium',%s,%s::uuid[],'{}','{}',%s,%s,NOW())
                       ON CONFLICT (id) DO NOTHING""",
                    delivery_id,
                    job_id,
                    dag_id,
                    str(job_id),
                    binding['title'],
                    [assignee],
                    Jsonb(context),
                    Jsonb(payload, dumps=dumps),
                )
                existing = await conn.fetchrow(
                    """SELECT id, context_data, job_id, dag_id, request_payload=%s::jsonb FROM marie_studio.hitl_request WHERE id=%s::uuid""",
                    Jsonb(payload, dumps=dumps),
                    delivery_id,
                )
            if (
                not existing
                or existing[1] != context
                or existing[2] != job_id
                or existing[3] != dag_id
                or not existing[4]
            ):
                raise TargetRejected(
                    'Review identity conflicts with an existing request'
                )
            receipt = {'delivery_id': delivery_id, 'review_id': delivery_id}
            confirmed = await conn.fetchval(
                """UPDATE marie_scheduler.event_delivery SET receipt=%s::jsonb WHERE id=%s::uuid
                   AND organization_id=%s::uuid AND tenant_id=%s::uuid AND (status='in_flight' OR receipt=%s::jsonb)
                   AND (receipt IS NULL OR receipt=%s::jsonb) RETURNING id""",
                Jsonb(receipt),
                delivery_id,
                org,
                tenant,
                Jsonb(receipt),
                Jsonb(receipt),
            )
            if not confirmed:
                raise TargetRejected('Review is no longer authorized for delivery')
    return receipt


async def validate_suspension_review(
    conn: AsyncPostgresConnection,
    event: dict[str, Any],
    payload: dict[str, Any],
    record: dict[str, Any],
    binding: dict[str, Any],
    workspace: str | None,
) -> None:
    """Verify both approval and denial against Studio's audited final vote."""
    org, tenant = binding['organization_id'], binding['tenant_id']
    try:
        review_id = str(UUID(str(payload['review_id'])))
    except (KeyError, TypeError, ValueError):
        raise TargetRejected(
            'A recorded review is required to resume human approval'
        ) from None
    if (
        event.get('source') != f'urn:marie:review:{org}:{tenant}'
        or event.get('id') != review_id
        or event.get('type') != 'ai.marie.review.completed.v1'
    ):
        raise TargetRejected('Resume requires the native review authority')
    await conn.fetchrow(
        '''SELECT r.id FROM marie_studio.hitl_request r JOIN marie_studio.organization_membership m
           ON m.organization_id=%s::uuid AND m.user_id=r.responded_by
           WHERE r.id=%s::uuid FOR SHARE OF r,m''',
        org,
        review_id,
    )
    decision = await conn.fetchval(
        'SELECT marie_scheduler.event_review_decision(%s::uuid)', review_id
    )
    if not decision or (
        decision['organization_id'],
        decision['tenant_id'],
        decision['workspace_id'],
        decision['binding'],
    ) != (
        str(org),
        str(tenant),
        str(workspace) if workspace else None,
        binding['approval_binding'],
    ):
        raise TargetRejected('Final review is unavailable in this binding and scope')
    original = decision['data']
    expected_proposal = {
        **record['proposal'],
        'job_id': record['job_id'],
        'dag_id': record['dag_id'],
        'suspension_id': record['id'],
        'generation': record['generation'],
        'reason': record['reason'],
        'session_id': record['session_id'],
    }
    expected_data = {
        'review_id': review_id,
        'decision': decision['decision'],
        'binding': decision['binding'],
        'document_id': decision['document_id'],
        'document_revision': decision['document_revision'],
        'suspension_id': record['id'],
        'generation': record['generation'],
    }
    if (
        original != expected_proposal
        or event.get('data') != expected_data
        or payload != expected_data
        or decision['decision'] not in ('approve', 'reject')
        or decision['origin'].get('id') != record['id']
        or decision['origin'].get('source') != f'urn:marie:suspension:{org}:{tenant}'
        or decision['origin'].get('type') != 'ai.marie.job.suspended.v1'
    ):
        raise TargetRejected(
            'Completion event does not match the recorded suspension decision'
        )


async def approved_input(conn, review: tuple[str, str, str, str | None, str, str, int]):
    review_id, org, tenant, workspace, binding, document_id, revision = review
    await conn.fetchrow(
        """SELECT r.id FROM marie_studio.hitl_request r JOIN marie_studio.organization_membership m
           ON m.organization_id=%s::uuid AND m.user_id=r.responded_by
           WHERE r.id=%s::uuid FOR SHARE OF r,m""",
        org,
        review_id,
    )
    row = await conn.fetchval(
        """SELECT (decision->'data')::text FROM marie_scheduler.event_review_decision(%s::uuid) decision
           WHERE decision->>'decision'='approve' AND decision->>'organization_id'=%s
             AND decision->>'tenant_id'=%s AND (decision->>'workspace_id') IS NOT DISTINCT FROM %s
             AND decision->>'binding'=%s AND decision->>'document_id'=%s
             AND (decision->>'document_revision')::integer=%s""",
        review_id,
        org,
        tenant,
        workspace,
        binding,
        document_id,
        revision,
    )
    if row is None:
        raise TargetRejected('Final approval is unavailable for this document revision')
    return loads(row)
