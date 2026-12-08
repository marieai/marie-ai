"""Admit a human review into the existing assigned-user Studio queue."""

from __future__ import annotations

from uuid import UUID

from psycopg.types.json import Jsonb

from marie.events.json_codec import dumps, loads
from marie.events.targets import TargetRejected, lock_delivery_target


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
    async with pool.acquire() as conn:
        async with conn.transaction():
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
