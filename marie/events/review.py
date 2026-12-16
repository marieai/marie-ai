"""Admit a human review into the shared assigned-user review queue."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from marie.events.json_codec import dumps, loads
from marie.events.targets import TargetRejected, lock_delivery_target
from marie.job.common import validate_job_suspension
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from psycopg.types.json import Jsonb


async def lock_suspension(
    conn: AsyncPostgresConnection,
    suspension_id: str,
    org: str,
) -> dict[str, Any]:
    """Lock the organization, DAG and job before examining the wait."""
    await conn.execute(
        "SELECT pg_advisory_xact_lock_shared(hashtextextended('event-rule:'||%s::uuid::text,0))",
        org,
    )
    ids = await conn.fetchrow(
        """SELECT job_id,dag_id FROM marie_scheduler.job_suspension
           WHERE id=%s AND organization_id=%s""",
        suspension_id,
        org,
    )
    if not ids:
        raise TargetRejected('Suspension unavailable in this organization')
    await conn.fetchval(
        'SELECT id FROM marie_scheduler.dag WHERE id=%s FOR UPDATE', ids[1]
    )
    await conn.fetchval(
        'SELECT id FROM marie_scheduler.job WHERE id=%s FOR UPDATE', ids[0]
    )
    record = await conn.fetchval(
        '''SELECT jsonb_build_object('id',s.id,'job_id',s.job_id,'dag_id',s.dag_id,
            'session_id',s.session_id,'reason',s.reason,'state',s.state,
            'expires_at',s.expires_at,'proposal',s.proposal,'resume_event',s.resume_event,'unexpired',s.expires_at>clock_timestamp(),
            'job_state',j.state,'current_suspension_id',j.current_suspension_id,'job_session_id',j.session_id,
            'queue',j.name,'fabric_group_id',j.data#>>'{metadata,fabric_group_id}')
           FROM marie_scheduler.job_suspension s JOIN marie_scheduler.job j ON j.id=s.job_id
           WHERE s.id=%s AND j.dag_id=s.dag_id
             AND j.organization_id=%s
           FOR SHARE OF s''',
        suspension_id,
        str(org),
    )
    if not record:
        raise TargetRejected('Suspension job authority changed')
    return record


def suspension_marker(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TargetRejected('Resume input requires a suspension reference')
    try:
        return validate_job_suspension({'id': payload['suspension_id']})
    except (KeyError, ValueError):
        raise TargetRejected('Invalid suspension reference') from None


def wait_source(kind: str, organization_id: str) -> str:
    return f'urn:marie:{kind}:{organization_id}'


def wait_proposal(record: dict[str, Any]) -> dict[str, Any]:
    return {
        **record['proposal'],
        'job_id': record['job_id'],
        'dag_id': record['dag_id'],
        'suspension_id': record['id'],
        'reason': record['reason'],
        'session_id': record['session_id'],
    }


async def admit_review(pool, delivery_id, binding, event, payload):
    if not isinstance(payload, dict):
        raise TargetRejected(
            'Human review requires document and producing job references'
        )
    try:
        job_id = UUID(str(payload['job_id']))
        dag_id = UUID(str(payload['dag_id']))
        agent_tool = payload.get('kind') == 'agent_tool' and 'suspension_id' in payload
        document = payload.get('document_id')
        revision = payload.get('document_revision')
        if not agent_tool and (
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
    context = {
        'organization_id': org,
        'delivery_id': delivery_id,
        'source': event['source'],
        'event_id': event['id'],
        'document_id': document,
        'document_revision': revision,
    }
    if agent_tool:
        context.pop('document_id')
        context.pop('document_revision')
        context['kind'] = 'agent_tool'
    marker = suspension_marker(payload) if 'suspension_id' in payload else None
    if marker:
        context['suspension_id'] = marker['id']
    async with pool.acquire() as conn:
        async with conn.transaction():
            if marker:
                record = await lock_suspension(conn, marker['id'], org)
                expected = wait_proposal(record)
                if (
                    record['reason'] != 'human_approval'
                    or payload != expected
                    or event.get('data') != expected
                    or event.get('id') != marker['id']
                    or event.get('source') != wait_source('suspension', org)
                    or event.get('type') != 'ai.marie.job.suspended.v1'
                ):
                    raise TargetRejected(
                        'Producing suspension does not match the public review proposal'
                    )
            await lock_delivery_target(conn, delivery_id, org)
            # Keep assignment and producing-job authorization valid through the insert.
            member = await conn.fetchval(
                """SELECT 1 FROM marie_runtime.organization_membership m
                   JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
                   WHERE m.organization_id=%s::uuid AND m.user_id=%s AND m.status='active' FOR SHARE""",
                org,
                assignee,
            )
            if not member:
                raise TargetRejected('Assigned reviewer is unavailable')
            existing = await conn.fetchrow(
                """SELECT id, context_data, job_id, dag_id, request_payload=%s::jsonb FROM marie_runtime.hitl_request WHERE id=%s::uuid""",
                Jsonb(payload, dumps=dumps),
                delivery_id,
            )
            if not existing:
                if marker:
                    if (
                        record['state'] != 'waiting'
                        or record['job_state'] != 'suspended'
                        or not record['unexpired']
                        or record['current_suspension_id'] != marker['id']
                        or record['session_id'] != record['job_session_id']
                    ):
                        raise TargetRejected(
                            'Producing suspension is no longer awaiting review'
                        )
                    job = True
                else:
                    job = await conn.fetchval(
                        """SELECT 1 FROM marie_scheduler.job j
                       WHERE j.id=%s AND j.dag_id=%s AND j.state='completed'
                         AND j.output @> (%s::jsonb - 'job_id' - 'dag_id')
                         AND j.organization_id=%s
                       FOR SHARE OF j""",
                        job_id,
                        dag_id,
                        Jsonb(payload, dumps=dumps),
                        org,
                    )
                if not job:
                    raise TargetRejected(
                        'Producing job unavailable in this organization'
                    )
                await conn.execute(
                    """INSERT INTO marie_runtime.hitl_request
                        (id,job_id,dag_id,node_task_id,request_type,status,priority,title,assigned_user_ids,
                         assigned_roles,escalate_user_ids,context_data,request_payload,timeout_at,updated_at)
                       VALUES (%s::uuid,%s,%s,%s,'approval','pending','medium',%s,%s::uuid[],'{}','{}',%s,%s,%s::timestamptz,NOW())
                       ON CONFLICT (id) DO NOTHING""",
                    delivery_id,
                    job_id,
                    dag_id,
                    str(job_id),
                    f"{binding['title']} · {payload['tool']}"[:255]
                    if agent_tool
                    else binding['title'],
                    [assignee],
                    Jsonb(context),
                    Jsonb(payload, dumps=dumps),
                    record['expires_at'] if agent_tool else None,
                )
                existing = await conn.fetchrow(
                    """SELECT id, context_data, job_id, dag_id, request_payload=%s::jsonb FROM marie_runtime.hitl_request WHERE id=%s::uuid""",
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
                   AND organization_id=%s::uuid AND (status='in_flight' OR receipt=%s::jsonb)
                   AND (receipt IS NULL OR receipt=%s::jsonb) RETURNING id""",
                Jsonb(receipt),
                delivery_id,
                org,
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
) -> None:
    """Verify both approval and denial against the audited final vote."""
    org = binding['organization_id']
    try:
        review_id = str(UUID(str(payload['review_id'])))
    except (KeyError, TypeError, ValueError):
        raise TargetRejected(
            'A recorded review is required to resume human approval'
        ) from None
    if (
        event.get('source') != wait_source('review', org)
        or event.get('id') != review_id
        or event.get('type') != 'ai.marie.review.completed.v1'
    ):
        raise TargetRejected('Resume requires the native review authority')
    await conn.fetchrow(
        '''SELECT r.id FROM marie_runtime.hitl_request r JOIN marie_runtime.organization_membership m
           ON m.organization_id=%s::uuid AND m.user_id=r.responded_by
           JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
           WHERE r.id=%s::uuid FOR SHARE OF r,m,u''',
        org,
        review_id,
    )
    decision = await conn.fetchval(
        'SELECT marie_scheduler.event_review_decision(%s::uuid)', review_id
    )
    if not decision or (decision['organization_id'], decision['binding']) != (
        str(org),
        binding['approval_binding'],
    ):
        raise TargetRejected(
            'Final review is unavailable in this binding and organization'
        )
    original = decision['data']
    expected_proposal = wait_proposal(record)
    expected_data = {
        'review_id': review_id,
        'decision': decision['decision'],
        'binding': decision['binding'],
        'document_id': decision['document_id'],
        'document_revision': decision['document_revision'],
        'suspension_id': record['id'],
    }
    if (
        original != expected_proposal
        or event.get('data') != expected_data
        or payload != expected_data
        or decision['decision'] not in ('approve', 'reject')
        or decision['origin'].get('id') != record['id']
        or decision['origin'].get('source') != wait_source('suspension', org)
        or decision['origin'].get('type') != 'ai.marie.job.suspended.v1'
    ):
        raise TargetRejected(
            'Completion event does not match the recorded suspension decision'
        )


async def approved_input(conn, review: tuple[str, str, str, str, int, str]):
    review_id, org, binding, document_id, revision, source = review
    await conn.fetchrow(
        """SELECT r.id FROM marie_runtime.hitl_request r JOIN marie_runtime.organization_membership m
           ON m.organization_id=%s::uuid AND m.user_id=r.responded_by
           JOIN marie_runtime."user" u ON u.id=m.user_id AND u.is_active
           WHERE r.id=%s::uuid FOR SHARE OF r,m,u""",
        org,
        review_id,
    )
    row = await conn.fetchval(
        """SELECT (decision->'data')::text FROM marie_scheduler.event_review_decision(%s::uuid) decision
           WHERE decision->>'decision'='approve' AND decision->>'organization_id'=%s
             AND decision->>'binding'=%s AND decision->>'document_id'=%s
             AND (decision->>'document_revision')::integer=%s AND decision->>'completion_source'=%s""",
        review_id,
        org,
        binding,
        document_id,
        revision,
        source,
    )
    if row is None:
        raise TargetRejected('Final approval is unavailable for this document revision')
    return loads(row)
