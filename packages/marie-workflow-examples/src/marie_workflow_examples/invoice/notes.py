"""Durable publication of approved invoice notes."""

from __future__ import annotations

from uuid import UUID, uuid5

from marie.events.json_codec import loads
from marie.scheduler.suspension import SuspensionConflict, SuspensionStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


def _receipt(row: dict) -> dict:
    return {
        'effect_id': row['id'],
        'job_id': row['job_id'],
        'session_id': row['session_id'],
        'name': 'publish_invoice_note',
        'arguments': {'note': row['note']},
        'suspension_id': row['suspension_id'],
    }


def approved_receipt(wait: dict, tool_use_id: str, note: str) -> dict:
    """Compute the receipt that publication of this reviewed tool call will store."""
    return _receipt(
        {
            'id': str(uuid5(UUID(wait['session_id']), tool_use_id)),
            'job_id': wait['job_id'],
            'session_id': wait['session_id'],
            'suspension_id': wait['id'],
            'note': note,
        }
    )


async def published_notes(
    pool: AsyncPostgresConnectionPool, job_id: str, session_id: str
) -> list[dict]:
    """Read receipts for this invoice execution in publication order."""
    rows = await pool.fetchval(
        """SELECT COALESCE(jsonb_agg(n ORDER BY n.published_at,n.id),'[]'::jsonb)::text
           FROM marie_workflow_examples.invoice_note n WHERE n.job_id=%s AND n.session_id=%s""",
        job_id,
        session_id,
    )
    return [_receipt(row) for row in loads(rows)]


async def publish_note(
    store: SuspensionStore,
    suspension_id: str,
    *,
    run_owner: str,
    run_attempt_id: str,
    tool_use_id: str,
    note: str,
    organization_id: str,
) -> dict:
    """Commit the approved note and return the same receipt on retry."""
    async with store.locked_continuation(
        suspension_id,
        organization_id=organization_id,
        run_owner=run_owner,
        run_attempt_id=run_attempt_id,
    ) as (conn, wait):
        event, pending = wait['resume_event'], wait['interrupt']
        decision = event.get('data')
        if (
            wait['reason'] != 'human_approval'
            or event.get('source') != f"urn:marie:review:{wait['organization_id']}"
            or event.get('type') != 'ai.marie.review.completed.v1'
            or not isinstance(decision, dict)
            or decision.get('decision') != 'approve'
            or pending.get('tool_use_id') != tool_use_id
            or pending.get('name') != 'publish_invoice_note'
            or not isinstance(note, str)
            or pending.get('arguments') != {'note': note}
        ):
            raise SuspensionConflict(
                'Note does not match the approved interrupted call'
            )

        saved = await conn.fetchval(
            """INSERT INTO marie_workflow_examples.invoice_note AS n
                   (id,suspension_id,job_id,session_id,run_attempt_id,tool_use_id,note)
               VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (job_id,session_id,tool_use_id) DO NOTHING
               RETURNING to_jsonb(n)::text""",
            uuid5(UUID(wait['session_id']), tool_use_id),
            suspension_id,
            wait['job_id'],
            wait['session_id'],
            run_attempt_id,
            tool_use_id,
            note,
        )
        if saved is None:
            saved = await conn.fetchval(
                """SELECT to_jsonb(n)::text FROM marie_workflow_examples.invoice_note n
                   WHERE job_id=%s AND session_id=%s AND tool_use_id=%s""",
                wait['job_id'],
                wait['session_id'],
                tool_use_id,
            )
        row = loads(saved)
        if row['suspension_id'] != wait['id'] or row['note'] != note:
            raise SuspensionConflict(
                'Tool call already published a different invoice note'
            )
        return _receipt(row)
