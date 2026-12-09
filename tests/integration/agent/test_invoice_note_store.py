from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from importlib.resources import files
from uuid import UUID, uuid4

import pytest

from marie.scheduler.suspension import SuspensionConflict, SuspensionStore
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from tests.integration.scheduler._queue_consumer_harness import production_database
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
    wake,
)

notes = pytest.importorskip('marie_workflow_examples.invoice.notes')


@pytest.fixture
async def invoice_database() -> AsyncIterator[tuple]:
    async with production_database() as (repo, conn, _):
        await conn.execute(
            files('marie_workflow_examples.invoice').joinpath('notes.sql').read_text()
        )
        yield repo, conn


def approval(
    job: str, attempt: UUID, scope: dict, tool_use_id: str, note: str
) -> tuple[dict, dict]:
    args = request(job, attempt)
    event = wake(str(uuid4()))
    event.update(
        source=f'urn:marie:review:{scope["organization_id"]}',
        type='ai.marie.review.completed.v1',
        data={'decision': 'approve'},
    )
    args.update(
        reason='human_approval',
        wait_pattern={'source': [event['source']], 'type': [event['type']]},
        interrupt={
            'name': 'publish_invoice_note',
            'tool_use_id': tool_use_id,
            'arguments': {'note': note},
        },
    )
    return args, event


async def resume(
    store: SuspensionStore,
    conn: AsyncPostgresConnection,
    args: dict,
    event: dict,
    scope: dict,
) -> tuple[dict, UUID]:
    wait = await store.suspend(**args)
    await store.resume(wait['id'], event=event, **scope)
    await store.confirm_cleanup(wait['id'], run_attempt_id=args['run_attempt_id'])
    return wait, await activate(conn, args['job_id'])


async def test_retry_after_lost_receipt_returns_original_publication(
    invoice_database: tuple,
) -> None:
    repo, conn = invoice_database
    job, dag, _, origin, scope = await seed_active(repo, conn)
    store = SuspensionStore(repo._pool)
    args, event = approval(job, origin, scope, 'call-1', 'Reviewed note')
    wait, current = await resume(store, conn, args, event, scope)
    call = dict(
        run_owner='owner',
        run_attempt_id=str(current),
        tool_use_id='call-1',
        note='Reviewed note',
        **scope,
    )
    first, duplicate = await asyncio.gather(
        notes.publish_note(store, wait['id'], **call),
        notes.publish_note(SuspensionStore(repo._pool), wait['id'], **call),
    )
    assert duplicate == first
    assert first == {
        'effect_id': str(UUID(first['effect_id'])),
        'job_id': job,
        'session_id': wait['session_id'],
        'suspension_id': wait['id'],
        'name': 'publish_invoice_note',
        'arguments': {'note': 'Reviewed note'},
    }

    await conn.execute("UPDATE marie_scheduler.job SET state='retry' WHERE id=%s", job)
    retry = await activate(conn, job)
    with pytest.raises(SuspensionConflict):
        await notes.publish_note(store, wait['id'], **call)
    call['run_attempt_id'] = str(retry)
    assert await notes.publish_note(store, wait['id'], **call) == first
    assert await notes.published_notes(store.pool, job, wait['session_id']) == [first]
    assert await conn.fetch(
        'SELECT run_attempt_id FROM marie_workflow_examples.invoice_note WHERE job_id=%s',
        job,
    ) == [(current,)]

    await conn.execute(
        "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", job
    )
    with pytest.raises(SuspensionConflict):
        await notes.publish_note(store, wait['id'], **call)

    await conn.execute(
        "UPDATE marie_scheduler.job SET state='cancelled' WHERE dag_id=%s", dag
    )
    await conn.execute(
        """UPDATE marie_scheduler.dag SET state='cancelled',completed_on=now()-interval '2 days'
           WHERE id=%s""",
        dag,
    )
    assert await conn.fetchrow(
        'SELECT * FROM marie_scheduler.purge_dags_older_than(24)'
    ) == (1, 2)
    assert await notes.published_notes(store.pool, job, wait['session_id']) == []


async def test_same_call_id_cannot_be_reused_by_a_later_review(
    invoice_database: tuple,
) -> None:
    repo, conn = invoice_database
    job, _, _, origin, scope = await seed_active(repo, conn)
    store = SuspensionStore(repo._pool)
    args, event = approval(job, origin, scope, 'call-1', 'Reviewed note')
    first, current = await resume(store, conn, args, event, scope)
    call = dict(
        run_owner='owner',
        run_attempt_id=str(current),
        tool_use_id='call-1',
        note='Reviewed note',
        **scope,
    )
    receipt = await notes.publish_note(store, first['id'], **call)

    args, event = approval(job, current, scope, 'call-1', 'Reviewed note')
    second, current = await resume(store, conn, args, event, scope)
    call['run_attempt_id'] = str(current)
    with pytest.raises(SuspensionConflict):
        await notes.publish_note(store, first['id'], **call)
    with pytest.raises(SuspensionConflict):
        await notes.publish_note(store, second['id'], **call)
    assert await notes.published_notes(store.pool, job, second['session_id']) == [
        receipt
    ]

    args, event = approval(job, current, scope, 'call-2', 'Reviewed note')
    third, current = await resume(store, conn, args, event, scope)
    call.update(run_attempt_id=str(current), tool_use_id='call-2')
    another = await notes.publish_note(store, third['id'], **call)
    assert another['effect_id'] != receipt['effect_id']
    assert await notes.published_notes(store.pool, job, third['session_id']) == [
        receipt,
        another,
    ]


async def test_independent_jobs_can_publish_the_same_call_id(
    invoice_database: tuple,
) -> None:
    repo, conn = invoice_database
    store = SuspensionStore(repo._pool)
    receipts = []
    for _ in range(2):
        job, _, _, origin, scope = await seed_active(repo, conn)
        args, event = approval(job, origin, scope, 'call-1', 'Reviewed note')
        wait, current = await resume(store, conn, args, event, scope)
        receipt = await notes.publish_note(
            store,
            wait['id'],
            run_owner='owner',
            run_attempt_id=str(current),
            tool_use_id='call-1',
            note='Reviewed note',
            **scope,
        )
        receipts.append(receipt)
    first, second = receipts
    assert first['effect_id'] != second['effect_id']
    for receipt in receipts:
        assert await notes.published_notes(
            store.pool, receipt['job_id'], receipt['session_id']
        ) == [receipt]
    assert (
        await notes.published_notes(store.pool, first['job_id'], second['session_id'])
        == []
    )


@pytest.mark.parametrize(
    'mismatch',
    ['denied', 'external', 'source', 'type', 'tool', 'extra_argument', 'non_text'],
)
async def test_only_the_approved_invoice_call_can_publish(
    invoice_database: tuple, mismatch: str
) -> None:
    repo, conn = invoice_database
    job, _, _, origin, scope = await seed_active(repo, conn)
    store = SuspensionStore(repo._pool)
    args, event = approval(job, origin, scope, 'call-1', 'Reviewed note')
    if mismatch == 'denied':
        event['data']['decision'] = 'reject'
    elif mismatch == 'external':
        args['reason'] = 'external_event'
    elif mismatch in ('source', 'type'):
        event[mismatch] = 'urn:test:other'
        args['wait_pattern'][mismatch] = [event[mismatch]]
    elif mismatch == 'tool':
        args['interrupt']['name'] = 'unrelated'
    elif mismatch == 'extra_argument':
        args['interrupt']['arguments']['additional'] = True
    else:
        args['interrupt']['arguments']['note'] = True
    wait, current = await resume(store, conn, args, event, scope)
    with pytest.raises(SuspensionConflict):
        await notes.publish_note(
            store,
            wait['id'],
            run_owner='owner',
            run_attempt_id=str(current),
            tool_use_id='call-1',
            note=args['interrupt']['arguments']['note'],
            **scope,
        )
    assert await notes.published_notes(store.pool, job, wait['session_id']) == []


async def test_mismatched_note_and_stale_run_authority_are_rejected(
    invoice_database: tuple,
) -> None:
    repo, conn = invoice_database
    job, _, _, origin, scope = await seed_active(repo, conn)
    store = SuspensionStore(repo._pool)
    args, event = approval(job, origin, scope, 'call-1', 'Reviewed note')
    wait, current = await resume(store, conn, args, event, scope)
    with pytest.raises(SuspensionConflict):
        await store.execution(job, run_owner='owner', run_attempt_id=str(origin))
    active, prior = await store.execution(
        job, run_owner='owner', run_attempt_id=str(current)
    )
    assert active['id'] == job and prior['id'] == wait['id']
    call = dict(
        run_owner='owner',
        run_attempt_id=str(current),
        tool_use_id='call-1',
        note='Reviewed note',
        **scope,
    )
    for changed in (
        {'organization_id': str(uuid4())},
        {'run_owner': 'other'},
        {'run_attempt_id': str(origin)},
        {'tool_use_id': 'call-2'},
        {'note': 'Changed'},
    ):
        with pytest.raises(SuspensionConflict):
            await notes.publish_note(store, wait['id'], **(call | changed))
    assert await notes.published_notes(store.pool, job, wait['session_id']) == []
