from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from psycopg.conninfo import make_conninfo

from marie.scheduler.suspension import SuspensionConflict, SuspensionStore
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.integration.scheduler._queue_consumer_harness import owned_database
from tests.integration.scheduler.test_durable_suspension import (
    activate,
    request,
    seed_active,
    wake,
)


@asynccontextmanager
async def production_database() -> AsyncIterator[tuple]:
    async with owned_database() as (repo, conn, config):
        pool = AsyncPostgresConnectionPool()
        await pool.initialize_dsn(
            make_conninfo(
                host=config['hostname'],
                port=config['port'],
                dbname=config['database'],
                user=config['username'],
            )
        )
        repo._pool = pool
        try:
            yield repo, conn, config
        finally:
            await pool.close()


def approval(job: str, attempt: object, scope: dict) -> tuple[dict, dict]:
    args = request(job, attempt)
    event = wake()
    event.update(
        source=f'urn:marie:review:{scope["organization_id"]}:{scope["tenant_id"]}',
        type='ai.marie.review.completed.v1',
    )
    event['data'] = {'decision': 'approve'}
    args.update(
        reason='human_approval',
        wait_pattern={'source': [event['source']], 'type': [event['type']]},
    )
    return args, event


async def test_effect_is_bound_to_current_approved_call_and_replays_after_attempt_loss() -> (
    None
):
    async with production_database() as (repo, conn, _):
        job, _, _, origin, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        args, decision = approval(job, origin, scope)
        args['interrupt'] = {
            'tool_use_id': 'call-1',
            'name': 'publish_invoice_note',
            'arguments': {'note': 'Reviewed note'},
        }
        wait = await store.suspend(**args)
        await store.resume(wait['id'], event=decision, **scope)
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(origin))
        current = await activate(conn, job)
        identity = dict(run_owner='owner', run_attempt_id=str(current), **scope)
        with pytest.raises(SuspensionConflict):
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-1',
                name='publish_invoice_note',
                arguments={'note': 'Changed'},
                **identity,
            )
        with pytest.raises(SuspensionConflict):
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-2',
                name='publish_invoice_note',
                arguments={'note': 'Reviewed note'},
                **identity,
            )
        receipt = await store.publish_effect(
            wait['id'],
            tool_use_id='call-1',
            name='publish_invoice_note',
            arguments={'note': 'Reviewed note'},
            **identity,
        )
        active, _ = await store.execution(
            job, run_owner='owner', run_attempt_id=str(current)
        )
        assert active['effects'] == [receipt]
        assert (
            receipt['arguments']['note'] == 'Reviewed note' and receipt['job_id'] == job
        )
        assert (
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-1',
                name='publish_invoice_note',
                arguments={'note': 'Reviewed note'},
                **identity,
            )
            == receipt
        )
        # A crash after commit may retry the execution; the publication remains one effect.
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='retry' WHERE id=%s", job
        )
        identity['run_attempt_id'] = str(await activate(conn, job))
        assert (
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-1',
                name='publish_invoice_note',
                arguments={'note': 'Reviewed note'},
                **identity,
            )
            == receipt
        )
        assert (
            await conn.fetchval('SELECT count(*) FROM marie_scheduler.job_tool_effect')
            == 1
        )
        assert str(
            await conn.fetchval(
                'SELECT run_attempt_id FROM marie_scheduler.job_tool_effect'
            )
        ) == str(current)
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", job
        )
        with pytest.raises(SuspensionConflict):
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-1',
                name='publish_invoice_note',
                arguments={'note': 'Reviewed note'},
                **identity,
            )


async def test_denied_effect_and_stale_execution_are_rejected() -> None:
    async with production_database() as (repo, conn, _):
        job, _, _, origin, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, origin))
        decision = wake()
        decision['data'] = {'decision': 'reject'}
        await store.resume(wait['id'], event=decision, **scope)
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(origin))
        current = await activate(conn, job)
        with pytest.raises(SuspensionConflict):
            await store.execution(job, run_owner='owner', run_attempt_id=str(origin))
        active, prior = await store.execution(
            job, run_owner='owner', run_attempt_id=str(current)
        )
        assert active['id'] == job and prior['id'] == wait['id']
        with pytest.raises(SuspensionConflict):
            await store.publish_effect(
                wait['id'],
                tool_use_id='call-1',
                name='publish_invoice_note',
                arguments={'note': 'Denied'},
                run_owner='owner',
                run_attempt_id=str(current),
                **scope,
            )


@pytest.mark.parametrize('mode', ['external', 'float', 'bool'])
async def test_effect_authority_and_json_number_identity(mode: str) -> None:
    async with production_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        args, event = approval(job, attempt, scope)
        args['interrupt'] = {
            'tool_use_id': 'call',
            'name': 'publish',
            'arguments': {'amount': 12.34 if mode == 'float' else 1},
        }
        if mode == 'external':
            args['reason'] = 'external_event'
            event.update(source='urn:test:resume', type='test.resume')
            args['wait_pattern'] = {
                'source': [event['source']],
                'type': [event['type']],
            }
        wait = await store.suspend(**args)
        await store.resume(wait['id'], event=event, **scope)
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        current = await activate(conn, job)

        async def publish() -> dict:
            return await store.publish_effect(
                wait['id'],
                tool_use_id='call',
                name='publish',
                arguments={'amount': 12.34 if mode == 'float' else True},
                run_owner='owner',
                run_attempt_id=str(current),
                **scope,
            )

        if mode == 'float':
            receipt = await publish()
            assert await publish() == receipt
        else:
            with pytest.raises(SuspensionConflict):
                await publish()
