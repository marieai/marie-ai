from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from psycopg.types.json import Jsonb

from marie.scheduler.state import WorkState
from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag


def test_suspended_work_is_not_terminal() -> None:
    assert 'suspended' in {state.value for state in WorkState}
    assert not WorkState('suspended').is_terminal()
    assert not WorkState('suspended').is_successful_terminal()


async def seed_active(repo, conn):
    org, tenant = uuid4(), uuid4()
    await conn.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Org',%s,%s)",
        org,
        str(org),
        uuid4(),
    )
    await conn.execute(
        "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Tenant',%s)",
        tenant,
        org,
        str(tenant),
    )
    dag, jobs = await seed_dag(repo, conn, 'agent', children=2)
    job, child = jobs
    scope = {'organization_id': str(org), 'tenant_id': str(tenant)}
    await conn.execute(
        "UPDATE marie_scheduler.job SET data=data || %s WHERE id=%s",
        Jsonb({'hitl_scope': scope}),
        job,
    )
    await conn.execute(
        "UPDATE marie_scheduler.job SET dependencies=%s WHERE id=%s",
        Jsonb([job]),
        child,
    )
    attempt = await activate(conn, job)
    return job, dag, child, attempt, scope


async def activate(conn, job):
    attempt = uuid4()
    await conn.execute(
        "UPDATE marie_scheduler.job SET lease_owner='owner',lease_expires_at=now()+interval '1 minute' WHERE id=%s",
        job,
    )
    row = await conn.fetchrow(
        "SELECT * FROM marie_scheduler.activate_from_lease(%s::uuid[],%s::uuid[],'owner','5 minutes','gw')",
        [job],
        [attempt],
    )
    assert row == (UUID(job), attempt)
    return attempt


def request(job, attempt):
    return dict(
        job_id=job,
        run_owner='owner',
        run_attempt_id=str(attempt),
        reason='external_event',
        checkpoint=b'encrypted-native-session',
        wait_pattern={'source': ['urn:test:resume'], 'type': ['test.resume']},
        interrupt={'id': 'native-interrupt'},
        proposal={'note': 'review me'},
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )


def wake(ident='wake-1'):
    return {
        'specversion': '1.0',
        'source': 'urn:test:resume',
        'type': 'test.resume',
        'id': ident,
        'data': {'approved': True},
    }


@pytest.mark.parametrize('amount', [Decimal('1234567890.123456789'), 12.34])
async def test_decimal_external_event_is_preserved_and_replayed(amount: object) -> None:
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        event = wake()
        event['data']['amount'] = amount
        receipt = await store.resume(wait['id'], event=event, **scope)
        assert await store.resume(wait['id'], event=event, **scope) == receipt
        assert await conn.fetchval(
            "SELECT resume_event#>>'{data,amount}' FROM marie_scheduler.job_suspension WHERE id=%s",
            wait['id'],
        ) == str(amount)


async def test_suspend_resume_preserves_identity_and_retry_budget_across_cycles() -> (
    None
):
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, dag, child, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        session = await conn.fetchval(
            'SELECT session_id FROM marie_scheduler.job WHERE id=%s', job
        )
        origin_started = await conn.fetchval(
            'SELECT started_on FROM marie_scheduler.job WHERE id=%s', job
        )
        attempts = {attempt}
        for generation in (1, 2):
            args = request(job, attempt)
            wait = await store.suspend(**args)
            assert (
                await conn.fetchval(
                    'SELECT current_suspension_id::text FROM marie_scheduler.job WHERE id=%s',
                    job,
                )
                == wait['id']
            )
            assert wait['session_id'] == str(session)
            assert (await store.suspend(**args))['id'] == wait['id']
            row = await conn.fetchrow(
                'SELECT state::text,run_owner,run_attempt_id,run_lease_expires_at,lease_owner,lease_expires_at FROM marie_scheduler.job WHERE id=%s',
                job,
            )
            assert row == ('suspended', None, None, None, None, None)
            assert (
                await conn.fetchval(
                    'SELECT state FROM marie_scheduler.dag WHERE id=%s', dag
                )
                == 'suspended'
            )
            assert (
                await conn.fetchval(
                    'SELECT state::text FROM marie_scheduler.job WHERE id=%s', child
                )
                == 'created'
            )
            await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
            receipt = await store.resume(
                wait['id'], event=wake(str(generation)), **scope
            )
            assert receipt['job_id'] == job
            assert (
                await store.resume(wait['id'], event=wake(str(generation)), **scope)
            ) == receipt
            assert (
                await conn.fetchval(
                    'SELECT state FROM marie_scheduler.dag WHERE id=%s', dag
                )
                == 'created'
            )
            attempt = await activate(conn, job)
            assert attempt not in attempts
            attempts.add(attempt)
            assert await conn.fetchrow(
                'SELECT session_id,dag_id,retry_count,started_on FROM marie_scheduler.job WHERE id=%s',
                job,
            ) == (session, UUID(dag), 0, origin_started)
        assert (
            await conn.fetchval(
                'SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s', dag
            )
            == 2
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.job_attempt WHERE job_id=%s AND attempt_state='suspended'",
                job,
            )
            == 2
        )


async def test_early_wake_waits_for_cleanup_and_stale_cleanup_is_rejected() -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.resume(wait['id'], event=wake(), **scope)
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'suspended'
        )
        with pytest.raises(SuspensionConflict):
            await store.confirm_cleanup(wait['id'], run_attempt_id=str(uuid4()))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'created'
        )


async def test_suspension_rejects_changed_checkpoint_and_stale_attempt() -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, _ = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        args = request(job, attempt)
        with pytest.raises(SuspensionConflict):
            await store.suspend(**{**args, 'run_attempt_id': str(uuid4())})
        await store.suspend(**args)
        with pytest.raises(SuspensionConflict):
            await store.suspend(**{**args, 'checkpoint': b'changed'})


@pytest.mark.parametrize('violation', ['organization', 'source', 'identity'])
async def test_resume_rejects_foreign_or_conflicting_events(violation) -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        event = wake()
        if violation == 'organization':
            scope['organization_id'] = str(uuid4())
        elif violation == 'source':
            event['source'] = 'urn:foreign'
        else:
            await store.resume(wait['id'], event=event, **scope)
            event['data'] = {'approved': False}
        with pytest.raises(SuspensionConflict):
            await store.resume(wait['id'], event=event, **scope)


@pytest.mark.parametrize('terminal', ['cancelled', 'expired', 'failed'])
async def test_terminal_job_cannot_be_woken(terminal) -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await conn.execute(
            'UPDATE marie_scheduler.job SET state=%s WHERE id=%s', terminal, job
        )
        with pytest.raises(SuspensionConflict):
            await store.resume(wait['id'], event=wake(), **scope)
        assert await conn.fetchval(
            'SELECT state FROM marie_scheduler.job_suspension WHERE id=%s', wait['id']
        ) in ('cancelled', 'expired')


async def test_wait_deadline_expires_without_a_run_lease() -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await conn.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=now()-interval '1 second' WHERE id=%s",
            wait['id'],
        )
        assert await store.expire() == 1
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'expired'
        )
        with pytest.raises(SuspensionConflict):
            await store.resume(wait['id'], event=wake(), **scope)


async def test_acknowledge_requires_cleanup_and_returns_current_attempt_state() -> None:
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        identity = dict(job_id=job, run_owner='owner', run_attempt_id=str(attempt))
        assert await store.acknowledge(wait['id'], **identity) is None
        assert await store.receipt(job) is None
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        marker = await store.receipt(job)
        assert marker == {
            'id': wait['id'],
            'run_owner': 'owner',
            'run_attempt_id': str(attempt),
        }
        assert (await store.acknowledge(wait['id'], **identity))['state'] == 'suspended'
        await store.resume(wait['id'], event=wake(), **scope)
        current = await activate(conn, job)
        row = await store.acknowledge(wait['id'], **identity)
        assert row['state'] == 'active' and row['run_attempt_id'] == str(current)
        assert await store.receipt(job) is None
        assert (
            await store.receipt(job, run_owner='owner', run_attempt_id=str(attempt))
            == marker
        )
        assert (
            await store.acknowledge(
                wait['id'], **{**identity, 'run_attempt_id': str(current)}
            )
            is None
        )


async def test_cleanup_and_expiration_are_possible_after_tenant_suspension() -> None:
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        await conn.execute(
            "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s",
            scope['tenant_id'],
        )
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await conn.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=now()-interval '1 second' WHERE id=%s",
            wait['id'],
        )
        assert await store.expire(queue_names=[]) == 0
        assert await store.expire(queue_names=['other']) == 0
        assert await store.expire(queue_names=['agent']) == 1


@pytest.mark.parametrize('state', ['retry', 'active', 'completed'])
async def test_suspended_job_rejects_unfenced_state_changes(state: str) -> None:
    from psycopg.errors import ObjectNotInPrerequisiteState

    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, _ = await seed_active(repo, conn)
        await SuspensionStore(repo._pool).suspend(**request(job, attempt))
        with pytest.raises(ObjectNotInPrerequisiteState):
            await conn.execute(
                'UPDATE marie_scheduler.job SET state=%s WHERE id=%s', state, job
            )


async def test_reset_requires_cleanup_and_invalidates_old_session() -> None:
    from psycopg.errors import ObjectNotInPrerequisiteState

    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        with pytest.raises(ObjectNotInPrerequisiteState):
            await conn.execute('SELECT marie_scheduler.reset_job(%s)', job)
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await conn.execute('SELECT marie_scheduler.reset_job(%s)', job)
        assert (
            str(
                await conn.fetchval(
                    'SELECT session_id FROM marie_scheduler.job WHERE id=%s', job
                )
            )
            != wait['session_id']
        )
        with pytest.raises(SuspensionConflict):
            await store.resume(wait['id'], event=wake(), **scope)


async def test_checkpoint_load_requires_current_authorized_continuation() -> None:
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        identity = dict(run_owner='owner', run_attempt_id=str(attempt))
        with pytest.raises(SuspensionConflict):
            await store.load(wait['id'], **scope, **identity)

        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await store.resume(wait['id'], event=wake(), **scope)
        new_attempt = await activate(conn, job)
        with pytest.raises(SuspensionConflict):
            await store.load(wait['id'], **scope, **identity)
        identity['run_attempt_id'] = str(new_attempt)
        loaded, checkpoint = await store.load(wait['id'], **scope, **identity)
        assert loaded['id'] == wait['id'] and checkpoint == b'encrypted-native-session'
        await conn.execute(
            "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", job
        )
        with pytest.raises(SuspensionConflict):
            await store.load(wait['id'], **scope, **identity)


async def test_suspension_and_ready_emit_atomic_native_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from marie.scheduler import suspension

    async with owned_database() as (repo, conn, _):
        job, dag, _, attempt, scope = await seed_active(repo, conn)
        store = suspension.SuspensionStore(repo._pool)
        args = request(job, attempt)
        original = suspension.publish_organization

        async def failed_publish(*args, **kwargs):
            raise RuntimeError('event append failed')

        monkeypatch.setattr(suspension, 'publish_organization', failed_publish)
        with pytest.raises(RuntimeError, match='event append failed'):
            await store.suspend(**args)
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'active'
        )
        assert (
            await conn.fetchval('SELECT count(*) FROM marie_scheduler.job_suspension')
            == 0
        )
        monkeypatch.setattr(suspension, 'publish_organization', original)
        wait = await store.suspend(**args)
        await store.suspend(**args)
        event = await conn.fetchval(
            "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.job.suspended.v1'"
        )
        assert event['id'] == wait['id'] and event['data']['job_id'] == job
        assert event['data']['dag_id'] == dag and event['data']['note'] == 'review me'
        assert 'checkpoint' not in event['data'] and 'interrupt' not in event['data']
        assert event['data']['session_id'] == wait['session_id']
        await store.resume(wait['id'], event=wake(), **scope)
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.job.resumed.v1'"
            )
            == 0
        )
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await store.resume(wait['id'], event=wake(), **scope)
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.job.resumed.v1'"
            )
            == 1
        )


async def test_timer_publishes_once_and_wakes_through_cloud_event_after_restart() -> (
    None
):
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(
            **{
                **request(job, attempt),
                'reason': 'timer',
                'wait_pattern': {},
                'wake_at': datetime.now(timezone.utc) - timedelta(seconds=1),
            }
        )
        assert await store.publish_due_timers(queue_names=[]) == 0
        assert await store.publish_due_timers(queue_names=['other']) == 0
        assert await store.publish_due_timers(queue_names=['agent']) == 1
        store = SuspensionStore(repo._pool)
        assert await store.publish_due_timers(queue_names=['agent']) == 0
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'suspended'
        )
        event = await conn.fetchval(
            "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'type'='ai.marie.timer.elapsed.v1'"
        )
        assert event['data']['suspension_id'] == wait['id']
        await store.resume(wait['id'], event=event, **scope)
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        assert (
            await conn.fetchval(
                'SELECT state::text FROM marie_scheduler.job WHERE id=%s', job
            )
            == 'created'
        )


async def test_organization_only_job_replaces_wait_and_reset_allows_bulk_pause() -> (
    None
):
    from marie.scheduler.suspension import SuspensionConflict, SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, dag, child, attempt, scope = await seed_active(repo, conn)
        await conn.execute(
            "UPDATE marie_scheduler.job SET data=data #- '{hitl_scope,tenant_id}' WHERE id=%s",
            job,
        )
        owner = {'organization_id': scope['organization_id']}
        store = SuspensionStore(repo._pool)
        first = await store.suspend(**request(job, attempt))
        event = wake('first')
        receipt = await store.resume(first['id'], event=event, **owner)
        await store.confirm_cleanup(first['id'], run_attempt_id=str(attempt))
        next_attempt = await activate(conn, job)
        second = await store.suspend(**request(job, next_attempt))
        assert first['id'] != second['id']
        assert await store.resume(first['id'], event=event, **owner) == receipt
        await store.confirm_cleanup(first['id'], run_attempt_id=str(attempt))
        assert await conn.fetchrow(
            'SELECT state::text,current_suspension_id::text FROM marie_scheduler.job WHERE id=%s',
            job,
        ) == ('suspended', second['id'])
        with pytest.raises(SuspensionConflict):
            await store.resume(second['id'], event=event, **owner)
        with pytest.raises(SuspensionConflict):
            await store.resume(
                second['id'], event=wake('second'), organization_id=str(uuid4())
            )
        await store.confirm_cleanup(second['id'], run_attempt_id=str(next_attempt))
        await conn.execute('SELECT marie_scheduler.reset_job(%s)', job)
        await store.confirm_cleanup(second['id'], run_attempt_id=str(next_attempt))
        with pytest.raises(SuspensionConflict):
            await store.resume(second['id'], event=wake('second'), **owner)
        await conn.execute('SELECT marie_scheduler.suspend_non_started_work()')
        states = await conn.fetch(
            'SELECT id::text,state::text,current_suspension_id FROM marie_scheduler.job WHERE dag_id=%s',
            dag,
        )
        assert set(states) == {(job, 'suspended', None), (child, 'suspended', None)}
        await conn.execute('SELECT marie_scheduler.unsuspend_work()')
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM marie_scheduler.job WHERE dag_id=%s AND state='created'",
                dag,
            )
            == 2
        )


async def test_tenant_deactivation_does_not_revoke_organization_continuation() -> None:
    from marie.scheduler.suspension import SuspensionStore

    async with owned_database() as (repo, conn, _):
        job, _, _, attempt, scope = await seed_active(repo, conn)
        await conn.execute(
            "UPDATE marie_scheduler.job SET data=jsonb_set(data,'{hitl_scope,workspace_id}',to_jsonb(%s::text)) WHERE id=%s",
            str(uuid4()),
            job,
        )
        store = SuspensionStore(repo._pool)
        wait = await store.suspend(**request(job, attempt))
        assert await conn.fetchrow(
            "SELECT tenant_id::text,workspace_id FROM marie_scheduler.event_log WHERE payload->>'id'=%s",
            wait['id'],
        ) == (scope['tenant_id'], None)
        await conn.execute(
            "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s",
            scope['tenant_id'],
        )
        await store.confirm_cleanup(wait['id'], run_attempt_id=str(attempt))
        await store.resume(
            wait['id'], event=wake(), organization_id=scope['organization_id']
        )
        current = await activate(conn, job)
        loaded, _ = await store.load(
            wait['id'],
            organization_id=scope['organization_id'],
            run_owner='owner',
            run_attempt_id=str(current),
        )
        assert loaded['id'] == wait['id']
