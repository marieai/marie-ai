from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from marie.events.publish import publish_organization
from marie.events.routing import EventRouter
from marie.events.target_registry import validate_registration
from marie.events.targets import SchedulerTargetDispatcher, TargetRejected
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import SCHEMA


@pytest.fixture(scope='module')
def suspension_database(event_database):
    dsn, org = event_database
    with psycopg.connect(dsn, autocommit=True) as conn:
        for name in (
            '002_enums.sql',
            '005_job.sql',
            '007_dag.sql',
            '065_job_attempt.sql',
            '108_event_review_completion.sql',
            '116_native_review_completion.sql',
            '118_suspended_job_state.sql',
            '119_job_suspension.sql',
        ):
            conn.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        conn.execute(
            '''CREATE SCHEMA marie_studio;
            CREATE TABLE marie_studio.organization_membership(
                user_id uuid,organization_id uuid,status text,PRIMARY KEY(organization_id,user_id));
            CREATE TABLE marie_studio.hitl_response(
                id bigserial PRIMARY KEY,request_id uuid,user_id uuid,decision text);
            CREATE TABLE marie_studio.hitl_request(
                id uuid PRIMARY KEY,job_id uuid,dag_id uuid,node_task_id text,
                request_type text,status text,priority text,title text,assigned_user_ids uuid[],
                assigned_roles text[],escalate_user_ids uuid[],context_data jsonb,request_payload jsonb,
                updated_at timestamptz,response_data jsonb,responded_by uuid);
            SELECT marie_scheduler.install_event_review_completion();'''
        )
        conn.execute(
            (SCHEMA / '120_suspended_review_completion.sql')
            .read_text()
            .replace('{schema}', 'marie_scheduler')
        )
    return dsn, org


@pytest.fixture
async def runtime(suspension_database):
    dsn, _ = suspension_database
    org = uuid4()
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Review',%s,%s)",
            (org, str(org), uuid4()),
        )
    cfg = conninfo_to_dict(dsn)
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname=cfg['host'],
            port=cfg['port'],
            username=cfg['user'],
            password='',
            database=cfg['dbname'],
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    dispatcher = SchedulerTargetDispatcher(
        SimpleNamespace(repository=SimpleNamespace(_pool=pool)),
        pool,
        fabric_group_id='test',
    )
    try:
        yield pool, dispatcher, {'organization_id': str(org)}
    finally:
        await pool.close()


async def foreign_organization(pool):
    """Add a second real organization that must not reach the first one's waits."""
    other = uuid4()
    await pool.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other',%s,%s)",
        other,
        str(other),
        uuid4(),
    )
    return {'organization_id': str(other)}


async def seed_wait(pool, scope, *, reason='human_approval'):
    job, dag, attempt, wait, session, member = [uuid4() for _ in range(6)]
    proposal = {
        'document_id': 'document-one',
        'document_revision': 2,
        'summary': 'Public proposal',
    }
    source = (
        f"urn:marie:review:{scope['organization_id']}"
        if reason == 'human_approval'
        else f"urn:test:external:{scope['organization_id']}"
    )
    event_type = (
        'ai.marie.review.completed.v1' if reason == 'human_approval' else 'test.ready'
    )
    await pool.execute(
        "INSERT INTO marie_scheduler.dag(id,name,state) VALUES(%s,%s,'suspended')",
        dag,
        str(dag),
    )
    await pool.execute(
        '''INSERT INTO marie_scheduler.job(id,dag_id,name,state,data,session_id)
        VALUES(%s,%s,'checks','suspended',%s,%s)''',
        job,
        dag,
        Jsonb({'hitl_scope': scope, 'metadata': {'fabric_group_id': 'test'}}),
        session,
    )
    await pool.execute(
        '''INSERT INTO marie_scheduler.job_attempt(
        run_attempt_id,job_id,job_name,dag_id,run_owner,scheduler_lease_owner,attempt_state,
        terminal_status,terminal_at) VALUES(%s,%s,'checks',%s,'owner','owner','suspended','SUSPENDED',now())''',
        attempt,
        job,
        dag,
    )
    await pool.execute(
        '''INSERT INTO marie_scheduler.job_suspension(
        id,job_id,dag_id,session_id,run_attempt_id,run_owner,organization_id,
        reason,checkpoint,request_digest,wait_pattern,interrupt,proposal,expires_at)
        VALUES(%s,%s,%s,%s,%s,'owner',%s,%s,%s,%s,%s,'{}',%s,now()+interval '1 hour')''',
        wait,
        job,
        dag,
        session,
        attempt,
        scope['organization_id'],
        reason,
        b'encrypted-private-session',
        'a' * 64,
        Jsonb({'source': [source], 'type': [event_type]}),
        Jsonb(proposal),
    )
    await pool.execute(
        'UPDATE marie_scheduler.job SET current_suspension_id=%s WHERE id=%s', wait, job
    )
    await pool.execute(
        "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'active')",
        member,
        scope['organization_id'],
    )
    data = {
        **proposal,
        'job_id': str(job),
        'dag_id': str(dag),
        'suspension_id': str(wait),
        'reason': reason,
        'session_id': str(session),
    }
    return data, str(member), str(attempt)


async def review_delivery(pool, dispatcher, scope, data, member, *, source=None):
    alias = 'review-' + uuid4().hex
    await dispatcher.provision(
        alias,
        {'type': 'human_review', 'assigned_user_id': member, 'title': 'Review'},
        **scope,
    )
    router = EventRouter(pool, dispatcher)
    await router.save_rule(
        scope['organization_id'],
        {
            'name': alias,
            'pattern': {
                'type': ['ai.marie.job.suspended.v1'],
                'data': {'job_id': [data['job_id']]},
            },
            'targets': [
                {
                    'type': 'human_review',
                    'binding': alias,
                    'id': alias,
                    'input_path': '$.data',
                }
            ],
        },
    )
    async with pool.acquire() as conn:
        await publish_organization(
            conn,
            **scope,
            source=source or f"urn:marie:suspension:{scope['organization_id']}",
            type='ai.marie.job.suspended.v1',
            id=data.get('suspension_id', str(uuid4())),
            data=data,
        )
    while await router.match_pending():
        pass
    row = await router.claim()
    assert row is not None
    return router, row, alias


def test_resume_registration_requires_operator_and_execution_scope():
    spec = {
        'type': 'resume',
        'queue': 'checks',
        'fabric_group_id': 'test',
        'approval_binding': 'review',
    }
    assert validate_registration(spec) == spec
    with pytest.raises(PermissionError):
        validate_registration(spec, self_service=True)
    for field in ('queue', 'fabric_group_id'):
        with pytest.raises(ValueError):
            validate_registration(
                {key: value for key, value in spec.items() if key != field}
            )


async def test_review_accepts_only_current_persisted_suspended_proposal(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    router, row, _ = await review_delivery(pool, dispatcher, scope, data, member)
    receipt = await dispatcher(
        row['id'], row['target'], row['event'], row['input'], **scope
    )
    assert receipt['review_id'] == str(row['id'])
    assert (
        await pool.fetchval(
            'SELECT request_payload FROM marie_studio.hitl_request WHERE id=%s',
            row['id'],
        )
        == data
    )
    assert (
        await pool.fetchval(
            'SELECT state::text FROM marie_scheduler.job WHERE id=%s', data['job_id']
        )
        == 'suspended'
    )


async def test_existing_review_receipt_survives_later_wait_invalidation(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    _, row, _ = await review_delivery(pool, dispatcher, scope, data, member)
    receipt = await dispatcher(
        row['id'], row['target'], row['event'], row['input'], **scope
    )
    await pool.execute(
        "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", data['job_id']
    )
    assert (
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
        == receipt
    )


async def test_review_completion_does_not_wait_on_another_delivery_read_gate(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    router, row, _ = await review_delivery(pool, dispatcher, scope, data, member)
    await router.deliver(row)
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended('event-rule:' || %s::text,0))",
            scope['organization_id'],
        )

        async def vote() -> None:
            async with pool.acquire() as voter, voter.transaction():
                await voter.execute(
                    "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,'approve')",
                    row['id'],
                    member,
                )
                await voter.execute(
                    "UPDATE marie_studio.hitl_request SET responded_by=%s,response_data='{\"decision\":\"approve\"}',status='completed' WHERE id=%s",
                    member,
                    row['id'],
                )

        await asyncio.wait_for(vote(), 1.5)


@pytest.mark.parametrize('decision', ['approve', 'reject'])
async def test_native_review_event_carries_wait_identity_and_resumes_same_job(
    runtime, decision
):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    router, row, review_binding = await review_delivery(
        pool, dispatcher, scope, data, member
    )
    await router.deliver(row)
    request = await pool.fetchval(
        'SELECT id FROM marie_studio.hitl_request WHERE id=%s', row['id']
    )
    assert request is not None
    alias = 'resume-' + uuid4().hex
    await dispatcher.provision(
        alias,
        {
            'type': 'resume',
            'queue': 'checks',
            'fabric_group_id': 'test',
            'approval_binding': review_binding,
        },
        **scope,
    )
    await router.save_rule(
        scope['organization_id'],
        {
            'name': alias,
            'pattern': {'type': ['ai.marie.review.completed.v1'], 'id': [str(request)]},
            'targets': [
                {
                    'type': 'resume',
                    'binding': alias,
                    'id': alias,
                    'input_path': '$.data',
                }
            ],
        },
    )
    await pool.execute(
        'INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,%s)',
        request,
        member,
        decision,
    )
    await pool.execute(
        "UPDATE marie_studio.hitl_request SET responded_by=%s,response_data=%s,status='completed' WHERE id=%s",
        member,
        Jsonb({'decision': decision}),
        request,
    )
    event = await pool.fetchval(
        "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'id'=%s AND payload->>'type'='ai.marie.review.completed.v1'",
        str(request),
    )
    assert event['source'] == f"urn:marie:review:{scope['organization_id']}"
    assert event['data'] == {
        'review_id': str(request),
        'decision': decision,
        'binding': review_binding,
        'document_id': data['document_id'],
        'document_revision': data['document_revision'],
        'suspension_id': data['suspension_id'],
    }
    if decision == 'approve':
        from marie.events.review import approved_input

        approval = (
            str(request),
            scope['organization_id'],
            review_binding,
            data['document_id'],
            data['document_revision'],
            event['source'],
        )
        async with pool.acquire() as conn, conn.transaction():
            assert await approved_input(conn, approval) == data
            with pytest.raises(TargetRejected):
                await approved_input(conn, (*approval[:-1], 'urn:foreign:review'))
            with pytest.raises(TargetRejected):
                await approved_input(conn, (approval[0], str(uuid4()), *approval[2:]))
    while await router.match_pending():
        pass
    resumed = await router.claim()
    assert resumed is not None
    receipt = await dispatcher(
        resumed['id'], resumed['target'], event, event['data'], **scope
    )
    assert receipt['job_id'] == data['job_id']
    assert receipt['suspension_id'] == data['suspension_id']
    assert (
        await dispatcher(
            resumed['id'], resumed['target'], event, event['data'], **scope
        )
        == receipt
    )
    assert (
        await pool.fetchval(
            'SELECT resume_event FROM marie_scheduler.job_suspension WHERE id=%s',
            data['suspension_id'],
        )
        == event
    )
    assert await pool.fetchrow(
        'SELECT state::text,retry_count FROM marie_scheduler.job WHERE id=%s',
        data['job_id'],
    ) == ('suspended', 0)


async def resume_delivery(
    pool,
    dispatcher,
    scope,
    data,
    *,
    approval_binding=None,
    queue='checks',
    fabric='test',
    event=None,
):
    alias = 'resume-' + uuid4().hex
    spec = {'type': 'resume', 'queue': queue, 'fabric_group_id': fabric}
    if approval_binding is not None:
        spec['approval_binding'] = approval_binding
    await dispatcher.provision(alias, spec, **scope)
    event = event or {
        'specversion': '1.0',
        'source': f"urn:test:external:{scope['organization_id']}",
        'type': 'test.ready',
        'id': str(uuid4()),
        'data': {
            'suspension_id': data['suspension_id'],
        },
    }
    router = EventRouter(pool, dispatcher)
    await router.save_rule(
        scope['organization_id'],
        {
            'name': alias,
            'pattern': {'source': [event['source']], 'id': [event['id']]},
            'targets': [
                {
                    'type': 'resume',
                    'binding': alias,
                    'id': alias,
                    'input_path': '$.data',
                }
            ],
        },
    )
    async with pool.acquire() as conn:
        await publish_organization(
            conn,
            **scope,
            source=event['source'],
            type=event['type'],
            id=event['id'],
            data=event['data'],
        )
    while await router.match_pending():
        pass
    row = await router.claim()
    assert row is not None
    return row


@pytest.mark.parametrize(
    'violation', ['summary', 'stale_wait', 'foreign_organization', 'expired']
)
async def test_review_rejects_unpersisted_or_stale_proposals(runtime, violation):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    if violation == 'summary':
        data['summary'] = 'Unpersisted instructions'
    elif violation == 'stale_wait':
        data['suspension_id'] = str(uuid4())
    elif violation == 'foreign_organization':
        await pool.execute(
            """UPDATE marie_scheduler.job SET data=jsonb_set(data,'{hitl_scope,organization_id}',to_jsonb(%s::uuid)) WHERE id=%s""",
            uuid4(),
            data['job_id'],
        )
    else:
        await pool.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=now()-interval '1 second' WHERE id=%s",
            data['suspension_id'],
        )
    _, row, _ = await review_delivery(pool, dispatcher, scope, data, member)
    with pytest.raises(TargetRejected):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
    assert (
        await pool.fetchval(
            'SELECT count(*) FROM marie_studio.hitl_request WHERE id=%s', row['id']
        )
        == 0
    )


async def test_external_event_resumes_without_retry_and_preserves_cleanup_gate(runtime):
    from marie.scheduler.suspension import SuspensionStore

    pool, dispatcher, scope = runtime
    data, _, attempt = await seed_wait(pool, scope, reason='external_event')
    row = await resume_delivery(pool, dispatcher, scope, data)
    receipt = await dispatcher(
        row['id'], row['target'], row['event'], row['input'], **scope
    )
    assert receipt['job_id'] == data['job_id']
    assert (
        await pool.fetchval(
            'SELECT state::text FROM marie_scheduler.job WHERE id=%s', data['job_id']
        )
        == 'suspended'
    )
    await SuspensionStore(pool).confirm_cleanup(
        data['suspension_id'], run_attempt_id=attempt
    )
    assert await pool.fetchrow(
        'SELECT state::text,retry_count,continuation_pending,session_id::text,dag_id::text FROM marie_scheduler.job WHERE id=%s',
        data['job_id'],
    ) == (
        'created',
        0,
        True,
        data['session_id'],
        data['dag_id'],
    )
    assert (
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
        == receipt
    )


@pytest.mark.parametrize(
    'violation',
    [
        'queue',
        'fabric',
        'stale_wait',
        'organization',
        'cancelled',
        'expired',
        'human_bypass',
        'forged_vote',
    ],
)
async def test_resume_rejects_wrong_execution_scope_and_unrecorded_approval(
    runtime, violation
):
    pool, dispatcher, scope = runtime
    human = violation in ('human_bypass', 'forged_vote')
    data, _, _ = await seed_wait(
        pool, scope, reason='human_approval' if human else 'external_event'
    )
    event = None
    if human:
        review = str(uuid4())
        event = {
            'specversion': '1.0',
            'source': f"urn:marie:review:{scope['organization_id']}",
            'type': 'ai.marie.review.completed.v1',
            'id': review,
            'data': {
                'review_id': review,
                'decision': 'approve',
                'binding': 'review',
                'document_id': data['document_id'],
                'document_revision': data['document_revision'],
                'suspension_id': data['suspension_id'],
            },
        }
    if violation == 'stale_wait':
        event = {
            'specversion': '1.0',
            'type': 'test.ready',
            'id': str(uuid4()),
            'source': f"urn:test:external:{scope['organization_id']}",
            'data': {'suspension_id': str(uuid4())},
        }
    row = await resume_delivery(
        pool,
        dispatcher,
        scope,
        data,
        queue='other' if violation == 'queue' else 'checks',
        approval_binding='review' if violation == 'forged_vote' else None,
        event=event,
    )
    if violation == 'fabric':
        await pool.execute(
            "UPDATE marie_scheduler.job SET data=jsonb_set(data,'{metadata,fabric_group_id}','\"other\"') WHERE id=%s",
            data['job_id'],
        )
    elif violation == 'organization':
        await pool.execute(
            """UPDATE marie_scheduler.job SET data=jsonb_set(data,'{hitl_scope,organization_id}',to_jsonb(%s::uuid)) WHERE id=%s""",
            uuid4(),
            data['job_id'],
        )
    elif violation == 'cancelled':
        await pool.execute(
            "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s",
            data['job_id'],
        )
    elif violation == 'expired':
        await pool.execute(
            "UPDATE marie_scheduler.job_suspension SET expires_at=now()-interval '1 second' WHERE id=%s",
            data['suspension_id'],
        )
    with pytest.raises(TargetRejected):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
    assert (
        await pool.fetchval(
            'SELECT resume_event FROM marie_scheduler.job_suspension WHERE id=%s',
            data['suspension_id'],
        )
        is None
    )


async def test_resume_and_delivery_receipt_rollback_together(runtime):
    pool, dispatcher, scope = runtime
    data, _, _ = await seed_wait(pool, scope, reason='external_event')
    row = await resume_delivery(pool, dispatcher, scope, data)
    await pool.execute(
        "UPDATE marie_scheduler.event_delivery SET receipt='{}' WHERE id=%s", row['id']
    )
    with pytest.raises(TargetRejected, match='receipt'):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
    assert (
        await pool.fetchval(
            'SELECT resume_event FROM marie_scheduler.job_suspension WHERE id=%s',
            data['suspension_id'],
        )
        is None
    )


async def test_completed_job_review_keeps_exact_completion_data(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    data['job_id'] = str(uuid4())
    original = {
        key: data[key]
        for key in ('job_id', 'dag_id', 'document_id', 'document_revision')
    }
    await pool.execute(
        "INSERT INTO marie_scheduler.job(id,dag_id,name,state,data,output) VALUES(%s,%s,'checks','completed',%s,%s)",
        data['job_id'],
        data['dag_id'],
        Jsonb({'hitl_scope': scope}),
        Jsonb(original),
    )
    router, row, alias = await review_delivery(
        pool, dispatcher, scope, original, member
    )
    await router.deliver(row)
    await pool.execute(
        "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,'approve')",
        row['id'],
        member,
    )
    await pool.execute(
        "UPDATE marie_studio.hitl_request SET responded_by=%s,response_data='{\"decision\":\"approve\"}',status='completed' WHERE id=%s",
        member,
        row['id'],
    )
    event = await pool.fetchval(
        "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'id'=%s AND payload->>'type'='ai.marie.review.completed.v1'",
        str(row['id']),
    )
    assert event['data'] == {
        'review_id': str(row['id']),
        'decision': 'approve',
        'binding': alias,
        'document_id': 'document-one',
        'document_revision': 2,
    }


async def test_numbered_migration_replay_preserves_resume_targets(runtime):
    pool, dispatcher, scope = runtime
    alias = 'existing-resume-' + uuid4().hex
    await dispatcher.provision(
        alias, {'type': 'resume', 'queue': 'checks', 'fabric_group_id': 'test'}, **scope
    )
    for _ in range(2):
        for name in (
            '110_event_target_registry.sql',
            '114_messaging_event_targets.sql',
            '116_native_review_completion.sql',
            '120_suspended_review_completion.sql',
        ):
            await pool.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
    target = await dispatcher.validate_target(
        {'type': 'resume', 'binding': alias, 'id': alias}, **scope
    )
    assert target['type'] == 'resume'


async def test_replayed_native_migration_keeps_suspension_identity(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    router, row, alias = await review_delivery(pool, dispatcher, scope, data, member)
    await router.deliver(row)
    await pool.execute(
        (SCHEMA / '116_native_review_completion.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    await pool.execute(
        "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,'reject')",
        row['id'],
        member,
    )
    await pool.execute(
        "UPDATE marie_studio.hitl_request SET responded_by=%s,response_data='{\"decision\":\"reject\"}',status='completed' WHERE id=%s",
        member,
        row['id'],
    )
    event = await pool.fetchval(
        "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'id'=%s AND payload->>'type'='ai.marie.review.completed.v1'",
        str(row['id']),
    )
    assert event['source'] == f"urn:marie:review:{scope['organization_id']}"
    assert event['data'] == {
        'review_id': str(row['id']),
        'decision': 'reject',
        'binding': alias,
        'document_id': data['document_id'],
        'document_revision': data['document_revision'],
        'suspension_id': data['suspension_id'],
    }


async def completed_review(pool, dispatcher, scope, data, member, before_vote=None):
    """Deliver the review of a wait and record its audited final vote."""
    decision = 'approve'
    router, row, alias = await review_delivery(pool, dispatcher, scope, data, member)
    await router.deliver(row)
    if before_vote:
        await before_vote(str(row['id']))
    await pool.execute(
        'INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,%s)',
        row['id'],
        member,
        decision,
    )
    await pool.execute(
        "UPDATE marie_studio.hitl_request SET responded_by=%s,response_data=%s,status='completed' WHERE id=%s",
        member,
        Jsonb({'decision': decision}),
        row['id'],
    )
    event = await pool.fetchval(
        "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'id'=%s AND payload->>'type'='ai.marie.review.completed.v1'",
        str(row['id']),
    )
    return alias, event


async def test_delivery_is_bound_to_its_owning_organization(runtime):
    from marie.events.targets import lock_delivery_target, persist_execution_receipt

    pool, dispatcher, scope = runtime
    other = await foreign_organization(pool)
    data, _, _ = await seed_wait(pool, scope, reason='external_event')
    row = await resume_delivery(pool, dispatcher, scope, data)
    # The same alias in another organization is a different registration.
    await dispatcher.provision(
        row['target']['binding'],
        {'type': 'resume', 'queue': 'checks', 'fabric_group_id': 'test'},
        **other,
    )
    with pytest.raises(TargetRejected):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **other)
    async with pool.acquire() as conn, conn.transaction():
        with pytest.raises(TargetRejected, match='No active target admission'):
            await lock_delivery_target(conn, row['id'], other['organization_id'])
        with pytest.raises(TargetRejected, match='No active target admission'):
            await persist_execution_receipt(
                conn, (str(row['id']), other['organization_id']), str(uuid4())
            )
        await lock_delivery_target(conn, row['id'], scope['organization_id'])
    assert await pool.fetchrow(
        'SELECT d.receipt,s.resume_event FROM marie_scheduler.event_delivery d,'
        'marie_scheduler.job_suspension s WHERE d.id=%s AND s.id=%s',
        row['id'],
        data['suspension_id'],
    ) == (None, None)


@pytest.mark.parametrize('reason', ['external_event', 'human_approval'])
async def test_another_organization_cannot_resume_a_wait(runtime, reason):
    pool, dispatcher, scope = runtime
    other = await foreign_organization(pool)
    data, member, _ = await seed_wait(pool, scope, reason=reason)
    binding = event = None
    if reason == 'human_approval':
        # A genuine completion of this wait, replayed through the other organization.
        binding, event = await completed_review(pool, dispatcher, scope, data, member)
        await dispatcher.provision(
            binding,
            {'type': 'human_review', 'assigned_user_id': member, 'title': 'Review'},
            **other,
        )
        event = {
            **event,
            'source': f"urn:marie:review:{other['organization_id']}",
        }
        event = {key: event[key] for key in ('source', 'type', 'id', 'data')}
    row = await resume_delivery(
        pool, dispatcher, other, data, approval_binding=binding, event=event
    )
    with pytest.raises(TargetRejected, match='Suspension unavailable'):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **other)
    assert await pool.fetchrow(
        'SELECT s.state,s.resume_event,j.state::text,d.receipt '
        'FROM marie_scheduler.job_suspension s JOIN marie_scheduler.job j ON j.id=s.job_id,'
        'marie_scheduler.event_delivery d WHERE s.id=%s AND d.id=%s',
        data['suspension_id'],
        row['id'],
    ) == ('waiting', None, 'suspended', None)


@pytest.mark.parametrize('producer', ['suspension', 'completed_job'])
async def test_another_organization_cannot_review_a_job(runtime, producer):
    pool, dispatcher, scope = runtime
    other = await foreign_organization(pool)
    data, _, _ = await seed_wait(pool, scope)
    outsider = uuid4()
    await pool.execute(
        "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'active')",
        outsider,
        other['organization_id'],
    )
    source = None
    if producer == 'completed_job':
        data = {
            key: data[key]
            for key in ('job_id', 'dag_id', 'document_id', 'document_revision')
        }
        data['job_id'] = str(uuid4())
        await pool.execute(
            "INSERT INTO marie_scheduler.job(id,dag_id,name,state,data,output) VALUES(%s,%s,'checks','completed',%s,%s)",
            data['job_id'],
            data['dag_id'],
            Jsonb({'hitl_scope': scope}),
            Jsonb(data),
        )
    else:
        source = f"urn:marie:suspension:{other['organization_id']}"
    _, row, _ = await review_delivery(
        pool, dispatcher, other, data, str(outsider), source=source
    )
    with pytest.raises(TargetRejected, match='unavailable in this organization'):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **other)
    assert (
        await pool.fetchval(
            'SELECT count(*) FROM marie_studio.hitl_request WHERE job_id=%s',
            data['job_id'],
        )
        == 0
    )


async def test_review_requires_assignee_membership_in_owning_organization(runtime):
    pool, dispatcher, scope = runtime
    other = await foreign_organization(pool)
    data, _, _ = await seed_wait(pool, scope)
    outsider = uuid4()
    await pool.execute(
        "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'active')",
        outsider,
        other['organization_id'],
    )
    _, row, _ = await review_delivery(pool, dispatcher, scope, data, str(outsider))
    with pytest.raises(TargetRejected, match='reviewer is unavailable'):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
    assert (
        await pool.fetchval(
            'SELECT count(*) FROM marie_studio.hitl_request WHERE id=%s', row['id']
        )
        == 0
    )


async def test_resume_rejects_a_review_decided_under_another_binding(runtime):
    pool, dispatcher, scope = runtime
    data, member, _ = await seed_wait(pool, scope)
    unrelated = 'review-' + uuid4().hex
    alias = 'resume-' + uuid4().hex
    router = EventRouter(pool, dispatcher)

    async def subscribe(review_id):
        await dispatcher.provision(
            unrelated,
            {'type': 'human_review', 'assigned_user_id': member, 'title': 'Review'},
            **scope,
        )
        await dispatcher.provision(
            alias,
            {
                'type': 'resume',
                'queue': 'checks',
                'fabric_group_id': 'test',
                'approval_binding': unrelated,
            },
            **scope,
        )
        await router.save_rule(
            scope['organization_id'],
            {
                'name': alias,
                'pattern': {
                    'type': ['ai.marie.review.completed.v1'],
                    'id': [review_id],
                },
                'targets': [
                    {
                        'type': 'resume',
                        'binding': alias,
                        'id': alias,
                        'input_path': '$.data',
                    }
                ],
            },
        )

    await completed_review(pool, dispatcher, scope, data, member, subscribe)
    while await router.match_pending():
        pass
    row = await router.claim()
    assert row is not None and row['target']['binding'] == alias
    with pytest.raises(TargetRejected, match='binding and organization'):
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
    assert (
        await pool.fetchval(
            'SELECT resume_event FROM marie_scheduler.job_suspension WHERE id=%s',
            data['suspension_id'],
        )
        is None
    )


async def test_resume_cannot_substitute_an_event_outside_its_durable_delivery(runtime):
    pool, dispatcher, scope = runtime
    data, _, _ = await seed_wait(pool, scope, reason='external_event')
    row = await resume_delivery(pool, dispatcher, scope, data)
    with pytest.raises(TargetRejected, match='delivery'):
        await dispatcher(
            row['id'],
            row['target'],
            {**row['event'], 'id': 'unseen'},
            row['input'],
            **scope,
        )
    assert (
        await pool.fetchval(
            'SELECT resume_event FROM marie_scheduler.job_suspension WHERE id=%s',
            data['suspension_id'],
        )
        is None
    )


@pytest.mark.parametrize('prefix', ['urn:marie:suspension:', 'URN:MARIE:TIMER:'])
def test_runtime_wait_sources_cannot_be_granted_or_configured_as_webhooks(prefix):
    from marie.events.access import EventGrant, validate_event_policy
    from marie.events.webhook_sources import WebhookSource

    source = prefix + str(uuid4())
    with pytest.raises(ValueError):
        validate_event_policy({'events:publish'}, {source}, set())
    grant = EventGrant(
        uuid4(),
        uuid4(),
        uuid4(),
        uuid4(),
        frozenset({'events:publish'}),
        frozenset({source}),
        frozenset(),
    )
    assert not grant.allows(source)
    with pytest.raises(ValueError):
        WebhookSource.from_config(
            {
                'organization_id': str(uuid4()),
                'source': source,
                'type': 'test.ready',
                'id_path': '$.id',
                'data_path': '$.data',
            },
            signing_secret='local-test-only',
        )


@pytest.mark.parametrize('prefix', ['urn:marie:suspension:', 'urn:marie:timer:'])
async def test_runtime_wait_sources_reject_external_publish_and_registration(
    runtime, prefix
):
    from marie.events.webhook_sources import (
        authorize_external_sources,
        provision_source,
    )

    pool, _, scope = runtime
    source = prefix + scope['organization_id']
    async with pool.acquire() as conn:
        with pytest.raises(PermissionError):
            await authorize_external_sources(conn, scope['organization_id'], [source])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            await conn.execute(
                'SELECT marie_scheduler.event_bus_lock_sources(%s,%s,true)',
                scope['organization_id'],
                [source],
            )
        with pytest.raises(PermissionError):
            await provision_source(
                conn,
                'forbidden-' + uuid4().hex,
                'workflow',
                {
                    'source': source,
                    'type': 'test.ready',
                    'queue': 'checks',
                    'planner': 'test',
                    'node': 'test',
                    'target_binding': 'test',
                },
                **scope,
            )
