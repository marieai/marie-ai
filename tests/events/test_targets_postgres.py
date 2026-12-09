"""Exercise real scheduler admission and recovery on an isolated local PostgreSQL."""

from __future__ import annotations

from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import tuple_row

from marie.events.publish import emit
from marie.events.routing import EventRouter
from marie.events.targets import SchedulerTargetDispatcher, TargetRejected, _digest
from marie.events.webhook_sources import provision_source
from marie.logging_core.logger import MarieLogger
from marie.query_planner.base import QueryPlanRegistry
from marie.scheduler.psql import PostgreSQLJobScheduler
from marie.scheduler.repository.async_job_repository import AsyncJobRepository
from marie.scheduler.services.dag_submission_service import DagSubmissionService
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from tests.events.conftest import ORG, SCHEMA, TENANT


@pytest.fixture
async def runtime(event_database, monkeypatch):
    connection = conninfo_to_dict(event_database[0])
    pool = AsyncPostgresConnectionPool()
    await pool.initialize(
        dict(
            hostname=connection['host'],
            port=int(connection['port']),
            username=connection['user'],
            password='',
            database=connection['dbname'],
        ),
        row_factory=tuple_row,
        autocommit=True,
    )
    try:
        for name in (
            '002_enums.sql',
            '004_queue.sql',
            '005_job.sql',
            '007_dag.sql',
            '062_job_search_document.sql',
            '065_job_attempt.sql',
            '107_event_routing.sql',
            '108_event_review_completion.sql',
            '109_event_access.sql',
            '110_event_target_registry.sql',
            '111_event_source_registry.sql',
            '115_job_event_scope.sql',
            '116_native_review_completion.sql',
            'lease/013_resolve_dag_state.sql',
        ):
            await pool.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        await pool.execute(
            'ALTER TABLE marie_scheduler.job ADD COLUMN IF NOT EXISTS llm_routing_ready boolean DEFAULT true'
        )
        await pool.execute(
            "INSERT INTO marie_scheduler.queue(name) VALUES ('checks') ON CONFLICT DO NOTHING"
        )
        plan = {
            'nodes': [
                {
                    'task_id': 'check',
                    'query_str': 'Validate extracted fields',
                    'definition': {
                        'method': 'EXECUTOR_ENDPOINT',
                        'endpoint': 'check_executor://validate',
                        'params': {},
                    },
                }
            ]
        }
        plan['nodes'].append(
            {
                'task_id': 'render',
                'query_str': 'Render document',
                'dependencies': ['check'],
                'definition': {
                    'method': 'EXECUTOR_ENDPOINT',
                    'endpoint': 'render_executor://render',
                    'params': {},
                },
            }
        )
        name = 'test_' + uuid4().hex
        monkeypatch.setattr(QueryPlanRegistry, '_storage_path', None)
        assert QueryPlanRegistry.register_from_json(name, plan, version='r4')
        try:
            scheduler = object.__new__(PostgreSQLJobScheduler)
            scheduler.repository = AsyncJobRepository(
                {'event_bus_enabled': True}, pool=pool
            )
            async with pool.acquire() as conn:
                await provision_source(
                    conn,
                    'fields',
                    'workflow',
                    {
                        'queue': 'checks',
                        'planner': name,
                        'node': 'Validate extracted fields',
                        'target_binding': 'validate',
                        'type': 'fields.validated',
                        'source': '/validation',
                        'input_paths': {'revision': '$.output.revision'},
                        'input_template': {'revision': '<revision>'},
                    },
                    organization_id=ORG,
                    tenant_id=TENANT,
                )
            scheduler.submit_job = DagSubmissionService(
                repository=scheduler.repository,
                dag_admission_callback=AsyncMock(return_value=True),
                known_queues={'checks'},
                notify_callback=AsyncMock(return_value=True),
                is_running=lambda: True,
                submission_processed_callback=None,
                logger=MarieLogger('target_test'),
            ).persist
            monkeypatch.setattr(
                'marie.scheduler.planner_util.plan_to_yaml', lambda _: None
            )
            grant = {'organization_id': str(ORG), 'tenant_id': str(TENANT)}
            targets = {
                'validate': {
                    'type': 'dag',
                    'queue': 'checks',
                    'planner': name,
                    'revision': 'r4',
                    'plan_sha256': _digest(plan),
                    'fabric_group_id': 'test',
                },
                'suggest': {
                    'type': 'agent',
                    'queue': 'checks',
                    'agent_ref': 'suggestion@v2',
                    'revision': 'v2',
                    'fabric_group_id': 'test',
                },
            }
            dispatch = SchedulerTargetDispatcher(
                scheduler, pool, fabric_group_id='test'
            )
            for alias, spec in targets.items():
                await dispatch.provision(alias, spec, **grant)
            yield scheduler, pool, dispatch, name
        finally:
            QueryPlanRegistry.unregister_by_id(name)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_publish_from_dag_and_recover_accepted_downstream(runtime, monkeypatch):
    scheduler, pool, dispatcher, name = runtime
    router = EventRouter(pool, dispatcher)
    trigger = str(uuid4())
    for pattern, binding, kind in [
        (trigger, 'validate', 'dag'),
        ('fields.validated', 'suggest', 'agent'),
    ]:
        await router.save_rule(
            ORG,
            TENANT,
            {
                'name': binding,
                'pattern': {'type': [pattern]},
                'targets': [
                    {
                        'id': binding,
                        'type': kind,
                        'binding': binding,
                        'input_path': '$.data',
                    }
                ],
            },
        )
    async with pool.acquire() as conn:
        await emit(
            conn,
            organization_id=ORG,
            tenant_id=TENANT,
            source='/uploads',
            type=trigger,
            id=trigger,
            data={
                'document_id': 'doc17',
                'document_revision': 4,
                'organization_id': 'untrusted',
            },
        )
    assert await router.match_pending()
    row = await router.claim()
    scope = dict(organization_id=ORG, tenant_id=TENANT)
    with monkeypatch.context() as patch:
        patch.setattr(
            scheduler.repository,
            '_publish_dag_event',
            AsyncMock(side_effect=RuntimeError('append unavailable')),
        )
        with pytest.raises(RuntimeError, match='append unavailable'):
            await dispatcher(
                row['id'], row['target'], row['event'], row['input'], **scope
            )
    assert not await pool.fetchval(
        "SELECT EXISTS(SELECT FROM marie_scheduler.job WHERE data#>>'{metadata,ref_id}'=%s)",
        str(row['id']),
    )
    first = await dispatcher(
        row['id'], row['target'], row['event'], row['input'], **scope
    )
    # Simulate a lost response before the worker marks delivery successful.
    assert (
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
        == first
    )
    await router._finish(row, first)
    dag_id = first['execution_id']
    assert await pool.fetchrow(
        'SELECT event_organization_id,event_tenant_id,event_workspace_id,event_depth '
        'FROM marie_scheduler.dag WHERE id=%s',
        UUID(dag_id),
    ) == (ORG, TENANT, None, 1)

    async def phases():
        return await pool.fetch(
            """SELECT payload->>'type',payload->'data',scope,payload->'mariedepth'
               FROM marie_scheduler.event_log WHERE payload->>'subject'=%s ORDER BY event_log_id""",
            dag_id,
        )

    assert await phases() == [
        ('checks.scheduled', {'job_id': dag_id, 'status': 'scheduled'}, 'TENANT', 1)
    ]
    repo = scheduler.repository
    with monkeypatch.context() as patch:
        patch.setattr(
            repo,
            '_publish_dag_event',
            AsyncMock(side_effect=RuntimeError('unavailable')),
        )
        with pytest.raises(RuntimeError, match='unavailable'):
            await repo.mark_dag_as_active(dag_id, subscribed_queues=None)
    assert (
        await pool.fetchval(
            'SELECT state FROM marie_scheduler.dag WHERE id=%s', UUID(dag_id)
        )
        == 'created'
    )
    for _ in range(2):
        assert await repo.mark_dag_as_active(dag_id, subscribed_queues=None)
    assert [row[0] for row in await phases()] == ['checks.scheduled', 'checks.started']
    job_id, meta = await pool.fetchrow(
        "SELECT id,data->'metadata' FROM marie_scheduler.job WHERE dag_id=%s AND data#>>'{metadata,name}'='Validate extracted fields'",
        (UUID(dag_id)),
    )
    assert (
        meta['organization_id'] == str(ORG)
        and meta['event_input']['organization_id'] == 'untrusted'
    )
    attempt = uuid4()
    await pool.execute(
        "UPDATE marie_scheduler.job SET state='active',run_owner='test',run_attempt_id=%s WHERE id=%s",
        attempt,
        job_id,
    )
    terminal = dict(
        job_id=str(job_id),
        queue_name='checks',
        dag_id=dag_id,
        run_owner='test',
        run_attempt_id=str(attempt),
        scheduler_lease_owner='test',
        gateway_instance_id=None,
        terminal_status='SUCCEEDED',
        source='executor',
        output_metadata={'revision': 4},
    )
    # An unavailable publish rolls the accepted terminal transition and its audit back.
    with monkeypatch.context() as patch:
        patch.setattr(
            'marie.events.emissions.publish_organization',
            AsyncMock(side_effect=RuntimeError('unavailable')),
        )
        with pytest.raises(RuntimeError, match='unavailable'):
            await scheduler.repository.transition_job_attempt_terminal(**terminal)
    assert (
        await pool.fetchval(
            "SELECT state::text FROM marie_scheduler.job WHERE id=%s", job_id
        )
        == 'active'
    )
    assert (await scheduler.repository.transition_job_attempt_terminal(**terminal))[0]
    assert not (await scheduler.repository.transition_job_attempt_terminal(**terminal))[
        0
    ]
    while await router.match_pending():
        pass
    next_row = await router.claim()
    assert next_row['input'] == {'revision': 4}
    assert (
        next_row['event']['causationid'] == trigger
        and next_row['event']['mariedepth'] == 1
    )
    await router.deliver(next_row)
    agent_data = await pool.fetchval(
        "SELECT data FROM marie_scheduler.job WHERE data->>'event_binding'='suggest'"
    )
    assert agent_data['metadata']['op_params']['agent_ref'] == 'suggestion@v2'
    assert agent_data['metadata']['op_params']['input'] == {'revision': 4}
    assert agent_data['metadata']['op_params']['idempotency_key'] == str(next_row['id'])
    assert (
        await pool.fetchval(
            "SELECT state::text FROM marie_scheduler.job WHERE dag_id=%s AND data#>>'{metadata,name}'='Render document'",
            UUID(dag_id),
        )
        == 'created'
    )
    await pool.execute(
        "UPDATE marie_scheduler.job SET state='completed' WHERE dag_id=%s", UUID(dag_id)
    )
    # Execution facts commit even if publication is throttled or the admitted tenant is suspended.
    await pool.execute(
        "UPDATE marie_scheduler.event_bus_quota SET tokens=0, refilled_at=now()+interval '1 hour' WHERE organization_id=%s",
        ORG,
    )
    await pool.execute(
        "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s", TENANT
    )
    try:
        for _ in range(2):
            assert await repo.resolve_dag_state(dag_id) == 'completed'
        assert [row[0] for row in await phases()] == [
            'checks.scheduled',
            'checks.started',
            'checks.completed',
        ]
        assert (
            await pool.fetchval(
                'SELECT state FROM marie_scheduler.dag WHERE id=%s', UUID(dag_id)
            )
            == 'completed'
        )
    finally:
        await pool.execute(
            "UPDATE marie_runtime.tenant SET status='active' WHERE id=%s", TENANT
        )
        await pool.execute(
            "UPDATE marie_scheduler.event_bus_quota SET tokens=burst_size,refilled_at=now() WHERE organization_id=%s",
            ORG,
        )
    # Even after the scheduler forgets an old DAG, the admission receipt belongs to the delivery.
    await pool.execute("DELETE FROM marie_scheduler.job WHERE dag_id=%s", UUID(dag_id))
    assert (
        await dispatcher(row['id'], row['target'], row['event'], row['input'], **scope)
        == first
    )
    with pytest.raises(TargetRejected):
        await dispatcher(
            row['id'],
            row['target'],
            row['event'],
            row['input'],
            organization_id=uuid4(),
            tenant_id=TENANT,
        )


@pytest.mark.asyncio
async def test_scoped_review_final_transition_admits_only_approved_input(runtime):
    scheduler, pool, _, _ = runtime
    from psycopg.types.json import Jsonb

    member = uuid4()
    job, dag = uuid4(), uuid4()
    # These are the Studio-owned columns the target reads or writes.
    await pool.execute(
        """CREATE SCHEMA IF NOT EXISTS marie_studio;
        CREATE TABLE IF NOT EXISTS marie_studio.organization_membership(user_id uuid,organization_id uuid,status text, PRIMARY KEY (organization_id,user_id));
        CREATE TABLE marie_studio.hitl_response(id bigserial PRIMARY KEY,request_id uuid,user_id uuid,decision text);
        CREATE TABLE marie_studio.hitl_request(id uuid PRIMARY KEY,job_id uuid NOT NULL,dag_id uuid NOT NULL,node_task_id text,
          request_type text,status text,priority text,title text,assigned_user_ids uuid[],assigned_roles text[],escalate_user_ids uuid[],
          context_data jsonb,request_payload jsonb,updated_at timestamptz,response_data jsonb,responded_by uuid)"""
    )
    await pool.execute(
        (SCHEMA / '108_event_review_completion.sql')
        .read_text()
        .replace('{schema}', 'marie_scheduler')
    )
    await pool.execute('SELECT marie_scheduler.install_event_review_completion()')
    await pool.execute(
        "INSERT INTO marie_studio.organization_membership(user_id,organization_id,status) VALUES (%s,%s,'active')",
        member,
        ORG,
    )
    await pool.execute(
        "INSERT INTO marie_scheduler.job(id,dag_id,name,data,state,output) VALUES (%s,%s,'checks',%s,'completed',%s)",
        job,
        dag,
        Jsonb({'hitl_scope': {'organization_id': str(ORG), 'tenant_id': str(TENANT)}}),
        Jsonb({'document_id': 'd17', 'document_revision': 7}),
    )
    scope = {'organization_id': str(ORG), 'tenant_id': str(TENANT)}
    dispatch = SchedulerTargetDispatcher(scheduler, pool, fabric_group_id='test')
    await dispatch.provision(
        'review',
        {
            'type': 'human_review',
            'assigned_user_id': str(member),
            'title': 'Validate revision',
        },
        **scope,
    )
    await dispatch.provision(
        'approve-agent',
        {
            'type': 'agent',
            'queue': 'checks',
            'fabric_group_id': 'test',
            'agent_ref': 'approved@v1',
            'revision': 'v1',
            'approval_binding': 'review',
        },
        **scope,
    )
    router = EventRouter(pool, dispatch)
    source = str(uuid4())
    review_rule = await router.save_rule(
        ORG,
        TENANT,
        {
            'name': 'review',
            'pattern': {'type': [source]},
            'targets': [
                {
                    'type': 'human_review',
                    'binding': 'review',
                    'id': 'review',
                    'input_path': '$.data',
                }
            ],
        },
    )
    agent_rule = await router.save_rule(
        ORG,
        TENANT,
        {
            'name': 'approved agent',
            'pattern': {
                'type': ['ai.marie.review.completed.v1'],
                'data': {'decision': ['approve']},
            },
            'targets': [
                {
                    'type': 'agent',
                    'id': 'granted',
                    'binding': 'approve-agent',
                    'input_path': '$.data',
                }
            ],
        },
    )
    agent = agent_rule['targets'][0]
    for decision in ('reject', 'approve'):
        original = {
            'document_id': 'd17',
            'document_revision': 7,
            'job_id': str(job),
            'dag_id': str(dag),
        }
        async with pool.acquire() as conn:
            await emit(
                conn,
                organization_id=ORG,
                tenant_id=TENANT,
                source='/doc',
                type=source,
                id=str(uuid4()),
                data=original,
            )
        while await router.match_pending():
            pass
        row = await router.claim()
        assert row['rule_id'] == str(review_rule['id']) or str(row['rule_id']) == str(
            review_rule['id']
        )
        if decision == 'approve':
            # Native jobs admitted on next retain trusted event markers across this upgrade.
            await pool.execute(
                "UPDATE marie_scheduler.job SET data=%s WHERE id=%s",
                Jsonb({'metadata': scope}),
                job,
            )
            with pytest.raises(TargetRejected, match='Producing job unavailable'):
                await dispatch(
                    row['id'], row['target'], row['event'], row['input'], **scope
                )
            await pool.execute(
                "UPDATE marie_scheduler.job SET data=%s WHERE id=%s",
                Jsonb({'metadata': scope, 'event_binding': 'producer'}),
                job,
            )
        await router.deliver(row)
        receipt = await pool.fetchval(
            'SELECT receipt FROM marie_scheduler.event_delivery WHERE id=%s',
            UUID(str(row['id'])),
        )
        assert receipt['review_id'] == str(row['id'])
        review = UUID(receipt['review_id'])
        assert (
            await pool.fetchval(
                'SELECT request_type FROM marie_studio.hitl_request WHERE id=%s', review
            )
            == 'approval'
        )
        asserted = {
            'review_id': str(review),
            'document_id': 'd17',
            'document_revision': 7,
        }
        with pytest.raises(TargetRejected, match='Final approval'):
            await dispatch(
                uuid4(), agent, {'source': '/note', 'id': 'invented'}, asserted, **scope
            )
        await pool.execute(
            "UPDATE marie_studio.hitl_request SET status='in_review',response_data=%s,responded_by=%s WHERE id=%s",
            Jsonb({'decision': decision}),
            member,
            review,
        )
        # A final status without a matching Studio vote is not decision evidence.
        await pool.execute(
            "UPDATE marie_studio.hitl_request SET status='completed' WHERE id=%s",
            review,
        )
        assert (
            await pool.fetchval(
                "SELECT count(*) FROM marie_scheduler.event_bus_receipt WHERE source=%s AND ce_id=%s",
                f'urn:marie:review:{ORG}:{TENANT}',
                str(review),
            )
            == 0
        )
        await pool.execute(
            "UPDATE marie_studio.hitl_request SET status='in_review' WHERE id=%s",
            review,
        )
        await pool.execute(
            "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES (%s,%s,%s)",
            review,
            member,
            decision,
        )
        await pool.execute(
            "UPDATE marie_scheduler.event_bus_quota SET tokens=0,refilled_at=now()+interval '1 hour' WHERE organization_id=%s",
            ORG,
        )
        try:
            with pytest.raises(psycopg.DatabaseError) as throttled:
                await pool.execute(
                    "SELECT * FROM marie_scheduler.event_bus_publish(%s,%s,%s)",
                    ORG,
                    TENANT,
                    Jsonb(
                        {
                            'specversion': '1.0',
                            'source': f'urn:marie:review:{ORG}:{TENANT}',
                            'type': 'ai.marie.review.completed.v1',
                            'id': str(review),
                        }
                    ),
                )
            assert throttled.value.sqlstate == 'P0429'
            if decision == 'approve':
                await pool.execute(
                    "UPDATE marie_runtime.tenant SET status='suspended' WHERE id=%s",
                    TENANT,
                )
            for status in ('completed', 'in_review', 'completed', 'completed'):
                await pool.execute(
                    "UPDATE marie_studio.hitl_request SET status=%s WHERE id=%s",
                    status,
                    review,
                )
            assert (
                await pool.fetchval(
                    "SELECT count(*) FROM marie_scheduler.event_bus_receipt r "
                    "JOIN marie_scheduler.event_bus_pending p USING(event_log_id) "
                    "WHERE r.source=%s AND r.ce_id=%s",
                    f'urn:marie:review:{ORG}:{TENANT}',
                    str(review),
                )
                == 1
            )
            assert (
                await pool.fetchval(
                    "SELECT tokens FROM marie_scheduler.event_bus_quota WHERE organization_id=%s",
                    ORG,
                )
                == 0
            )
            if decision == 'approve':
                assert await router.match_pending()
                assert await router.claim() is None
        finally:
            await pool.execute(
                "UPDATE marie_runtime.tenant SET status='active' WHERE id=%s", TENANT
            )
            await pool.execute(
                "UPDATE marie_scheduler.event_bus_quota SET tokens=burst_size,refilled_at=now() WHERE organization_id=%s",
                ORG,
            )
        await router.match_pending()
        if decision == 'reject':
            assert await router.claim() is None
            with pytest.raises(TargetRejected):
                await dispatch(
                    uuid4(),
                    agent,
                    {'source': '/note', 'id': 'forged'},
                    asserted,
                    **scope,
                )
        else:
            approved = await router.claim()
            assert approved['event']['data']['review_id'] == str(review)
            assert approved['event']['data']['binding'] == 'review'
            with pytest.raises(TargetRejected):
                await dispatch(
                    approved['id'],
                    approved['target'],
                    approved['event'],
                    {**asserted, 'document_revision': 6},
                    **scope,
                )
            await router.deliver(approved)
            admission = await pool.fetchval(
                'SELECT receipt FROM marie_scheduler.event_delivery WHERE id=%s',
                UUID(str(approved['id'])),
            )
            stored = await pool.fetchval(
                "SELECT data->'metadata'->'op_params' FROM marie_scheduler.job WHERE dag_id=%s",
                UUID(admission['execution_id']),
            )
            assert stored['input'] == original
            assert await router.claim() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'policy,expected',
    [
        ('native', True),
        ('http', False),
        ('other_source', False),
        ('other_tenant', False),
        ('other_organization', False),
        ('other_key', False),
        ('revoked', False),
        ('disabled', False),
    ],
)
async def test_native_publish_grant_on_fenced_job_completion(
    runtime, event_database, policy, expected
):
    from psycopg.types.json import Jsonb

    from marie.events.access import resolve_event_grant
    from marie.events.emissions import admit_workflow_event_source
    from marie.events.manage_access import set_grant, unbind_key
    from marie.events.webhook_sources import set_source_enabled
    from tests.events.studio_identity import install_studio_identity, seed_studio_key

    scheduler, pool, _, name = runtime
    source = f'/native/{uuid4()}'
    owner = {'organization_id': str(ORG), 'tenant_id': str(TENANT)}
    principal = uuid4()
    async with pool.acquire() as conn:
        registration_id = await provision_source(
            conn,
            'extract-' + name,
            'workflow',
            {
                'source': source,
                'publisher_principal_id': str(
                    uuid4() if policy == 'other_key' else principal
                ),
                'queue': 'checks',
                'node': 'Extract',
                'planner': name,
                'type': 'extracted',
                'input_path': '$.output',
            },
            organization_id=ORG,
            tenant_id=TENANT,
        )
    with psycopg.connect(event_database[0]) as conn:
        install_studio_identity(conn)
        issued_org, issued_tenant = ORG, TENANT
        if policy == 'other_organization':
            issued_org = uuid4()
            conn.execute(
                "INSERT INTO marie_runtime.organization (id,name,slug,owner_id) VALUES(%s,'Org',%s,%s)",
                (issued_org, str(issued_org), uuid4()),
            )
        if policy in ('other_tenant', 'other_organization'):
            issued_tenant = uuid4()
            conn.execute(
                "INSERT INTO marie_runtime.tenant(id,organization_id,name,slug) VALUES (%s,%s,'Tenant',%s)",
                (issued_tenant, issued_org, str(issued_tenant)),
            )
        token, credential, _ = seed_studio_key(conn, issued_org)
        scopes = {'events:publish' if policy == 'http' else 'events:emit'}
        if policy == 'http':
            sources = {'/external/' + name}
        else:
            sources = {source if policy != 'other_source' else '/unrelated'}
        set_grant(
            conn, principal, credential, issued_tenant, scopes=scopes, sources=sources
        )
    async with pool.acquire() as conn, conn.transaction():
        grant = await resolve_event_grant(conn, token, 'events:emit')
        if policy in ('native', 'disabled', 'revoked'):
            admitted = await admit_workflow_event_source(conn, registration_id, grant)
            assert admitted == dict(
                queue='checks',
                planner=name,
                **owner,
                workspace_id=None,
                credential_id=str(credential),
                registration_id=str(registration_id),
            )
        else:
            with pytest.raises((PermissionError, LookupError)):
                await admit_workflow_event_source(conn, registration_id, grant)
    if policy == 'revoked':
        with psycopg.connect(event_database[0]) as conn:
            unbind_key(conn, credential)
    if policy == 'disabled':
        async with pool.acquire() as conn:
            assert await set_source_enabled(
                conn, registration_id, False, organization_id=ORG, tenant_id=TENANT
            )
    job, dag, attempt = uuid4(), uuid4(), uuid4()
    await pool.execute(
        """INSERT INTO marie_scheduler.job(id,dag_id,name,data,state,run_owner,run_attempt_id)
                         VALUES(%s,%s,'checks',%s,'active','executor',%s)""",
        job,
        dag,
        Jsonb(
            {
                'event_credential_id': str(credential),
                'event_source_registration_id': str(registration_id),
                'metadata': {**owner, 'planner': name, 'name': 'Extract'},
            }
        ),
        attempt,
    )
    terminal = dict(
        job_id=str(job),
        queue_name='checks',
        dag_id=str(dag),
        run_owner='executor',
        run_attempt_id=str(attempt),
        scheduler_lease_owner='test',
        gateway_instance_id=None,
        terminal_status='SUCCEEDED',
        source='executor',
        output_metadata={'document_id': 'doc1', 'document_revision': 7},
    )
    assert (await scheduler.repository.transition_job_attempt_terminal(**terminal))[0]
    emitted = await pool.fetchval(
        "SELECT payload FROM marie_scheduler.event_log WHERE payload->>'source'=%s",
        source,
    )
    assert bool(emitted) is expected
    if expected:
        assert emitted['producerjobid'] == str(job) and emitted['mariedepth'] == 1
        assert emitted['data'] == terminal['output_metadata']
