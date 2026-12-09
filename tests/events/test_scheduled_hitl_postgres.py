"""Exercise planner review tasks against ordinary scheduler jobs and Studio review rows."""

import asyncio
from uuid import uuid4

import psycopg
import pytest
from docarray import DocList
from docarray.documents import TextDoc
from psycopg.conninfo import conninfo_to_dict
from psycopg.types.json import Jsonb

from marie.executor.hitl import HitlApprovalExecutor, HitlCorrectionExecutor
from marie.query_planner.hitl import (
    HitlApprovalQueryDefinition,
    HitlCorrectionQueryDefinition,
    hitl_route,
)
from tests.events.conftest import SCHEMA


@pytest.fixture(scope="module")
def review_db(event_database):
    dsn, org = event_database
    with psycopg.connect(dsn) as conn:
        for name in (
            '002_enums.sql',
            '005_job.sql',
            '007_dag.sql',
            '042_reset_job.sql',
            '065_job_attempt.sql',
            '112_scheduled_hitl_lifecycle.sql',
        ):
            conn.execute(
                (SCHEMA / name).read_text().replace('{schema}', 'marie_scheduler')
            )
        # The scheduler migration and terminal cleanup also run before Studio is installed.
        assert conn.execute(
            "SELECT to_regclass('marie_studio.hitl_request')"
        ).fetchone() == (None,)
        core_job = uuid4()
        conn.execute(
            """INSERT INTO marie_scheduler.job(id,dag_id,name,state,data)
                     VALUES(%s,%s,'core','active',%s)""",
            (
                core_job,
                uuid4(),
                Jsonb(
                    {'metadata': {'op_params': {'hitl': {'method': 'HITL_APPROVAL'}}}}
                ),
            ),
        )
        conn.execute(
            "UPDATE marie_scheduler.job SET state='cancelled' WHERE id=%s", (core_job,)
        )
        conn.execute("DELETE FROM marie_scheduler.job WHERE id=%s", (core_job,))
        conn.execute(
            """
            CREATE SCHEMA marie_studio;
            CREATE TYPE marie_studio.hitl_request_type AS ENUM ('approval','correction','annotation','review','escalation');
            CREATE TYPE marie_studio.hitl_request_status AS ENUM ('pending','in_review','completed','auto_approved','timeout','escalated','cancelled');
            CREATE TYPE marie_studio.hitl_priority AS ENUM ('low','medium','high','critical');
            CREATE TABLE marie_studio.organization_membership (
                organization_id uuid, user_id uuid, role text, status text, PRIMARY KEY(organization_id,user_id));
            CREATE TABLE marie_studio.hitl_request (
                id uuid PRIMARY KEY, job_id uuid, dag_id uuid, node_task_id text, request_type marie_studio.hitl_request_type,
                status marie_studio.hitl_request_status, priority marie_studio.hitl_priority, assigned_user_ids uuid[], assigned_roles text[], require_all_approval boolean,
                title text, description text, context_data jsonb, request_payload jsonb, approval_options jsonb,
                default_option text, ui_config jsonb, timeout_at timestamptz, timeout_strategy text, escalate_user_ids uuid[],
                auto_approved boolean DEFAULT false, responded_by uuid, response_data jsonb, responded_at timestamptz, updated_at timestamptz);
            CREATE TABLE marie_studio.hitl_response (
                id bigserial PRIMARY KEY, request_id uuid REFERENCES marie_studio.hitl_request(id), user_id uuid, decision text, corrected_data jsonb,
                selected_options text[] DEFAULT '{}', created_at timestamptz DEFAULT now());
        """
        )
    yield dsn, org


def worker_database(dsn: str) -> dict:
    cfg = conninfo_to_dict(dsn)
    return dict(
        host=cfg['host'],
        port=cfg['port'],
        user=cfg['user'],
        database=cfg['dbname'],
        password='',
    )


def foreign_organization(conn):
    """Add a second real organization whose jobs and members must stay separate."""
    other = uuid4()
    conn.execute(
        "INSERT INTO marie_runtime.organization(id,name,slug,owner_id) VALUES (%s,'Other',%s,%s)",
        (other, str(other), uuid4()),
    )
    return other


def schedule(conn, org, definition):
    job, dag, attempt = uuid4(), uuid4(), uuid4()
    spec = definition.model_dump(mode="json")
    route = hitl_route(definition.method)
    scope = {'organization_id': str(org)}
    data = {'hitl_scope': scope, 'metadata': {'on': route, 'op_params': {'hitl': spec}}}
    conn.execute(
        """INSERT INTO marie_scheduler.job(id,name,dag_id,state,run_attempt_id,run_owner,run_lease_expires_at,data)
                  VALUES(%s,'checks',%s,'active',%s,'owner',now()+interval '5 minutes',%s)""",
        (job, dag, attempt, Jsonb(data)),
    )
    conn.execute(
        """INSERT INTO marie_scheduler.job_attempt(run_attempt_id,job_id,job_name,dag_id,run_owner,scheduler_lease_owner,executor)
                  VALUES(%s,%s,'checks',%s,'owner','owner',%s)""",
        (attempt, job, dag, route.split('://')[0]),
    )
    return dict(
        job_id=str(job),
        node_task_id=str(job),
        dag_id=str(dag),
        run_attempt_id=str(attempt),
        run_owner='owner',
        payload={'op_params': {'hitl': spec}},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action",
    [
        "approve",
        "reject",
        "correction",
        "choice",
        "foreign_responder",
        "changed_summary",
        "revoked",
        "stale",
    ],
)
async def test_studio_response_unlocks_only_authenticated_current_job(
    review_db, action
):
    dsn, org = review_db
    db_config = worker_database(dsn)
    reviewer = uuid4()
    cls = HitlApprovalExecutor
    definition = HitlApprovalQueryDefinition(
        title='Review', assigned_to={'user_ids': [str(reviewer)]}
    )
    if action == 'choice':
        definition = HitlApprovalQueryDefinition(
            title='Select',
            approval_type='single_choice',
            options=[{'label': 'Urgent', 'value': 'urgent'}],
            assigned_to=definition.assigned_to,
        )
    if action == 'correction':
        cls = HitlCorrectionExecutor
        definition = HitlCorrectionQueryDefinition(
            title='Edit',
            correction_type='text',
            assigned_to=definition.assigned_to,
            params={'original_data': {'field': 'old', 'unchanged': 1}},
        )
    executor = cls(db_config=db_config, poll_interval=0.02, max_poll_attempts=100)
    endpoint = '/hitl/correction' if action == 'correction' else '/hitl/approval'

    async def route(docs, parameters):
        completed = []

        async def callback(output, error):
            completed.append((output, error))

        await executor.__acall__(
            endpoint,
            tracing_context=None,
            docs=docs,
            parameters=parameters,
            completion_callback=callback,
        )
        ((output, error),) = completed
        return error or output

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO marie_studio.organization_membership VALUES (%s,%s,'member','active')",
            (org, reviewer),
        )
        args = schedule(conn, org, definition)
        attempts = [
            asyncio.create_task(route(docs=DocList[TextDoc](), parameters=args))
            for _ in range(2)
        ]
        try:
            for _ in range(100):
                row = conn.execute(
                    "SELECT id,context_data FROM marie_studio.hitl_request WHERE job_id=%s",
                    (args['job_id'],),
                ).fetchone()
                if row or any(t.done() for t in attempts):
                    break
                await asyncio.sleep(0.02)
            if row is None:
                await asyncio.gather(*attempts)
            review_id, context = row
            assert context['organization_id'] == str(org)
            assert conn.execute(
                "SELECT count(*) FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchone() == (1,)
            responder = uuid4() if action == 'foreign_responder' else reviewer
            decision = (
                None
                if action == 'correction'
                else ('reject' if action == 'reject' else 'approve')
            )
            corrected = {'field': 'new'} if action == 'correction' else None
            options = ['urgent'] if action == 'choice' else []
            response = {'selected_options': options}
            if decision:
                response['decision'] = (
                    'reject' if action == 'changed_summary' else decision
                )
            if corrected:
                response['corrected_data'] = corrected
                assert context['original']['field'] == 'old'
            async with await psycopg.AsyncConnection.connect(dsn) as studio:
                if action == 'revoked':
                    await studio.execute(
                        "UPDATE marie_studio.organization_membership SET status='disabled' WHERE user_id=%s",
                        (reviewer,),
                    )
                if action == 'stale':
                    await studio.execute(
                        "UPDATE marie_scheduler.job SET run_lease_expires_at=now() WHERE id=%s",
                        (args['job_id'],),
                    )
                await studio.execute(
                    "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision,corrected_data,selected_options) VALUES(%s,%s,%s,%s,%s)",
                    (
                        review_id,
                        responder,
                        decision,
                        Jsonb(corrected) if corrected else None,
                        options,
                    ),
                )
                await studio.execute(
                    "UPDATE marie_studio.hitl_request SET status='completed',responded_by=%s,response_data=%s,responded_at=now() WHERE id=%s",
                    (responder, Jsonb(response), review_id),
                )
            results = await asyncio.gather(*attempts, return_exceptions=True)
            if action in ('approve', 'correction', 'choice'):
                assert results[0] == results[1]
                output = results[0]['job_output']
                assert output['review_id'] == str(review_id)
                if corrected:
                    assert output['corrected_data'] == {'field': 'new', 'unchanged': 1}
                else:
                    assert output['decision'] == 'approve'
                if action == 'choice':
                    assert output['selected_options'] == ['urgent']
                assert await route(DocList[TextDoc](), parameters=args) == results[0]
            else:
                assert all(
                    isinstance(x, (PermissionError, ValueError, RuntimeError))
                    for x in results
                ), results
        finally:
            for task in attempts:
                task.cancel()
            await asyncio.gather(*attempts, return_exceptions=True)
            await executor.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        "scope",
        "organization",
        "unknown_organization",
        "dag",
        "assignee",
        "node",
        "route",
        "owner",
    ],
)
async def test_no_request_created_from_untrusted_dispatch_data(review_db, invalid):
    dsn, org = review_db
    reviewer = uuid4()
    definition = HitlApprovalQueryDefinition(
        title='Review', assigned_to={'user_ids': [str(reviewer)]}
    )
    executor = HitlApprovalExecutor(
        db_config=worker_database(dsn),
        max_poll_attempts=1,
    )
    with psycopg.connect(dsn, autocommit=True) as conn:
        try:
            conn.execute(
                "INSERT INTO marie_studio.organization_membership VALUES (%s,%s,'member','active')",
                (uuid4() if invalid == 'assignee' else org, reviewer),
            )
            args = schedule(conn, org, definition)
            # Application parameters cannot replace server admission or planner policy.
            args['hitl_scope'] = {'organization_id': str(org)}
            args['payload']['op_params']['hitl']['auto_approve'] = {
                'enabled': True,
                'confidence_threshold': 0,
            }
            if invalid == 'scope':
                conn.execute(
                    "UPDATE marie_scheduler.job SET data=data-'hitl_scope' WHERE id=%s",
                    (args['job_id'],),
                )
            elif invalid in ('organization', 'unknown_organization'):
                # The reviewer belongs to the dispatching organization, not the job's.
                other = (
                    foreign_organization(conn) if invalid == 'organization' else uuid4()
                )
                conn.execute(
                    "UPDATE marie_scheduler.job SET data=jsonb_set(data,'{hitl_scope,organization_id}',to_jsonb(%s::text)) WHERE id=%s",
                    (str(other), args['job_id']),
                )
            elif invalid == 'route':
                conn.execute(
                    "UPDATE marie_scheduler.job SET data=jsonb_set(data,'{metadata,on}',to_jsonb('hitl_router_executor://hitl/router'::text)) WHERE id=%s",
                    (args['job_id'],),
                )
            elif invalid == 'owner':
                args['run_owner'] = 'foreign'
            elif invalid == 'dag':
                args['dag_id'] = str(uuid4())
            elif invalid == 'node':
                args['node_task_id'] = str(uuid4())
            with pytest.raises(PermissionError):
                await executor.approval(DocList[TextDoc](), parameters=args)
            assert not conn.execute(
                "SELECT id FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchone()
        finally:
            await executor.aclose()


@pytest.mark.asyncio
async def test_retry_inherits_studio_review_and_deadline(review_db):
    dsn, org = review_db
    reviewer = uuid4()
    definition = HitlApprovalQueryDefinition(
        title='Review', assigned_to={'user_ids': [str(reviewer)]}
    )
    executor = HitlApprovalExecutor(
        db_config=worker_database(dsn),
        max_poll_attempts=1,
    )
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'admin','active')",
            (org, reviewer),
        )
        args = schedule(conn, org, definition)
        try:
            with pytest.raises(TimeoutError, match='pending'):
                await executor.approval(DocList[TextDoc](), parameters=args)
            review, deadline = conn.execute(
                "SELECT id,timeout_at FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchone()
            next_attempt = uuid4()
            with conn.transaction():
                conn.execute(
                    "UPDATE marie_scheduler.job_attempt SET recovery_at=now() WHERE run_attempt_id=%s",
                    (args['run_attempt_id'],),
                )
                conn.execute(
                    "UPDATE marie_scheduler.job SET run_attempt_id=%s WHERE id=%s",
                    (next_attempt, args['job_id']),
                )
                conn.execute(
                    """INSERT INTO marie_scheduler.job_attempt(run_attempt_id,job_id,job_name,dag_id,run_owner,scheduler_lease_owner,executor)
                             VALUES (%s,%s,'checks',%s,'owner','owner','hitl_approval_executor')""",
                    (next_attempt, args['job_id'], args['dag_id']),
                )
            with pytest.raises(PermissionError):
                await executor.approval(DocList[TextDoc](), parameters=args)
            args['run_attempt_id'] = str(next_attempt)
            with pytest.raises(TimeoutError, match='pending'):
                await executor.approval(DocList[TextDoc](), parameters=args)
            assert conn.execute(
                "SELECT id,timeout_at FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchall() == [(review, deadline)]
            conn.execute(
                "UPDATE marie_studio.hitl_request SET timeout_at=now() WHERE id=%s",
                (review,),
            )
            with pytest.raises(TimeoutError, match='expired'):
                await executor.approval(DocList[TextDoc](), parameters=args)
            assert conn.execute(
                "SELECT status FROM marie_studio.hitl_request WHERE id=%s", (review,)
            ).fetchone() == ('timeout',)
        finally:
            await executor.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'kind', ['approval', 'correction', 'foreign_scope', 'unrelated', 'changed']
)
async def test_review_projects_only_declared_input_from_completed_scoped_parent(
    review_db, kind
):
    dsn, org = review_db
    db_config = worker_database(dsn)
    reviewer = uuid4()
    common = dict(
        title='Verify proposal',
        assigned_to={'user_ids': [str(reviewer)]},
        input_source='$.execution_results.*.proposal',
    )
    definition = HitlApprovalQueryDefinition(**common)
    worker = HitlApprovalExecutor(db_config=db_config, max_poll_attempts=1)
    route = worker.approval
    if kind == 'correction':
        definition = HitlCorrectionQueryDefinition(correction_type='text', **common)
        worker = HitlCorrectionExecutor(db_config=db_config, max_poll_attempts=1)
        route = worker.correction
    with psycopg.connect(dsn, autocommit=True) as conn:
        try:
            conn.execute(
                "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'member','active')",
                (org, reviewer),
            )
            args = schedule(conn, org, definition)
            parent = uuid4()
            scope = {
                'organization_id': str(
                    foreign_organization(conn) if kind == 'foreign_scope' else org
                )
            }
            conn.execute(
                """INSERT INTO marie_scheduler.job(id,name,dag_id,state,data,output)
                       VALUES(%s,'checks',%s,'completed',%s,%s)""",
                (
                    parent,
                    args['dag_id'],
                    Jsonb({'hitl_scope': scope}),
                    Jsonb({'proposal': {'city': 'Austin'}, 'private': 'omit'}),
                ),
            )
            conn.execute(
                "UPDATE marie_scheduler.job SET dependencies=%s WHERE id=%s",
                (
                    Jsonb([str(uuid4() if kind == 'unrelated' else parent)]),
                    args['job_id'],
                ),
            )
            if kind in ('foreign_scope', 'unrelated'):
                with pytest.raises(ValueError, match='projection'):
                    await route(DocList[TextDoc](), parameters=args)
                assert not conn.execute(
                    "SELECT id FROM marie_studio.hitl_request WHERE job_id=%s",
                    (args['job_id'],),
                ).fetchone()
                return
            with pytest.raises(TimeoutError, match='pending'):
                await route(DocList[TextDoc](), parameters=args)
            context, policy = conn.execute(
                "SELECT context_data,request_payload FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchone()
            assert (context['original'] if kind == 'correction' else context['input'])[
                'city'
            ] == 'Austin'
            assert 'private' not in str((context, policy))
            if kind == 'changed':
                conn.execute(
                    "UPDATE marie_scheduler.job SET output=%s WHERE id=%s",
                    (Jsonb({'proposal': {'city': 'Denver'}}), parent),
                )
                with pytest.raises(PermissionError, match='conflicts'):
                    await route(DocList[TextDoc](), parameters=args)
        finally:
            await worker.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'terminal',
    [
        'cancelled',
        'failed',
        'expired',
        'skipped',
        'deleted',
        'reset',
        'legacy-reset',
        'approved-reset',
    ],
)
async def test_operator_lifecycle_is_scoped_to_ordinary_review_generation(
    review_db, terminal
):
    dsn, org = review_db
    worker = HitlApprovalExecutor(
        db_config=worker_database(dsn),
        max_poll_attempts=1,
    )
    reviewer = uuid4()
    definition = HitlApprovalQueryDefinition(
        title='Review', assigned_to={'user_ids': [str(reviewer)]}
    )
    with psycopg.connect(dsn, autocommit=True) as conn:
        try:
            conn.execute(
                "INSERT INTO marie_studio.organization_membership VALUES(%s,%s,'member','active')",
                (org, reviewer),
            )
            args = schedule(conn, org, definition)
            with pytest.raises(TimeoutError, match='pending'):
                await worker.approval(DocList[TextDoc](), parameters=args)
            (old,) = conn.execute(
                "SELECT id FROM marie_studio.hitl_request WHERE job_id=%s",
                (args['job_id'],),
            ).fetchone()
            event = uuid4()
            conn.execute(
                """INSERT INTO marie_studio.hitl_request(id,job_id,dag_id,node_task_id,request_type,status,context_data,request_payload)
                VALUES(%s,%s,%s,%s,'approval','pending',%s,'{}')""",
                (
                    event,
                    args['job_id'],
                    args['dag_id'],
                    args['node_task_id'],
                    Jsonb({'delivery_id': str(event)}),
                ),
            )
            if terminal == 'approved-reset':
                conn.execute(
                    "INSERT INTO marie_studio.hitl_response(request_id,user_id,decision) VALUES(%s,%s,'approve')",
                    (old, reviewer),
                )
                conn.execute(
                    """UPDATE marie_studio.hitl_request SET status='completed',responded_by=%s,response_data='{"decision":"approve","selected_options":[]}',responded_at=now()
                              WHERE id=%s""",
                    (reviewer, old),
                )
                output = await worker.approval(DocList[TextDoc](), parameters=args)
                assert output['job_output']['review_id'] == str(old)
                conn.execute(
                    "UPDATE marie_scheduler.job SET state='completed' WHERE id=%s",
                    (args['job_id'],),
                )
            if terminal == 'deleted':
                conn.execute(
                    "DELETE FROM marie_scheduler.job WHERE id=%s", (args['job_id'],)
                )
            elif terminal in ('reset', 'approved-reset'):
                conn.execute("SELECT marie_scheduler.reset_job(%s)", (args['job_id'],))
            elif terminal == 'legacy-reset':
                conn.execute(
                    "UPDATE marie_scheduler.job SET state='created' WHERE id=%s",
                    (args['job_id'],),
                )
            else:
                conn.execute(
                    "UPDATE marie_scheduler.job SET state=%s WHERE id=%s",
                    (terminal, args['job_id']),
                )
            assert conn.execute(
                "SELECT status FROM marie_studio.hitl_request WHERE id=%s", (old,)
            ).fetchone() == (
                ('completed' if terminal == 'approved-reset' else 'cancelled'),
            )
            assert conn.execute(
                "SELECT status FROM marie_studio.hitl_request WHERE id=%s", (event,)
            ).fetchone() == ('pending',)
            if terminal in ('reset', 'legacy-reset', 'approved-reset'):
                new_attempt = uuid4()
                conn.execute(
                    "UPDATE marie_scheduler.job SET state='active',run_owner='owner',run_attempt_id=%s,run_lease_expires_at=now()+interval '1 minute' WHERE id=%s",
                    (new_attempt, args['job_id']),
                )
                conn.execute(
                    """INSERT INTO marie_scheduler.job_attempt(run_attempt_id,job_id,job_name,dag_id,run_owner,scheduler_lease_owner,executor)
                            VALUES(%s,%s,'checks',%s,'owner','owner','hitl_approval_executor')""",
                    (new_attempt, args['job_id'], args['dag_id']),
                )
                args['run_attempt_id'] = str(new_attempt)
                with pytest.raises(TimeoutError, match='pending'):
                    await worker.approval(DocList[TextDoc](), parameters=args)
                (new,) = conn.execute(
                    "SELECT id FROM marie_studio.hitl_request WHERE job_id=%s AND id NOT IN(%s,%s)",
                    (args['job_id'], old, event),
                ).fetchone()
                assert new != old
                if terminal == 'approved-reset':
                    assert conn.execute(
                        "SELECT decision FROM marie_studio.hitl_response WHERE request_id=%s",
                        (old,),
                    ).fetchall() == [('approve',)]
        finally:
            await worker.aclose()
