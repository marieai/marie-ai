"""Run the registered producer, Studio decision and embedded publication action."""

import asyncio
import os
import shutil
import subprocess
from uuid import UUID, uuid4

import pytest
from docarray import DocList
from psycopg.types.json import Jsonb

pytest.importorskip('marie_workflow_examples')

from marie_workflow_examples.invoice import (
    planner,  # noqa: F401 – publish the configured definition
)
from marie_workflow_examples.invoice.build_plugin import build
from marie_workflow_examples.invoice.executor import InvoiceProposalExecutor
from marie_workflow_examples.invoice.registrations import manifest

from marie.api import AssetKeyDoc
from marie.events.publish import emit
from marie.events.routing import EventRouter
from marie.events.targets import TargetRejected
from marie.events.webhook_sources import provision_source
from marie.executor.agent import AgentExecutor
from marie.job.common import JobInfo, JobStatus
from marie.job.gateway_job_distributor import GatewayJobDistributor
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from tests.events.conftest import ORG
from tests.events.conftest import event_database as event_database
from tests.events.runtime_identity import INSERT_REVIEW_VOTE, SEED_MEMBER
from tests.events.test_targets_postgres import runtime as runtime
from tests.integration.plugins.test_agent_executor_embedded import (
    DAEMON_DIR,
    _daemon_address,
)


@pytest.fixture
def publication_executor(tmp_path, monkeypatch):
    pytest.importorskip('marie_plugins.runtime')
    if shutil.which('uv') is None or shutil.which('go') is None:
        pytest.skip('The embedded plugin daemon needs Go and uv')
    binary = os.getenv('MARIE_TEST_PLUGIN_DAEMON_BIN')
    if not binary:
        binary = str(tmp_path / 'marie-plugin-daemon')
        subprocess.run(
            ['go', 'build', '-o', binary, './cmd/server'], cwd=DAEMON_DIR, check=True
        )
    monkeypatch.delenv('MARIE_PLUGIN_DAEMON_URL', raising=False)
    monkeypatch.setenv('MARIE_PLUGIN_DAEMON_BIN', binary)
    monkeypatch.setenv('MARIE_PLUGIN_STORAGE_ROOT', str(tmp_path / 'storage'))
    archive = tmp_path / 'invoice-note-v1.zip'
    build(archive)
    with AgentExecutor(
        enable_conversation_store=False,
        plugin_daemon_addr=_daemon_address(),
        plugins=[
            {
                'package': 'marie/invoice-note',
                'path': str(archive),
                'actions': ['publish'],
            }
        ],
        agent_routes={
            'invoice-note@v1': {'package': 'marie/invoice-note', 'action': 'publish'}
        },
    ) as executor:
        yield executor


async def execute_job(pool, job, dag, executor):
    row = await pool.fetchrow(
        'SELECT data FROM marie_scheduler.job WHERE id=%s AND dag_id=%s', job, dag
    )
    (data,) = row
    attempt = uuid4()
    await pool.execute(
        "UPDATE marie_scheduler.job SET state='active',run_owner='fixture',run_attempt_id=%s WHERE id=%s",
        attempt,
        job,
    )
    metadata = {
        **data,
        'dag_id': str(dag),
        'node_task_id': str(job),
        'run_attempt_id': str(attempt),
    }
    endpoint = data['metadata']['on']
    deployment, route = endpoint.split('://')
    distributor = GatewayJobDistributor(
        deployment_nodes={deployment: [{'endpoint': '/' + route}]}
    )
    _, route = distributor._resolve_endpoint(str(job), endpoint)
    parameters, doc = await distributor._build_payload(
        str(job),
        JobInfo(status=JobStatus.PENDING, entrypoint=endpoint, metadata=metadata),
    )

    async def completion(result, error):
        if error:
            raise error

    result = await executor.__acall__(
        route,
        docs=DocList[AssetKeyDoc]([doc] if doc else []),
        parameters=parameters,
        tracing_context=None,
        completion_callback=completion,
    )
    return attempt, WorkerRequestHandler._job_output(result)


async def finish(repository, job, dag, attempt, output):
    accepted, _ = await repository.transition_job_attempt_terminal(
        job_id=str(job),
        queue_name='checks',
        dag_id=str(dag),
        run_owner='fixture',
        run_attempt_id=str(attempt),
        scheduler_lease_owner='fixture',
        gateway_instance_id=None,
        terminal_status='SUCCEEDED',
        source='executor',
        output_metadata=output,
    )
    return accepted


async def match_pending_events(router: EventRouter) -> None:
    # Job lifecycle and workflow events can occupy different matcher shards.
    async with asyncio.timeout(5):
        while await router.match_pending():
            pass


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_invoice_requires_final_approval_of_the_producing_revision(
    runtime, publication_executor
):
    scheduler, pool, dispatch, _ = runtime
    member = uuid4()
    registrations = manifest(ORG, member, 'checks', 'test')
    router = EventRouter(pool, dispatch)
    owner = {'organization_id': str(ORG)}
    await pool.execute(
        SEED_MEMBER,
        ORG,
        member,
        'member',
    )
    for name, spec in registrations['targets'].items():
        await dispatch.provision(name, spec, organization_id=ORG)
    async with pool.acquire() as conn:
        await provision_source(
            conn,
            'invoice-proposed',
            'workflow',
            registrations['source'],
            organization_id=ORG,
        )
        await provision_source(
            conn,
            'invoice-published',
            'workflow',
            registrations['publication_source'],
            organization_id=ORG,
        )
    rule_ids = {}
    for rule in registrations['rules']:
        saved = await router.save_rule(ORG, rule)
        rule_ids[rule['name']] = saved['id']
    count_publications = "SELECT count(*) FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-publish'"

    for revision, decision in enumerate(('reject', 'approve'), start=1):
        invoice = {
            'document_id': 'doc-17',
            'document_revision': revision,
            'currency': 'USD',
            'invoice_number': 'INV-17',
            'total_minor_units': 11925,
        }
        async with pool.acquire() as conn:
            await emit(
                conn,
                organization_id=ORG,
                source=registrations['publisher']['source'],
                type='example.invoice.submitted.v1',
                id=str(uuid4()),
                data=invoice,
            )
        await match_pending_events(router)
        row = await router.claim()
        await router.deliver(row)
        job, dag = await pool.fetchrow(
            "SELECT id,dag_id FROM marie_scheduler.job WHERE data->>'event_binding'='invoice-producer' AND data#>>'{run_config,document_revision}'=%s",
            str(revision),
        )
        with InvoiceProposalExecutor() as producer:
            attempt, proposed = await execute_job(pool, job, dag, producer)
        assert proposed['note'] == 'Invoice INV-17 totals USD 119.25.'
        assert await finish(scheduler.repository, job, dag, attempt, proposed)
        assert not await finish(scheduler.repository, job, dag, attempt, proposed)
        await match_pending_events(router)
        row = await router.claim()
        await router.deliver(row)
        review = UUID(str(row['id']))
        (snapshot,) = await pool.fetchrow(
            'SELECT request_payload FROM marie_runtime.hitl_request WHERE id=%s', review
        )
        assert snapshot == {**proposed, 'dag_id': str(dag), 'job_id': str(job)}
        assert await pool.fetchval(count_publications) == 0
        assert await router.claim() is None
        await pool.execute(
            "UPDATE marie_runtime.hitl_request SET status='in_review',response_data=%s,responded_by=%s WHERE id=%s",
            Jsonb({'decision': decision}),
            member,
            review,
        )
        await pool.execute(
            INSERT_REVIEW_VOTE,
            review,
            member,
            decision,
        )
        await pool.execute(
            "UPDATE marie_runtime.hitl_request SET status='completed' WHERE id=%s",
            review,
        )
        await match_pending_events(router)
        approved = None
        while row := await router.claim():
            if row['target']['binding'] == 'invoice-results':
                await router.deliver(row)
            else:
                assert (
                    row['target']['binding'] == 'invoice-publish' and approved is None
                )
                approved = row
        assert 'invoice-results' in rule_ids
        results = await router.deliveries(ORG, rule_ids['invoice-results'])
        [completion] = [item for item in results if item['event']['id'] == str(review)]
        assert completion['status'] == 'succeeded'
        assert completion['event']['type'] == 'ai.marie.review.completed.v1'
        assert completion['event']['source'] == f'urn:marie:review:{ORG}'
        assert completion['event']['data'] == {
            'review_id': str(review),
            'binding': 'invoice-review',
            'document_id': 'doc-17',
            'document_revision': revision,
            'decision': decision,
        }
        if decision == 'reject':
            assert approved is None and await pool.fetchval(count_publications) == 0
            assert len(results) == 1
            continue

        assert approved is not None
        with pytest.raises(TargetRejected, match='Final approval'):
            await dispatch(
                approved['id'],
                approved['target'],
                approved['event'],
                {**approved['input'], 'document_revision': revision - 1},
                **owner,
            )
        receipt = await dispatch(
            approved['id'],
            approved['target'],
            approved['event'],
            approved['input'],
            **owner,
        )
        await router.deliver(
            approved
        )  # retry after admission but before delivery acknowledgement
        assert await pool.fetchval(count_publications) == 1
        publish_dag = UUID(receipt['execution_id'])
        publish_job, args = await pool.fetchrow(
            "SELECT id,data#>'{metadata,op_params}' FROM marie_scheduler.job WHERE dag_id=%s",
            publish_dag,
        )
        assert args['idempotency_key'] == str(approved['id'])
        assert args['input'] == snapshot
        attempt, published = await execute_job(
            pool, publish_job, publish_dag, publication_executor
        )
        retry, same = await execute_job(
            pool, publish_job, publish_dag, publication_executor
        )
        assert published == same
        assert (
            published['source_job_id'] == str(job)
            and published['proposal_sha256'] == proposed['proposal_sha256']
        )
        assert published['note'] == proposed['note']
        assert not await finish(
            scheduler.repository, publish_job, publish_dag, attempt, published
        )
        await match_pending_events(router)
        assert await router.claim() is None
        assert await finish(scheduler.repository, publish_job, publish_dag, retry, same)
        assert not await finish(
            scheduler.repository, publish_job, publish_dag, retry, same
        )
        assert (
            await pool.fetchval(
                'SELECT output->>\'publication_id\' FROM marie_scheduler.job WHERE id=%s',
                publish_job,
            )
            == same['publication_id']
        )
        await match_pending_events(router)
        result = await router.claim()
        assert result and result['target']['binding'] == 'invoice-results'
        await router.deliver(result)
        assert await router.claim() is None
        results = await router.deliveries(ORG, rule_ids['invoice-results'])
        assert len(results) == 3
        [publication] = [
            item
            for item in results
            if item['event']['type'] == 'example.invoice.published.v1'
        ]
        assert publication['status'] == 'succeeded'
        event = publication['event']
        assert event['source'] == f'urn:example:invoice:{ORG}:published'
        assert event['causationid'] == str(review)
        assert event['causationsource'] == completion['event']['source']
        assert event['correlationid'] == completion['event']['correlationid']
        assert event['producerjobid'] == str(publish_job)
        assert event['producerdagid'] == str(publish_dag)
        assert event['data'] == published
