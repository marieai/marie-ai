"""Submit and execute invoices in a dedicated Marie scheduler store."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import boto3
import httpx
from docarray import DocList

from marie.api import AssetKeyDoc
from marie.executor.agent import AgentExecutor
from marie.executor.agent.invoice_checkpoint import ReviewCheckpoint
from marie.executor.agent.invoice_inputs import InvoiceInputs
from marie.executor.agent.invoice_runtime import InvoiceRuntime
from marie.query_planner.base import PlannerInfo
from marie.query_planner.invoice_review_planner import (
    CONSUMER_ROUTE,
    QUEUE,
    REVIEW_ROUTE,
    invoice_review_plan,
)
from marie.scheduler.repository.agent_reviews import (
    AgentReviewRepository,
    ReviewConflict,
    ReviewNotFound,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


@asynccontextmanager
async def input_maintenance_lock(
    repo: AgentReviewRepository, inputs: InvoiceInputs, *, exclusive: bool
) -> AsyncIterator[None]:
    """Prevent a sweep from deleting an uploaded version before its job commits."""
    if await repo.storage_namespace() != inputs.namespace:
        raise ValueError('Input namespace does not belong to this scheduler')
    lock = 'pg_try_advisory_lock' if exclusive else 'pg_try_advisory_lock_shared'
    unlock = 'pg_advisory_unlock' if exclusive else 'pg_advisory_unlock_shared'
    key = f'marie-invoice/{inputs.namespace}/{inputs.tenant}'
    async with repo.pool.acquire() as conn:
        async with conn.transaction():
            acquired = await conn.fetchval(
                f'SELECT {lock}(hashtextextended(%s,0))', key
            )
        if not acquired:
            raise ReviewConflict('Concurrent invoice input maintenance')
        try:
            yield
        finally:
            async with conn.transaction():
                await conn.fetchval(f'SELECT {unlock}(hashtextextended(%s,0))', key)


async def collect_inputs(
    repo: AgentReviewRepository, inputs: InvoiceInputs, cutoff: datetime
) -> int:
    """Delete only expired, unreferenced object versions in this store and tenant."""
    removed = 0
    async with input_maintenance_lock(repo, inputs, exclusive=True):
        paginator = inputs.client.get_paginator('list_object_versions')
        pages = iter(paginator.paginate(Bucket=inputs.bucket, Prefix=inputs.prefix))
        while (page := await asyncio.to_thread(next, pages, None)) is not None:
            for obj in page.get('Versions', []):
                filename = obj['Key'].removeprefix(inputs.prefix)
                if obj['LastModified'] >= cutoff or not re.fullmatch(
                    r'[a-f0-9]{64}\.pdf', filename
                ):
                    continue
                if not await repo.referenced_input(
                    inputs.tenant, obj['VersionId'], filename[:-4]
                ):
                    await asyncio.to_thread(
                        inputs.client.delete_object,
                        Bucket=inputs.bucket,
                        Key=obj['Key'],
                        VersionId=obj['VersionId'],
                    )
                    removed += 1
    return removed


async def submit(
    repo: AgentReviewRepository,
    inputs: InvoiceInputs,
    path: Path,
    document_id: str,
    profile: str,
    queue: str = QUEUE,
) -> dict:
    """Bind a trusted operator's local source to a versioned invoice and two DAG jobs."""
    dag_id = str(uuid4())
    plan = invoice_review_plan(PlannerInfo(name=QUEUE, base_id=str(uuid4())))
    first, child = plan.nodes
    async with input_maintenance_lock(repo, inputs, exclusive=False):
        version, digest, size = await asyncio.to_thread(inputs.capture, path)
        return await repo.create_workflow(
            tenant_id=inputs.tenant,
            document_id=document_id,
            input_version=version,
            input_digest=digest,
            input_bytes=size,
            image_digest=profile,
            workflow_deadline=datetime.now(timezone.utc) + timedelta(hours=72),
            queue=queue,
            dag_id=dag_id,
            job_id=first.task_id,
            consumer_job_id=child.task_id,
            serialized_dag=plan.model_dump(mode='json'),
        )


async def poll_once(runtime: InvoiceRuntime, executor: AgentExecutor) -> list[dict]:
    """Reconcile due jobs and run eligible DAG nodes on this single-slot worker."""
    repo, queue, tenant = runtime.repo, runtime.queue, runtime.tenant
    for job in await repo.due_jobs(queue, 32, tenant_id=tenant):
        await repo.reconcile(job)

    async def dispatch(route: str, job: str) -> dict:
        async def propagate(result: object, error: Exception | None) -> None:
            if error is not None:
                raise error

        docs = await executor.__acall__(
            route,
            docs=DocList[AssetKeyDoc](),
            parameters={'job_id': str(job)},
            tracing_context=None,
            completion_callback=propagate,
        )
        return dict(docs[0].tags)

    # A worker can die after the supervisor reaped a VM but before storing the
    # acknowledgement. Recover only from the matching node's durable inventory.
    for record in await repo.pending_cleanup(runtime.node):
        client = runtime.runner(str(record['job_id']), str(record['attempt_id']))
        try:
            cleaned = await asyncio.to_thread(client.cleaned)
        except (OSError, RuntimeError, EOFError):
            # An unavailable supervisor cannot establish successful teardown.
            continue
        if cleaned:
            await repo.acknowledge_cleanup(str(record['attempt_id']), runtime.node)

    outcomes = []
    for row in await repo.pending_consumptions(queue, 32, tenant_id=tenant):
        try:
            outcomes.append(await dispatch(CONSUMER_ROUTE, row['consumer_job_id']))
        except (ReviewConflict, ReviewNotFound):
            continue
    for job in await repo.ready_jobs(
        queue,
        16,
        tenant_id=tenant,
        checkpoint_key_ids=runtime.codec.key_ids,
        image_digest=runtime.profile,
    ):
        try:
            outcomes.append(await dispatch(REVIEW_ROUTE, job))
            break
        except (ReviewConflict, ReviewNotFound):
            continue
    return outcomes


async def _inputs(repo: AgentReviewRepository, tenant: str) -> InvoiceInputs:
    return InvoiceInputs(
        boto3.client('s3'),
        os.environ['MARIE_INVOICE_BUCKET'],
        tenant,
        await repo.storage_namespace(),
    )


async def main(args: argparse.Namespace) -> None:
    from deploy.firecracker.profile import load_profile

    tenant = os.environ['MARIE_INVOICE_TENANT']
    pool = AsyncPostgresConnectionPool()
    await pool.initialize_dsn(os.environ['MARIE_INVOICE_DSN'])
    try:
        repo = AgentReviewRepository(
            pool,
            os.getenv('MARIE_INVOICE_SCHEMA', 'marie_scheduler'),
            max_grant_lag_seconds=int(
                os.getenv('MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS', '300')
            ),
        )
        if args.command in {'status', 'cancel'}:
            if args.command == 'cancel':
                await repo.cancel(str(args.job_id), tenant_id=tenant)
            print(
                json.dumps(
                    await repo.operator_status(str(args.job_id), tenant_id=tenant),
                    default=str,
                )
            )
            return
        inputs = await _inputs(repo, tenant)
        if args.command == 'gc-inputs':
            count = await collect_inputs(
                repo, inputs, datetime.now(timezone.utc) - timedelta(days=1)
            )
            print(json.dumps({'removed_versions': count}))
            return
        key = os.environ['MARIE_INVOICE_PROFILE']
        profile = load_profile(
            Path(os.environ['MARIE_INVOICE_PROFILE_DIR']),
            key,
            os.environ['MARIE_INVOICE_PROFILE_PUBLIC_KEY'],
            verify_assets=False,
        )
        if args.command == 'submit':
            ids = await submit(repo, inputs, args.pdf, args.document_id, key)
            print(json.dumps(ids))
            return
        from deploy.firecracker.supervisor import SupervisorClient

        endpoint = Path(os.environ['MARIE_INVOICE_SUPERVISOR'])

        def runner(job: str, attempt: str) -> SupervisorClient:
            return SupervisorClient(
                socket_path=endpoint, job_id=job, attempt_id=attempt, profile=key
            )

        headers = {}
        if token := os.getenv('MARIE_INVOICE_MODEL_TOKEN'):
            headers['Authorization'] = 'Bearer ' + token
        async with httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(300, connect=10, pool=5),
            trust_env=False,
        ) as client:
            worker = InvoiceRuntime(
                repository=repo,
                inputs=inputs,
                runner=runner,
                checkpoints=ReviewCheckpoint(
                    base64.b64decode(
                        os.environ['MARIE_INVOICE_CHECKPOINT_KEY'], validate=True
                    ),
                    previous_keys=[
                        base64.b64decode(value.strip(), validate=True)
                        for value in os.getenv(
                            'MARIE_INVOICE_PREVIOUS_CHECKPOINT_KEYS', ''
                        ).split(',')
                        if value.strip()
                    ],
                ),
                client=client,
                model_url=profile['model_url'],
                model=profile['model'],
                profile=key,
                node=os.environ['MARIE_INVOICE_NODE'],
                queue=QUEUE,
                tenant=tenant,
            )
            with AgentExecutor(
                invoice_runtime=worker, enable_conversation_store=False
            ) as executor:
                while True:
                    results = await poll_once(worker, executor)
                    for result in results:
                        logging.getLogger(__name__).info(
                            "Invoice transition %s",
                            result.get('state', result.get('disposition')),
                        )
                    if args.once:
                        return
                    if not results:
                        await asyncio.sleep(1)
    finally:
        await pool.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    admission = commands.add_parser(
        'submit', help='Admit a local PDF as the configured tenant operator'
    )
    admission.add_argument('document_id')
    admission.add_argument('pdf', type=Path)
    commands.add_parser(
        'gc-inputs', help='Collect unreferenced versions older than one day'
    )
    for action in ('status', 'cancel'):
        control = commands.add_parser(
            action, help=f'{action.capitalize()} an admitted invoice job'
        )
        control.add_argument('job_id', type=UUID)
    worker = commands.add_parser('work', help='Run the dedicated scheduler worker')
    worker.add_argument('--once', action='store_true')
    asyncio.run(main(parser.parse_args()))
