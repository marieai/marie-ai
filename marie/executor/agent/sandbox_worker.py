"""Admission for a single isolated Marie executor replica."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from contextlib import AsyncExitStack
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from deploy.marie_sandbox.protocol import application_result, bounded_text
from marie.executor.agent.agent_turn import AgentTurn
from marie.executor.agent.sandbox_allocation import APPLICATION, Busy, digest, snapshot
from marie.executor.agent.sandbox_contracts import (
    AttemptDeployment,
    ClaimInput,
    resolve_binding,
)
from marie.executor.agent.sandbox_provider import Allocation, Provider
from marie.executor.agent.sandbox_recovery import Lifecycle
from marie.logging_core.mdc import MDC
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

_LOG = logging.getLogger(__name__)
_CURRENT: ContextVar[tuple[Allocation, AgentTurn | None]] = ContextVar('marie_attempt')


def configured_provider(config: AttemptDeployment) -> Provider:
    """Construct the provider selected by uses.with.sandbox."""
    if config.runtime.provider == 'self_hosted':
        from marie.executor.agent.sandbox_firecracker import FirecrackerProvider

        return FirecrackerProvider()
    if config.runtime.provider == 'agentcore':
        from marie.executor.agent.sandbox_agentcore import AgentCoreProvider

        return AgentCoreProvider(config)
    from marie.executor.agent.sandbox_gce import GCEProvider

    return GCEProvider.from_directory(config, Path('/etc/marie/sandbox/gce'))


class AttemptWorker:
    def __init__(self, config: AttemptDeployment, contract: str):
        if any(b.contract != contract for b in config.bindings):
            raise ValueError('Wrong sandbox contract for executor')
        self.config = config
        self.incarnation = uuid4()
        self.host_id = (
            os.environ['MARIE_FIRECRACKER_NODE']
            if config.runtime.provider == 'self_hosted'
            else socket.gethostname()
        )
        self._owned_pool = AsyncPostgresConnectionPool()
        self.lifecycle = Lifecycle(self._owned_pool, config.schema_name)
        self.provider = configured_provider(config)
        self.permit = asyncio.Lock()
        self._recovery: asyncio.Task | None = None
        self._connect_lock = asyncio.Lock()

    @property
    def pool(self) -> AsyncPostgresConnectionPool:
        return self.lifecycle.pool

    async def _connect(self, handler: Any) -> None:
        async with self._connect_lock:
            if self.config.database_dsn_env:
                await self.pool.initialize_dsn(os.environ[self.config.database_dsn_env])
            else:
                self.lifecycle.pool = (
                    await handler._job_info_client.storage.connection_pool()
                )

    def start_recovery(self, handler: Any) -> None:
        """Recover abandoned cloud attempts even before this replica gets traffic."""
        if self.config.runtime.provider != 'self_hosted' and self._recovery is None:
            self._recovery = asyncio.create_task(self._recover(handler))

    async def _recover(self, handler: Any) -> None:
        while True:
            try:
                await self._connect(handler)
                await self.lifecycle.recover(cloud=self.config, provider=self.provider)
            except Exception as error:
                _LOG.warning(
                    'Worker recovery unavailable error=%s', type(error).__name__
                )
                await asyncio.sleep(2)

    async def aclose(self) -> None:
        if self._recovery is not None:
            self._recovery.cancel()
            await asyncio.gather(self._recovery, return_exceptions=True)
            self._recovery = None
        await self._owned_pool.close()

    async def execute(
        self, task: str, system_message: str, parameters: dict, *, submitted_task: str
    ) -> str | dict:
        """Run the deployment-selected workload after worker admission."""
        item, turn = _CURRENT.get((None, None))
        if (
            item is None
            or item.claim.claim_input.worker_incarnation != self.incarnation
        ):
            raise PermissionError('Scheduled sandbox admission required')
        workload = item.binding.target.selector
        c = item.claim.claim_input
        if (
            str(c.job_id) != parameters['job_id']
            or submitted_task != parameters['payload']['op_params']['task']
            or len(task.encode()) + (len(turn.session.encode()) if turn else 0)
            > item.binding.max_input_bytes
        ):
            raise ValueError('Mismatched sandbox task')
        op = parameters['payload']['op_params']
        if workload in ('default', 'invoice') and 'model' not in op:
            raise ValueError('Choose a model on the agent or in Studio AI Settings')
        request = dict(
            workload=workload,
            task=bounded_text(task),
            **({'model': op['model']} if 'model' in op else {}),
            system_message=bounded_text(system_message),
            **({'session': turn.session} if turn else {}),
        )
        if workload == 'invoice':
            from marie_workflow_examples.invoice.workload import run_invoice

            from marie.scheduler.suspension import SuspensionStore

            async def invoke(data: dict) -> dict:
                payload = json.dumps(
                    {**request, 'invoice': data}, ensure_ascii=False
                ).encode()
                if len(payload) > item.binding.max_input_bytes:
                    raise ValueError('Invoice input exceeds binding')
                result = await self.lifecycle.run_claimed(item, self.provider, payload)
                return application_result(
                    result, workload, item.binding.max_output_bytes
                )

            return await run_invoice(
                submitted_task,
                parameters,
                store=SuspensionStore(self.pool),
                input_root=self.config.invoice_input_root,
                profile_digest=item.binding.image_digest,
                invoke=invoke,
            )
        result = await self.lifecycle.run_claimed(
            item, self.provider, json.dumps(request, ensure_ascii=False).encode()
        )
        answer = application_result(result, workload, item.binding.max_output_bytes)
        return turn.accept(answer, task) if turn else answer

    async def _claim(
        self, handler: Any, params: dict, endpoint: str, headers: dict
    ) -> Allocation:
        if headers.get('marie-worker') != str(self.incarnation) or not headers.get(
            'marie-proof'
        ):
            raise PermissionError('Invalid sandbox target')
        job, attempt = UUID(params['job_id']), UUID(params['run_attempt_id'])
        route = f'{handler._deployment}://{endpoint.lstrip("/")}'
        payload = params['payload']
        if payload.get('on') != route or params.get('node_task_id', str(job)) != str(
            job
        ):
            raise PermissionError('Unexpected sandbox route')
        if payload.get('ref_type') == 'agent_turn' and route != APPLICATION:
            raise PermissionError('Agent turns require the scheduled agent endpoint')
        selector, identity = snapshot({'metadata': payload})
        valid = await asyncio.to_thread(
            handler._semaphore.validate_holder,
            handler._deployment,
            str(job),
            owner=str(job),
            run_attempt_id=str(attempt),
        )
        if not valid:
            raise PermissionError('Missing scheduler ticket')
        await self._connect(handler)
        if not await self.provider.available():
            raise Busy()
        async with self.pool.acquire() as tx, tx.transaction():
            org = await tx.fetchval(
                f"""SELECT j.organization_id FROM {self.lifecycle.s}.job j
               JOIN {self.lifecycle.s}.job_attempt a ON a.job_id=j.id WHERE j.id=%s
               AND a.run_attempt_id=%s AND a.metadata->'sandbox'->>'proof'=%s""",
                job,
                attempt,
                digest(headers['marie-proof']),
            )
            if org is None:
                raise PermissionError('Missing sandbox authority')
            binding = resolve_binding(self.config, route, selector, organization_id=org)
            c = ClaimInput(
                job_id=job,
                run_attempt_id=attempt,
                run_owner=params['run_owner'],
                organization_id=org,
                route=route,
                dispatch_epoch=int(headers['marie-epoch']),
                worker_incarnation=self.incarnation,
                host_id=self.host_id,
                input_digest=identity,
            )
            claim, row = await self.lifecycle.store.claim_and_record(tx, c, binding)
        return self.lifecycle.restore(row, claim)

    async def handle(self, handler: Any, requests: list, context: Any) -> Any:
        """Hold the process permit from preclaim to worker terminal handling."""
        if len(requests) != 1 or context is None:
            raise PermissionError('One scheduled sandbox dispatch required')
        request = requests[0]
        endpoint = request.header.exec_endpoint
        headers = dict(context.invocation_metadata())
        if not headers.get('marie-proof'):
            raise PermissionError('Sandbox requires a scheduler dispatch')
        if self.permit.locked():
            await context.send_initial_metadata(
                (('marie-admission', 'BUSY_UNCLAIMED'),)
            )
            return request
        async with self.permit, AsyncExitStack() as log_scope:
            params = dict(request.parameters)
            try:
                item = await self._claim(handler, params, endpoint, headers)
            except Busy:
                await context.send_initial_metadata(
                    (('marie-admission', 'BUSY_UNCLAIMED'),)
                )
                return request
            except (PermissionError, ValueError, KeyError):
                # The dispatcher must close the pending target before reporting rejection.
                await context.send_initial_metadata((('marie-admission', 'REFUSED'),))
                return request
            claim = item.claim
            job = params['job_id']
            log_scope.enter_context(MDC.request_scope(str(claim.claim_input.job_id)))
            expected = (params['run_owner'], params['run_attempt_id'])
            attributes = {'dag_id': params.get('dag_id')}
            turn = None
            committed = False
            terminal = False
            try:
                await handler._record_started_job(job, requests, params)
                await context.send_initial_metadata((('marie-admission', 'CLAIMED'),))
                handler._setup_req_doc_array_cls(requests, endpoint, is_response=False)
                docs = handler.get_docs_from_request(requests)
                if item.binding.route == APPLICATION:
                    if params['payload'].get('ref_type') == 'agent_turn':
                        turn = await AgentTurn.load(
                            self.pool,
                            claim,
                            UUID(params['payload']['ref_id']),
                        )
                    token = _CURRENT.set((item, turn))
                    try:
                        result = await handler._executor.execute_endpoint(docs, params)
                    finally:
                        _CURRENT.reset(token)
                    output = handler._job_output(result)
                    winner = {'on_complete': 'done'}
                    if output is not None:
                        winner.update(output)
                else:
                    result = await handler._executor.extract_attempt(item, docs, params)
                    winner = {'on_complete': 'done', 'input_ref': result['input_ref']}
                materialize = False
                suspended = isinstance(result, dict) and 'job_suspension' in result
                if not suspended:
                    async with self.pool.acquire() as tx, tx.transaction():
                        if not await self.lifecycle.store.commit_result(
                            tx, claim, winner
                        ):
                            raise PermissionError('Lost sandbox publication authority')
                        if turn is not None:
                            (answer,) = result
                            await turn.publish(
                                tx, answer.text, answer.tags.get('status', 'blocked')
                            )
                        if item.binding.route != APPLICATION and (
                            handler._executor.storage_enabled
                            or handler._executor.asset_tracking_enabled
                        ):
                            materialize = (
                                await self.lifecycle.store.reserve_materialization(
                                    tx, claim
                                )
                            )
                committed = True
                if item.binding.route != APPLICATION:
                    if materialize:
                        await self._materialize(
                            handler._executor, item, params, result, winner
                        )
                    from marie.api import value_from_payload_or_args

                    result['metadata'].pop('_stored_asset_uris', None)
                    if not value_from_payload_or_args(
                        params['payload'], 'return_ocr', default=False
                    ):
                        result['metadata'].pop('ocr', None)
                await handler._record_successful_job(
                    job, requests, attributes, result, expected_attempt=expected
                )
                terminal = True
                handler._set_result(requests, result, docs)
                request.add_executor(handler.deployment_name)
                handler._setup_req_doc_array_cls(requests, endpoint, is_response=True)
                return request
            except Exception:
                if not committed:
                    await handler._record_failed_job(
                        job,
                        requests,
                        RuntimeError('Scheduled sandbox execution failed'),
                        attributes,
                        expected_attempt=expected,
                    )
                    terminal = True
                raise RuntimeError('Scheduled sandbox request failed') from None
            finally:
                if not terminal:
                    try:
                        handler._sem_untrack(job, expected_attempt=expected)
                    except Exception:
                        _LOG.error(
                            'Reconcile ticket attempt=%s', claim.handle.attempt_id
                        )
                try:
                    await self.lifecycle.cleanup(
                        claim.handle.attempt_id, worker=claim, provider=self.provider
                    )
                except Exception:
                    _LOG.warning(
                        'Pending sandbox cleanup attempt=%s', claim.handle.attempt_id
                    )

    async def _materialize(
        self, executor: Any, item: Allocation, params: dict, result: dict, winner: dict
    ) -> None:
        identity = digest(winner)
        c = item.claim.claim_input
        try:
            ref = result['input_ref']
            pending = await asyncio.to_thread(
                executor.persist,
                generation=identity,
                ref_id=ref['ref_id'],
                ref_type=ref['ref_type'],
                results=dict(result['metadata']),
                job_id=str(c.job_id),
                dag_id=params.get('dag_id'),
                node_task_id=str(c.job_id),
                partition_key=params.get('partition_key'),
            )
            if pending is not None:
                await pending
            await self.pool.execute(
                f"""UPDATE {self.lifecycle.s}.job
                SET sandbox=jsonb_set(sandbox,'{{materialization}}','"confirmed"')
                WHERE id=%s AND sandbox->>'published'=%s""",
                c.job_id,
                str(c.run_attempt_id),
            )
        except Exception:
            _LOG.error('Reconcile sandbox materialization attempt=%s', c.run_attempt_id)
