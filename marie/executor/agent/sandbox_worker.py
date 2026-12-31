"""Admission for a single isolated Marie executor replica."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import socket
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from time import time_ns
from typing import Any
from uuid import UUID, uuid4

from jsonschema import Draft202012Validator
from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
from opentelemetry.trace import StatusCode

from deploy.marie_sandbox.agent_package import package_root, read_manifest
from deploy.marie_sandbox.model_contract import valid_json_text
from deploy.marie_sandbox.protocol import (
    MAX_TEXT_BYTES,
    application_result,
    bounded_text,
    decode_json,
)
from deploy.marie_sandbox.tool_contract import (
    BOARD_IDS,
    BOX_TOOLS,
    SESSION_TOOLS,
    WEB_TOOLS,
    ToolChannel,
    WorkspaceExchange,
    effective_tool_ids,
    tool_id,
)
from deploy.marie_sandbox.workload_contract import contract_for
from marie.executor.agent.agent_turn import AgentTurn
from marie.executor.agent.repository_activity import ToolActivity, invocation_span
from marie.executor.agent.repository_board import (
    board_context,
    board_grants,
    board_id,
    board_prompt,
    call_board,
)
from marie.executor.agent.repository_progress import (
    current_run,
    record_content,
    track_run,
)
from marie.executor.agent.repository_review import ReviewPending, ToolReview
from marie.executor.agent.repository_specialists import SpecialistRun
from marie.executor.agent.repository_tools import (
    call_mcp_tool,
    call_repository_tool,
    tool_descriptors,
    validate_repository_tool_arguments,
)
from marie.executor.agent.sandbox_allocation import APPLICATION, Busy, digest, snapshot
from marie.executor.agent.sandbox_contracts import (
    AttemptDeployment,
    ClaimInput,
    resolve_binding,
)
from marie.executor.agent.sandbox_provider import Allocation, Provider
from marie.executor.agent.sandbox_recovery import Lifecycle
from marie.executor.agent.skill_resources import resource_loader
from marie.executor.agent.skill_router import select_skill
from marie.logging_core.mdc import MDC
from marie.scheduler.repository_agents import authorized_package, current_tool_binding
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool

_LOG = logging.getLogger(__name__)
_CURRENT: ContextVar[tuple[Allocation, AgentTurn | None, dict | None, bool]] = (
    ContextVar('marie_attempt')
)


def _result_number(token: str) -> float:
    value = float(token)
    try:
        if math.isfinite(value) and Decimal(str(value)) == Decimal(token):
            return value
    except InvalidOperation:
        pass
    raise ValueError('Agent reply contains an unrepresentable JSON number')


def _result_integer(token: str) -> int:
    value = int(token)
    # Protobuf Struct transports every numeric field as a double.
    if float(token) != value:
        raise ValueError('Agent reply contains an unrepresentable JSON integer')
    return value


def _valid_json_strings(value: object) -> bool:
    if isinstance(value, str):
        return valid_json_text(value)
    if isinstance(value, list):
        return all(_valid_json_strings(entry) for entry in value)
    if isinstance(value, dict):
        return all(_valid_json_strings(entry) for entry in value.values())
    return True


def _structured_answer(schema: dict, text: str) -> dict:
    """Validate the exact model or guardrail text against its pinned, reference-free schema."""
    value = decode_json(
        bounded_text(text).encode(),
        MAX_TEXT_BYTES,
        parse_float=_result_number,
        parse_int=_result_integer,
    )
    if not isinstance(value, dict) or not Draft202012Validator(schema).is_valid(value):
        raise ValueError('Agent reply does not match the admitted output schema')
    if not _valid_json_strings(value):
        raise ValueError('Agent reply contains text that cannot be stored as JSON')
    return value


def _publishable_answer(
    result: Any, schema: dict, turn: AgentTurn | None
) -> dict | None:
    (answer,) = result
    if answer.tags.get('status') == 'completed':
        # Guardrail transformations apply to both the text and the downstream object.
        return {
            'text': answer.text,
            'structured': _structured_answer(schema, answer.text),
        }
    if turn is None:
        raise ValueError('Guardrails withheld the required structured result')
    # The transcript can retain a guardrail notice without a model result.
    return None


def configured_provider(
    config: AttemptDeployment, *, model_base_url: str | None = None
) -> Provider:
    """Construct the provider selected by uses.with.sandbox."""
    if config.runtime.provider == 'self_hosted':
        from deploy.firecracker.profile import LOCAL_PROFILE

        if config.runtime.profile == LOCAL_PROFILE:
            from deploy.firecracker.local import LocalFirecracker

            return LocalFirecracker(config, model_base_url)
        from marie.executor.agent.sandbox_firecracker import FirecrackerProvider

        return FirecrackerProvider()
    if config.runtime.provider == 'agentcore':
        from marie.executor.agent.sandbox_agentcore import AgentCoreProvider

        return AgentCoreProvider(config)
    from marie.executor.agent.sandbox_gce import GCEProvider

    return GCEProvider.from_directory(config, Path('/etc/marie/sandbox/gce'))


class AttemptWorker:
    def __init__(
        self,
        config: AttemptDeployment,
        contract: str,
        *,
        model_base_url: str | None = None,
    ) -> None:
        allowed = (
            {'application', 'repository_agent'}
            if contract == 'application'
            else {contract}
        )
        if any(b.contract not in allowed for b in config.bindings):
            raise ValueError('Wrong sandbox contract for executor')
        self.checkpoint_limit = int(os.getenv('MARIE_AGENT_SESSION_CHECKPOINTS', '0'))
        if not 0 <= self.checkpoint_limit <= 100:
            raise ValueError(
                'MARIE_AGENT_SESSION_CHECKPOINTS must be between 0 and 100'
            )
        from marie.mcp.service import allow_private_hosts

        self.allow_private_mcp = allow_private_hosts(
            local_worker=bool(os.getenv('MARIE_LOCAL_FIRECRACKER_DIR'))
        )
        if self.allow_private_mcp:
            _LOG.warning(
                'MCP SSRF protection is relaxed on this worker. Private and loopback '
                'hosts are reachable. Set MARIE_MCP_ALLOW_PRIVATE_HOSTS=false to block them.'
            )
        self.config = config
        self.incarnation = uuid4()
        self.host_id = socket.gethostname()
        self.provider = configured_provider(config, model_base_url=model_base_url)
        self._owned_pool = AsyncPostgresConnectionPool()
        self.lifecycle = Lifecycle(self._owned_pool, config.schema_name)
        self.permit = asyncio.Lock()
        self._finishing = False
        self._recovery: asyncio.Task | None = None
        self._connect_lock = asyncio.Lock()

    def startup_summary(self) -> str:
        """Describe the resolved sandbox without dumping credentials or configuration."""
        config = self.config
        runtime = config.runtime
        workloads = ', '.join(binding.selector for binding in config.bindings)
        lines = [
            f'Host                   {self.host_id}',
            f'Provider               {runtime.provider}',
            f'Qualifier              {runtime.qualifier}'
            if runtime.provider == 'agentcore'
            else f'Profile                {runtime.profile}',
            f'Workloads              {workloads}',
            f'Timeout                {config.timeout_seconds:g}s',
            f'Guest image            sha256:{config.image_digest[:12]}',
        ]
        if runtime.provider == 'self_hosted':
            from deploy.firecracker.local_model import LocalModel
            from marie.executor.agent.sandbox_firecracker import FirecrackerProvider

            provider = self.provider
            if isinstance(provider, FirecrackerProvider):
                if isinstance(provider.complete, LocalModel):
                    lines.extend(
                        [
                            f'Firecracker directory  {provider.endpoint.parent}',
                            f'Supervisor socket      {provider.endpoint.name}',
                            f'Model relay            http://127.0.0.1:{provider.complete.port}/v1',
                        ]
                    )
                else:
                    lines.append(f'Firecracker socket     {provider.endpoint}')
        return '\n'.join(lines)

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
        if self._recovery is None and (
            self.config.runtime.provider != 'self_hosted'
            or hasattr(self.provider, 'serve')
        ):
            self._recovery = asyncio.create_task(self._recover(handler))

    async def _recover(self, handler: Any) -> None:
        while True:
            try:
                await self._connect(handler)
                if self.config.runtime.provider == 'self_hosted':
                    await self.provider.serve(self.lifecycle, self.host_id)
                    return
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

    def has_claim(self) -> bool:
        """Check the current request's claim without affecting concurrent calls."""
        current = _CURRENT.get(None)
        return (
            current is not None
            and current[0].claim.claim_input.worker_incarnation == self.incarnation
        )

    async def prepare_board_task(self, submitted: str) -> str:
        """Load case data for the reserved turn without adding it to job metadata."""
        item, turn, _, _ = _CURRENT.get((None, None, None, False))
        board = board_id(submitted) if turn else None
        if not board:
            return submitted
        if not self.has_claim():
            raise PermissionError('Scheduled sandbox admission required')
        claim = item.claim.claim_input
        async with self.pool.acquire() as tx, tx.transaction():
            context = await board_context(
                tx, board, claim.organization_id, turn.message, claim.job_id
            )
            if not context:
                raise PermissionError('Unavailable board session')
            return board_prompt(context, turn.message, submitted)

    async def execute(
        self, task: str, system_message: str, parameters: dict, *, submitted_task: str
    ) -> str | dict:
        """Run the deployment-selected workload after worker admission."""
        item, turn, schema, reports_usage = _CURRENT.get((None, None, None, False))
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
        board = board_id(submitted_task) if turn else None
        if progress := current_run.get():
            progress.private_board = board is not None
            if progress.invocation is not None:
                record_content(progress.invocation, request=task)
        op = parameters['payload']['op_params']
        contract = contract_for(workload)
        if contract.model and 'model' not in op:
            raise ValueError('Choose a model on the agent or in Studio AI Settings')
        request = dict(
            workload=workload,
            task=bounded_text(task),
            **({'model': op['model']} if 'model' in op else {}),
            system_message=bounded_text(system_message),
            **({'session': turn.session} if turn else {}),
        )
        if item.binding.target.output_format == 'json':
            request['output_format'] = 'json'
        if contract.run_review:
            from marie.scheduler.suspension import SuspensionStore

            async def invoke(data: dict) -> dict:
                payload = json.dumps(
                    {**request, contract.payload_field: data}, ensure_ascii=False
                ).encode()
                if len(payload) > item.binding.max_input_bytes:
                    raise ValueError('Application input exceeds binding')
                result = await self.lifecycle.run_claimed(item, self.provider, payload)
                return application_result(
                    result,
                    item.binding.target.result_format,
                    item.binding.max_output_bytes,
                )

            return await contract.run_review(
                submitted_task,
                parameters,
                store=SuspensionStore(self.pool),
                input_root=self.config.input_roots.get(workload),
                profile_digest=item.binding.image_digest,
                invoke=invoke,
            )
        if (run := current_run.get()) and run.skills:
            started = time_ns()
            run.match = await asyncio.to_thread(select_skill, task, run.skills)
            if run.match:
                run.record_skill(
                    run.match.name,
                    run.match.method,
                    score=run.match.score,
                    started=started,
                )
                request['selected_skill'] = run.match.name
                run.logger.info(
                    '[agent] Skill selected name=%s method=%s score=%s',
                    run.match.name,
                    run.match.method,
                    run.match.score,
                )
        grants = parameters['payload'].get('agent_tool_grants', [])
        if board:
            async with self.pool.acquire() as tx, tx.transaction():
                if not await board_context(
                    tx, board, c.organization_id, turn.message, c.job_id
                ):
                    raise PermissionError('Unavailable board session')
                grants = grants + board_grants(turn.review_all_tools)
        dispatch = None
        activity = None
        # An empty descriptor list opens the usage channel without granting tools.
        bundle = parameters['payload'].get('agent_member_bundle')
        specialists = None
        composition = None
        if grants or reports_usage or bundle:
            if item.binding.target.contract != 'repository_agent':
                raise PermissionError('Only a saved agent can invoke library tools')
            request['tools'] = tool_descriptors(grants)
            review = None
            continuation = None
            reviewed = any(grant.get('requireApproval') for grant in grants)
            if bundle:
                if not reports_usage or item.binding.runtime.provider != 'self_hosted':
                    raise PermissionError(
                        'Specialists require the self-hosted repository guest'
                    )
                reviewed |= any(
                    n.get('review')
                    for n in bundle.get('composition', {}).get('nodes', [])
                )
                reviewed |= any(
                    g.get('requireApproval')
                    for row in bundle['members']
                    for g in row['grants']
                )
                if board:
                    reviewed |= any(m.get('reviewAllTools') for m in bundle['members'])
            if reviewed or bundle or board:
                from marie.scheduler.suspension import SuspensionStore

                if reviewed and self.lifecycle.s != 'marie_scheduler':
                    raise PermissionError(
                        'Agent approval requires scheduler review routing'
                    )
                review = ToolReview(item, grants, SuspensionStore(self.pool), bundle)
                review.board = board
                if reviewed:
                    continuation = await review.continuation()
            if bundle and 'composition' in bundle:
                from marie.executor.agent.repository_composition import CompositionRun

                composition = specialists = CompositionRun(
                    self, review, request, parameters['payload']
                )
            elif bundle:
                specialists = SpecialistRun(
                    self, review, request, parameters['payload']
                )
            else:
                activity = ToolActivity(item, review)
                if continuation:
                    request['continuation'] = continuation
                    if not continuation['approved']:
                        activity.reject()
                dispatch = ToolChannel(
                    partial(self._dispatch_repository_tool, item, activity=activity),
                    activity.observe,
                    resources=resource_loader(
                        self.pool, turn, request.get('selected_skill'), submitted_task
                    ),
                    workspace_dispatch=partial(
                        self._dispatch_repository_tool,
                        item,
                        activity=activity,
                        turn=turn,
                    ),
                )
        try:
            if specialists:
                payload, dispatch = await specialists.start(continuation)
            else:
                payload = json.dumps(
                    request, ensure_ascii=False, allow_nan=False
                ).encode()
            result = await self.lifecycle.run_claimed(
                item,
                self.provider,
                payload,
                monitor=item.binding.target.contract != 'repository_agent',
                tool_dispatch=dispatch,
            )
            if activity and activity.pending:
                raise ValueError('Missing Box tool result')
        except ReviewPending:
            if specialists:
                specialists.suspended = True
            if composition:
                await composition.finish('waiting')
            raise
        except (Exception, asyncio.CancelledError) as exc:
            if composition:
                await composition.finish(
                    'timeout'
                    if isinstance(exc, TimeoutError)
                    else 'cancelled'
                    if isinstance(exc, asyncio.CancelledError)
                    else 'failed'
                )
            raise
        finally:
            if specialists:
                specialists.close()
            if activity:
                activity.finish('interrupted')
        if run := current_run.get():
            run.stage = 'output'
        answer = application_result(
            result, item.binding.target.result_format, item.binding.max_output_bytes
        )
        if isinstance(answer, dict):
            # Output guardrails consume text for ordinary structured responses.
            answer = result.decode('utf-8')
        answer = turn.accept(answer, task) if turn else answer
        if turn and composition:
            turn.accept_composition(
                composition.member_outputs, composition.tool_outputs
            )
        if turn and run:
            if run.searches:
                turn.attach_searches(run.searches)
            for call in turn.calls:
                if call['tool_success'] and call['tool_name'].startswith('skill:'):
                    run.record_skill(
                        call['tool_name'][6:], 'strands', call_id=call['tool_call_id']
                    )
        if turn and bundle:
            names = {
                'ask_' + m['path'][0].replace('-', ''): m['name']
                for m in bundle['members']
                if len(m['path']) == 1
            }
            for call in turn.calls:
                call['tool_name'] = names.get(call['tool_name'], call['tool_name'])
        if schema is not None:
            try:
                _structured_answer(schema, answer)
            except ValueError:
                if composition:
                    await composition.finish('invalidOutput')
                raise
        if composition:
            await composition.finish('completed')
        return answer

    async def _dispatch_repository_tool(
        self,
        item: Allocation,
        call_id: str,
        identity: str,
        arguments: dict,
        workspace_exchange: WorkspaceExchange | None = None,
        *,
        activity: ToolActivity,
        turn: AgentTurn | None = None,
    ) -> dict | str:
        identity = tool_id(identity)
        target = item.binding.target
        if target.contract != 'repository_agent':
            raise PermissionError('Repository tool call outside its attempt')
        claim = item.claim
        org = claim.claim_input.organization_id
        span = activity.begin(call_id, identity)
        authorized = False
        try:
            async with self.pool.acquire() as tx, tx.transaction():
                current = await self.lifecycle.store.revalidate(
                    tx, claim, phase='running'
                )
                if current is None:
                    raise PermissionError('Expired repository tool attempt')
                _, metadata = current
                agent_id = target.agent_id
                grants = metadata.get('agent_tool_grants', [])
                if activity.review and activity.review.member:
                    member = activity.review.member
                    bundle = metadata['agent_member_bundle']
                    if bundle['digest'] != activity.review.bundle['digest']:
                        raise PermissionError('Unexpected specialist grant scope')
                    path = member['path']
                    for entry in bundle['members']:
                        if path[: len(entry['path'])] == entry['path']:
                            await authorized_package(tx, org, UUID(entry['agentId']))
                    agent_id = UUID(member['agentId'])
                    grants = member['grants']
                board = (
                    activity.review.board
                    if activity.review and identity in BOARD_IDS
                    else None
                )
                if board:
                    grants = activity.review.grants
                grant = next(
                    (g for g in grants if g['toolId'] == identity),
                    None,
                )
                if grant is None:
                    raise PermissionError('Tool is outside the admitted step grants')
                if board:
                    binding, remote = BOARD_IDS[identity], None
                else:
                    binding, remote = await current_tool_binding(
                        tx,
                        org,
                        agent_id,
                        identity,
                        grant['fromStep'],
                        metadata.get('fabric_group_id'),
                    )
                if isinstance(binding, str):
                    span.set_attribute('marie.tool.binding', binding)
                if binding != grant['binding'] or remote != grant.get('mcp'):
                    raise PermissionError(
                        'Library tool binding changed after admission'
                    )
                message = (
                    UUID(metadata['ref_id'])
                    if metadata.get('ref_type') == 'agent_turn'
                    else None
                )
                current_digest = await authorized_package(
                    tx,
                    org,
                    target.agent_id,
                    message=message,
                    task=metadata['op_params']['task'],
                    job=claim.claim_input.job_id,
                    fabric_group_id=metadata.get('fabric_group_id'),
                )
                if message is not None and current_digest != target.manifest_digest:
                    raise PermissionError('Agent session package changed')
                # Catalog and session locks can wait past the lease or allocation deadline.
                if (
                    await self.lifecycle.store.revalidate(tx, claim, phase='running')
                    is None
                ):
                    raise PermissionError('Expired repository tool attempt')
                validate_repository_tool_arguments(binding, arguments, remote)
                if remote:
                    # The catalog holds the registration lock until commit. Keep
                    # its connection details out of the job, VM, trace and snapshot.
                    connection = await tx.fetchrow(
                        f"""SELECT url, CASE WHEN auth_type='static_headers' THEN headers END AS headers
                             FROM {self.config.schema_name}.mcp_server_registrations
                             WHERE id=%s AND workspace_id=%s AND is_enabled AND status='active'
                             FOR SHARE""",
                        UUID(remote['serverId']),
                        remote['workspaceId'],
                    )
                    if not connection:
                        raise PermissionError('MCP registration is unavailable')
                if grant.get('requireApproval'):
                    if activity.review is None:
                        raise PermissionError('Missing tool approval')
                    await activity.review.consume(tx, call_id, identity, arguments)
                    if (
                        await self.lifecycle.store.revalidate(
                            tx, claim, phase='running'
                        )
                        is None
                    ):
                        raise PermissionError('Expired repository tool attempt')
                span.set_attribute('tool.name', binding)
                authorized = True
                if not board:
                    record_content(span, request=arguments, tool=True)
                span.add_event('agent.tool.decision', {'decision': 'allow'})
                if board:
                    context = await board_context(
                        tx, board, org, message, claim.claim_input.job_id
                    )
                    if (
                        not context
                        or await self.lifecycle.store.revalidate(
                            tx, claim, phase='running'
                        )
                        is None
                    ):
                        raise PermissionError('Inactive board session')
                    span.add_event('agent.tool.call')
                    activity.started_tool(binding, call_id)
                    result = await call_board(
                        tx,
                        context,
                        binding,
                        arguments,
                        message,
                        activity.review.visit_id,
                        call_id,
                        attempt=claim.claim_input.run_attempt_id,
                    )
                elif remote:
                    span.set_attribute('marie.mcp.server_id', remote['serverId'])
                elif (
                    binding not in BOX_TOOLS
                    and binding not in WEB_TOOLS
                    and binding not in SESSION_TOOLS
                ):
                    span.add_event('agent.tool.call')
                    activity.started_tool(binding, call_id)
                    result = call_repository_tool(binding, arguments)
            # Commit the one-use authorization before returning a guest permit.
            if remote:
                span.add_event('agent.tool.call')
                activity.started_tool(binding, call_id, mcp=True)
                result = await call_mcp_tool(
                    remote, connection, arguments, self.allow_private_mcp
                )
            elif binding in SESSION_TOOLS:
                from marie.executor.agent.repository_files import call_workspace

                span.add_event('agent.tool.call')
                activity.started_tool(binding, call_id)
                if (
                    turn is None
                    or workspace_exchange is None
                    or message != turn.message
                ):
                    result = {
                        'error': 'This tool requires a single-agent Firecracker session.'
                    }
                else:
                    result = await call_workspace(
                        self.pool, turn, workspace_exchange, binding, call_id, arguments
                    )
            elif binding in WEB_TOOLS:
                from marie.executor.agent.repository_web import (
                    call_web_tool,
                    search_details,
                )

                span.add_event('agent.tool.call')
                activity.started_tool(binding, call_id)
                result = await call_web_tool(binding, arguments)
                if binding == 'web_search':
                    details = search_details(arguments, result)
                    span.set_attribute('marie.search.provider', details['provider'])
                    span.set_attribute(
                        'marie.search.result_count', details['resultCount']
                    )
                    span.set_attribute(
                        'marie.search.retry_count', details['retryCount']
                    )
                    if 'error' in details:
                        span.set_attribute('marie.search.error', details['error'])
                    if run := current_run.get():
                        run.searches.append(
                            {
                                'callId': call_id,
                                'success': 'error' not in details,
                                'search': details,
                                **(
                                    {'visitId': activity.attributes['marie.visit_id']}
                                    if 'marie.visit_id' in activity.attributes
                                    else {}
                                ),
                            }
                        )
            elif binding in BOX_TOOLS:
                activity.started_tool(binding, call_id)
                activity.pending = (call_id, span)
                span.add_event('agent.tool.call')
                return {'executeInBox': binding}
            if not board:
                record_content(span, response=result, tool=True)
            failed = isinstance(result, dict) and 'error' in result
            activity.finished_tool('error' if failed else 'success')
            span.add_event(
                'agent.tool.result', {'status': 'error' if failed else 'success'}
            )
            span.set_status(StatusCode.ERROR if failed else StatusCode.OK)
            return result
        except (Exception, asyncio.CancelledError) as exc:
            activity.finished_tool('error')
            run = current_run.get()
            if run:
                run.stage = 'tool'
            if not authorized:
                span.add_event('agent.tool.decision', {'decision': 'deny'})
                if run:
                    run.logger.warning(
                        '[agent] Tool denied error=%s', type(exc).__name__
                    )
            span.add_event('agent.tool.result', {'status': 'error'})
            span.set_status(StatusCode.ERROR, type(exc).__name__)
            raise
        finally:
            if activity.pending is None:
                span.end()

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
            job_row = await tx.fetchrow(
                f"""SELECT j.organization_id, j.dag_id,
                j.data->'submission_trace_context' AS submission_trace_context,
                j.data#>>'{{metadata,workspace_id}}' AS workspace_id,
                j.data#>'{{metadata,agent_member_bundle}}' AS bundle FROM {self.lifecycle.s}.job j
               JOIN {self.lifecycle.s}.job_attempt a ON a.job_id=j.id WHERE j.id=%s
               AND a.run_attempt_id=%s AND a.metadata->'sandbox'->>'proof'=%s""",
                job,
                attempt,
                digest(headers['marie-proof']),
            )
            if not job_row or job_row['organization_id'] is None:
                raise PermissionError('Missing sandbox authority')
            # Protobuf Struct represents integral counters and coordinates as doubles.
            # Use the authoritative typed bundle, verified again under the claim lock.
            if job_row['bundle'] is not None:
                if payload.get('agent_member_bundle') != job_row['bundle']:
                    raise PermissionError('Unexpected member bundle')
                payload['agent_member_bundle'] = job_row['bundle']
            selector, identity = snapshot({'metadata': payload})
            org = job_row['organization_id']
            repository = None
            workspace = None
            if selector == 'repository-agent':
                if (
                    job_row.get('workspace_id')
                    and getattr(handler, 'tracer', None) is not None
                ):
                    workspace = await tx.fetchval(
                        '''SELECT id::text FROM marie_runtime.workspace_identity
                           WHERE organization_id=%s AND id::text=%s AND status='active' ''',
                        org,
                        job_row['workspace_id'],
                    )
                agent = UUID(payload['op_params']['agent_id'])
                message = (
                    UUID(payload['ref_id'])
                    if payload.get('ref_type') == 'agent_turn'
                    else None
                )
                current = await authorized_package(
                    tx,
                    org,
                    agent,
                    message=message,
                    task=payload['op_params']['task'],
                    job=job,
                )
                admitted = payload['agent_package_digest']
                if message is not None and admitted != current:
                    raise PermissionError('Agent session package changed')
                repository = (agent, admitted)
            binding = resolve_binding(
                self.config, route, selector, organization_id=org, repository=repository
            )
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
        return replace(
            self.lifecycle.restore(row, claim),
            dag_id=str(job_row['dag_id']),
            workspace_id=workspace,
            submission_trace_context=job_row.get('submission_trace_context'),
        )

    async def handle(self, handler: Any, requests: list, context: Any) -> Any:
        """Hold the process permit from preclaim to worker terminal handling."""
        if len(requests) != 1 or context is None:
            raise PermissionError('One scheduled sandbox dispatch required')
        request = requests[0]
        endpoint = request.header.exec_endpoint
        headers = dict(context.invocation_metadata())
        if not headers.get('marie-proof'):
            raise PermissionError('Sandbox requires a scheduler dispatch')
        async with AsyncExitStack() as log_scope:
            try:
                # Terminal reporting releases scheduler capacity before the VM
                # is disposed. Allow a brief overlap only during that teardown.
                if self.permit.locked() and not self._finishing:
                    raise Busy()
                try:
                    async with asyncio.timeout(1):
                        await log_scope.enter_async_context(self.permit)
                except TimeoutError as exc:
                    raise Busy() from exc
                self._finishing = False
                params = dict(request.parameters)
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
            attributes = {'dag_id': item.dag_id}
            turn = None
            committed = False
            terminal = False
            cancelled = False
            run = None
            try:
                if item.binding.target.contract == 'repository_agent':
                    # LLM instrumentation can install a provider even with runtime tracing off.
                    if getattr(handler, 'tracer', None) is None:
                        from openinference.instrumentation import suppress_tracing

                        log_scope.enter_context(suppress_tracing())
                    scope = TelemetryScope(
                        str(claim.claim_input.organization_id), item.workspace_id or ''
                    )
                    log_scope.enter_context(using_telemetry_scope(scope))
                    run = log_scope.enter_context(
                        track_run(getattr(handler, 'logger', _LOG), item)
                    )
                await handler._record_started_job(job, requests, params)
                await context.send_initial_metadata((('marie-admission', 'CLAIMED'),))
                handler._setup_req_doc_array_cls(requests, endpoint, is_response=False)
                docs = handler.get_docs_from_request(requests)
                if item.binding.route == APPLICATION:
                    if params['payload'].get('ref_type') == 'agent_turn':
                        if run:
                            run.stage = 'session'
                        turn = await AgentTurn.load(
                            self.pool,
                            claim,
                            UUID(params['payload']['ref_id']),
                        )
                        if run:
                            run.session_id = str(turn.thread)
                            run.logger.info(
                                '[agent] Session %s history=%s',
                                turn.thread,
                                'restored' if turn.restored else 'new',
                            )
                    schema = None
                    reports_usage = False
                    if item.binding.target.contract == 'repository_agent':
                        run.stage = 'package'
                        target = item.binding.target
                        _, _, manifest = await asyncio.to_thread(
                            read_manifest,
                            package_root(),
                            str(item.binding.organization_id),
                            str(target.agent_id),
                            target.manifest_digest,
                        )
                        if turn is not None:
                            turn.skills = tuple(manifest['skills'])
                            turn.review_all_tools = manifest.get(
                                'reviewAllTools', False
                            )
                        run.model_id = manifest['modelId']
                        run.skills = manifest.get('skillDescriptions', {})
                        reports_usage = (
                            manifest.get('reportsUsage', False)
                            and item.binding.runtime.provider == 'self_hosted'
                        )
                        metadata = params['payload']
                        if bool(manifest.get('members')) != bool(
                            metadata.get('agent_member_bundle')
                        ):
                            raise PermissionError(
                                'Member roster differs from the pinned package'
                            )
                        expected_tools = effective_tool_ids(
                            manifest, metadata['op_params'].get('step_tool_ids', [])
                        )
                        admitted = metadata.get('agent_tool_grants', [])
                        if expected_tools != {
                            g['toolId']: g['fromStep'] for g in admitted
                        }:
                            raise PermissionError(
                                'Tool grants do not match the pinned package and step'
                            )
                        reviewed = {
                            t['toolId']
                            for t in manifest['tools']
                            if t.get('requireApproval')
                        }
                        if any(
                            g.get('requireApproval', False)
                            != (
                                manifest.get('reviewAllTools', False)
                                or g['toolId'] in reviewed
                            )
                            for g in admitted
                        ):
                            raise PermissionError(
                                'Review policy differs from the pinned package'
                            )
                        output_contract = manifest.get('output', 'text')
                        if isinstance(output_contract, dict):
                            schema = output_contract['schema']
                        kind = manifest.get('composition', {}).get('kind')
                        run.logger.info(
                            '[agent] Package verified type=%s model=%s tools=%d '
                            'members=%d timeout_s=%g',
                            kind if kind in ('graph', 'swarm') else 'single',
                            manifest['modelId'],
                            len(admitted),
                            len(manifest.get('members', [])),
                            item.binding.timeout_seconds,
                        )
                        run.stage = 'execution'
                    token = _CURRENT.set((item, turn, schema, reports_usage))
                    try:
                        if item.binding.target.contract == 'repository_agent':
                            with invocation_span(item) as agent_span:
                                try:
                                    result = await self.lifecycle.while_authorized(
                                        item,
                                        handler._executor.execute_endpoint(
                                            docs, params
                                        ),
                                    )
                                except ReviewPending as pending:
                                    # Close the leased segment only after its cancellation monitor exits.
                                    run.stage = 'review'
                                    result = await pending.review.suspend(
                                        pending.snapshot
                                    )
                                    agent_span.add_event('agent.invocation.suspended')
                                else:
                                    if result and not isinstance(result, dict):
                                        record_content(
                                            agent_span,
                                            response=getattr(result[0], 'text', None),
                                        )
                                    agent_span.add_event('agent.invocation.result')
                                    agent_span.set_status(StatusCode.OK)
                        else:
                            operation = handler._executor.execute_endpoint(docs, params)
                            result = await operation
                    finally:
                        _CURRENT.reset(token)
                    waiting = isinstance(result, dict) and 'job_suspension' in result
                    if run:
                        run.stage = 'output'
                        outcome = 'waiting_for_review' if waiting else 'completed'
                        if not waiting and result and not isinstance(result, dict):
                            status = getattr(result[0], 'tags', {}).get('status')
                            if status in ('blocked', 'escalated'):
                                outcome = status
                    if turn is not None and not waiting:
                        (turn_answer,) = result
                    if schema is not None and not waiting:
                        output = _publishable_answer(result, schema, turn)
                        if output is not None:
                            # DocArray encodes nested Python ints as int32. Keep the accepted
                            # text document and return the object on the job-output channel.
                            docs, result = result, {'job_output': output}
                    output = handler._job_output(result)
                    winner = {'on_complete': 'done'}
                    if output is not None:
                        winner.update(output)
                    if run and outcome == 'completed' and (metrics := run.metrics()):
                        winner['agentMetrics'] = metrics
                else:
                    result = await handler._executor.execute_plugin_attempt(
                        item, docs, params
                    )
                    winner = {'on_complete': 'done', 'input_ref': result['input_ref']}
                materialize = False
                suspended = isinstance(result, dict) and 'job_suspension' in result
                if run:
                    run.stage = 'publication'
                if not suspended:
                    async with self.pool.acquire() as tx, tx.transaction():
                        if not await self.lifecycle.store.commit_result(
                            tx, claim, winner
                        ):
                            raise PermissionError('Lost sandbox publication authority')
                        if turn is not None:
                            await turn.publish(
                                tx,
                                turn_answer.text,
                                turn_answer.tags.get('status', 'blocked'),
                                checkpoint_limit=self.checkpoint_limit,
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
                self._finishing = True
                await handler._record_successful_job(
                    job, requests, attributes, result, expected_attempt=expected
                )
                terminal = True
                if run:
                    run.finish(outcome)
                handler._set_result(requests, result, docs)
                request.add_executor(handler.deployment_name)
                handler._setup_req_doc_array_cls(requests, endpoint, is_response=True)
                return request
            except asyncio.CancelledError:
                if run:
                    run.finish('interrupted')
                raise
            except Exception as exc:
                if not committed:
                    if (
                        item.binding.target.contract == 'repository_agent'
                        and await self.pool.fetchval(
                            f"SELECT terminal_status='STOPPED' AND terminal_accepted "
                            f'FROM {self.lifecycle.s}.job_attempt WHERE job_id=%s AND run_attempt_id=%s',
                            job,
                            claim.handle.attempt_id,
                        )
                    ):
                        cancelled = True
                        if run:
                            run.finish('cancelled')
                        return request
                    if run:
                        run.finish('failed', exc)
                    self._finishing = True
                    await handler._record_failed_job(
                        job,
                        requests,
                        RuntimeError('Scheduled sandbox execution failed'),
                        attributes,
                        expected_attempt=expected,
                    )
                    terminal = True
                elif run and not terminal:
                    run.finish('failed', exc)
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
                if cancelled:
                    # This updates replica readiness. The gateway already stopped this attempt.
                    handler._schedule_deployment_ready_after_terminal(
                        job, attributes['dag_id'], 'cancelled'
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
