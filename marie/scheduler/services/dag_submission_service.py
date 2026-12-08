from __future__ import annotations

import math
import os
from collections.abc import Awaitable, Callable

from marie.engine.llm_queue.config import llm_queue_enabled

from marie.logging_core.logger import MarieLogger
from marie.messaging import mark_as_failed as mark_as_failed_toast
from marie.messaging import mark_as_scheduled as mark_as_scheduled_toast
from marie.query_planner.base import QueryPlan
from marie.scheduler.llm_routing import (
    PlannedLlmRoute,
    RoutingSubmissionError,
    TrustedRoutingContext,
    admission_routing_metrics,
    normalize_routing_facts,
    plan_llm_routes,
    reject_external_routing_selectors,
)
from marie.scheduler.models import ExistingWorkPolicy, WorkInfo
from marie.scheduler.planner_util import query_plan_work_items
from marie.scheduler.repository import JobRepository
from marie.storage.database.postgres_pool import AsyncPostgresConnection
from marie.storage.submission.types import SubmissionDocument
from marie.utils.scheduler_trace import scheduler_trace
from marie.utils.utils import current_milli_time


def _default_routing_page_count() -> int:
    try:
        count = int(os.getenv('LLM_QUEUE_DEFAULT_PAGE_COUNT', '1'))
    except ValueError:
        return 1
    return count if 1 <= count <= 2**31 - 1 else 1


class DagSubmissionService:
    """Persist and account for submitted DAGs."""

    def __init__(
        self,
        *,
        repository: JobRepository,
        dag_admission_callback: Callable[[str], Awaitable[bool]],
        known_queues: set[str],
        notify_callback: Callable[[], Awaitable[bool]],
        is_running: Callable[[], bool],
        submission_processed_callback: Callable[[int], Awaitable[None]] | None,
        logger: MarieLogger,
        initial_submission_count: int = 0,
        prepare_submission_callback: (
            Callable[[WorkInfo], Awaitable[None]] | None
        ) = None,
        persist_submission_callback: (
            Callable[[AsyncPostgresConnection, WorkInfo], Awaitable[None]] | None
        ) = None,
    ) -> None:
        self.repository = repository
        self._dag_admission_callback = dag_admission_callback
        self.known_queues = known_queues
        self._notify_callback = notify_callback
        self._is_running = is_running
        self._submission_processed_callback = submission_processed_callback
        self.logger = logger
        self.submission_count = initial_submission_count
        self._prepare_submission_callback = prepare_submission_callback
        self._persist_submission_callback = persist_submission_callback

    async def submit(self, work_info: WorkInfo, overwrite: bool = True) -> str:
        self.logger.info(
            f'Job submission received job_id={work_info.id} queue={work_info.name}'
        )
        try:
            if not self._is_running():
                raise RuntimeError('Job scheduler is not running')
            await self._ensure_queue(work_info.name)
            if not self._is_running():
                raise RuntimeError('Job scheduler stopped during submission')
            result = await self.persist(work_info, overwrite)
        except Exception as error:
            self.logger.error(f'Job submission failed for {work_info.id}: {error}')
            await self._send_failure_toast(work_info, error)
            raise

        await self._send_scheduled_toast(work_info)
        self.submission_count += 1
        if self._submission_processed_callback is not None:
            try:
                await self._submission_processed_callback(self.submission_count)
            except Exception as error:
                self.logger.error(
                    f'Failed to record submission count for {work_info.id}: {error}'
                )
        self.logger.debug(f'Successfully persisted job: {work_info.id}')
        return result

    async def persist(self, work_info: WorkInfo, overwrite: bool = True) -> str:
        submission_id = work_info.id
        policy = ExistingWorkPolicy.create(
            work_info.policy,
            default_policy=ExistingWorkPolicy.REJECT_DUPLICATE,
        )
        if not await self.is_valid_submission(work_info, policy):
            raise ValueError(
                f'Job with submission_id {submission_id} already exists.'
                f'For work item : {work_info}.'
            )

        if self._prepare_submission_callback is not None:
            await self._prepare_submission_callback(work_info)
        plan, dag_nodes = query_plan_work_items(work_info)
        scheduler_trace(
            'dag_plan_built',
            job_id=submission_id,
            dag_id=submission_id,
            job_name=work_info.name,
            job_count=len(dag_nodes),
        )
        for dag_work_info in dag_nodes:
            dag_work_info.dag_id = submission_id

        try:
            llm_routes = await self._plan_llm_routes(work_info, plan, dag_nodes)
        except RoutingSubmissionError as exc:
            routing_context = work_info.routing_context
            fabric_group_id = work_info.routing_fabric_group_id
            if fabric_group_id is None and routing_context is not None:
                fabric_group_id = routing_context.policy.fabric_group_id
            if fabric_group_id:
                admission_routing_metrics.record_rejection(
                    fabric_group_id=fabric_group_id,
                    category=exc.category,
                )
            raise
        for route in llm_routes:
            admission_routing_metrics.record_match(
                fabric_group_id=route.fabric_group_id,
                category=route.routing_source.replace('-', '_'),
            )

        scheduler_trace(
            'dag_persist_start',
            job_id=submission_id,
            dag_id=submission_id,
            job_name=work_info.name,
            job_count=len(dag_nodes),
        )
        persistence_options = {}
        persist_callback = self._persist_submission_callback
        event_delivery = getattr(work_info, '_event_delivery', None)
        event_approval = getattr(work_info, '_event_approval', None)
        if (
            persist_callback is not None
            or event_delivery is not None
            or event_approval is not None
        ):

            async def in_transaction(connection: AsyncPostgresConnection) -> None:
                if persist_callback is not None:
                    await persist_callback(connection, work_info)
                if event_approval is not None:
                    from marie.events.review import approved_input

                    await approved_input(connection, event_approval)
                if event_delivery is not None:
                    from marie.events.targets import persist_execution_receipt

                    await persist_execution_receipt(
                        connection, event_delivery, work_info.id
                    )

            persistence_options['transaction_callback'] = in_transaction
        new_key_added, new_dag_key = await self.repository.create_dag_with_jobs(
            dag_id=submission_id,
            plan=plan,
            dag_nodes=dag_nodes,
            work_info=work_info,
            llm_routes=llm_routes,
            **persistence_options,
        )
        if not new_key_added:
            raise ValueError(
                f'Job with submission_id {submission_id} already exists. '
                'Please use a different submission_id.'
            )

        scheduler_trace(
            'dag_persisted',
            job_id=submission_id,
            dag_id=submission_id,
            job_name=work_info.name,
            job_count=len(dag_nodes),
            new_dag_key=new_dag_key,
        )
        try:
            await self._dag_admission_callback('submission')
            scheduler_trace(
                'dag_admission_requested',
                job_id=submission_id,
                dag_id=submission_id,
                job_name=work_info.name,
                job_count=len(dag_nodes),
            )
        except Exception as error:
            self.logger.error(
                f'Failed to request admission for durable DAG {submission_id}: {error}'
            )
        try:
            await self._notify_callback()
        except Exception as error:
            self.logger.error(
                f'Failed to notify scheduler for durable DAG {submission_id}: {error}'
            )
        return submission_id

    async def _plan_llm_routes(
        self,
        work_info: WorkInfo,
        plan: QueryPlan,
        dag_nodes: list[WorkInfo],
    ) -> tuple[PlannedLlmRoute, ...]:
        if not any(str(node.definition.method).upper() == 'LLM' for node in plan.nodes):
            return ()
        reject_external_routing_selectors(work_info.data)
        if not llm_queue_enabled():
            if work_info.routing_override is not None:
                raise RoutingSubmissionError('routing_override_unavailable')
            return ()

        context = work_info.routing_context
        if context is None:
            fabric_group_id = work_info.routing_fabric_group_id
            if not fabric_group_id:
                raise RoutingSubmissionError('routing_facts_missing')
            policy = await self.repository.load_active_admission_policy(fabric_group_id)
            if policy is None:
                raise RoutingSubmissionError('routing_policy_unavailable')
            metadata = work_info.data.get('metadata', {})
            metadata = metadata if isinstance(metadata, dict) else {}
            uri = metadata.get('uri')
            document_id = metadata.get('document_id')
            if uri is not None and not isinstance(uri, str):
                raise RoutingSubmissionError('routing_facts_invalid')
            if document_id is not None and not isinstance(document_id, str):
                raise RoutingSubmissionError('routing_facts_invalid')
            document = await self.repository.get_submission_document_for_routing(
                document_id=document_id,
                storage_key=uri,
            )
            if document_id is not None and document is None:
                raise RoutingSubmissionError('routing_facts_missing')
            if document is not None and uri and document.storage_key != uri:
                raise RoutingSubmissionError('routing_facts_invalid')

            workload_kind = 'document' if document is not None or uri else 'text'
            page_count = metadata.get('page_count')
            if (
                type(page_count) is float
                and math.isfinite(page_count)
                and page_count.is_integer()
            ):
                page_count = int(page_count)
            if page_count is not None and (
                type(page_count) is not int or page_count < 1
            ):
                raise RoutingSubmissionError('routing_facts_invalid')
            if workload_kind == 'document':
                resolved_uri = document.storage_key if document is not None else uri
                if not resolved_uri:
                    raise RoutingSubmissionError('routing_facts_missing')
                if document is None:
                    document = SubmissionDocument(
                        id='',
                        submission_id='',
                        file_name=resolved_uri.rsplit('/', 1)[-1],
                        file_size=0,
                        content_type='application/octet-stream',
                        storage_key=resolved_uri,
                        page_count=page_count,
                    )
                elif document.page_count is None:
                    document.page_count = page_count
                elif page_count is not None and page_count != document.page_count:
                    raise RoutingSubmissionError('routing_facts_invalid')
            elif page_count is not None:
                raise RoutingSubmissionError('routing_facts_invalid')
            requested_pages = metadata.get('pages')
            if requested_pages is not None and not isinstance(requested_pages, list):
                raise RoutingSubmissionError('routing_facts_invalid')
            facts = normalize_routing_facts(
                document=document,
                requested_pages=requested_pages,
                workload_kind=workload_kind,
                workload_mode='batch',
                pipeline_stage=None,
                request_source=work_info.routing_request_source or 'workflow',
                default_page_count=_default_routing_page_count(),
            )
            context = TrustedRoutingContext(base_facts=facts, policy=policy)
            work_info.routing_context = context

        routes = plan_llm_routes(
            root=work_info,
            plan=plan,
            nodes=dag_nodes,
            policy=context.policy,
            base_facts=context.base_facts,
            override=work_info.routing_override,
        )
        values = context.base_facts.values
        page_count = values.get('document.effective_page_count')
        pools = ','.join(sorted({route.pool_id for route in routes}))
        message = (
            f'LLM queue routing job_id={work_info.id} pools={pools} '
            f'effective_page_count={page_count}'
        )
        if (
            page_count is not None
            and 'document.total_page_count' not in values
            and 'document.requested_page_count' not in values
        ):
            self.logger.warning(f'{message} (using default page count)')
        else:
            self.logger.info(message)
        return routes

    async def is_valid_submission(
        self,
        work_info: WorkInfo,
        policy: ExistingWorkPolicy,
    ) -> bool:
        if policy in (
            ExistingWorkPolicy.ALLOW_ALL,
            ExistingWorkPolicy.ALLOW_DUPLICATE,
        ):
            return True
        if policy == ExistingWorkPolicy.REJECT_ALL:
            return False

        metadata = work_info.data.get('metadata', {})
        ref_type = metadata.get('ref_type', '') if isinstance(metadata, dict) else ''
        ref_id = metadata.get('ref_id', '') if isinstance(metadata, dict) else ''
        existing_job = await self.repository.get_job_by_policy(ref_type, ref_id)
        if policy == ExistingWorkPolicy.REJECT_DUPLICATE:
            return existing_job is None
        if policy == ExistingWorkPolicy.REPLACE:
            return not existing_job or (
                existing_job.state is not None and existing_job.state.is_terminal()
            )
        raise ValueError(f'Unsupported policy: {policy}')

    async def _ensure_queue(self, queue_name: str) -> None:
        if queue_name in self.known_queues:
            return
        self.logger.info(f'Checking for queue: {queue_name}')
        await self.repository.create_queue(queue_name)
        await self.repository.create_queue(f'${queue_name}_dlq')
        self.known_queues.add(queue_name)

    async def _send_failure_toast(
        self,
        work_info: WorkInfo,
        error: Exception,
    ) -> None:
        try:
            event_name = work_info.data.get('name', work_info.name)
            api_key = work_info.data.get('api_key')
            metadata = work_info.data.get('metadata', {})
            metadata = metadata if isinstance(metadata, dict) else {}
            ref_type = metadata.get('ref_type')
            if not api_key or not event_name:
                self.logger.warning(
                    f'Cannot send failure toast for {work_info.id}: '
                    f'missing api_key={api_key} or event_name={event_name}'
                )
                return

            await mark_as_failed_toast(
                api_key=api_key,
                job_id=work_info.id,
                event_name=event_name,
                job_tag=ref_type,
                status='FAILED',
                timestamp=current_milli_time(),
                payload={**metadata, 'error': str(error)},
            )
        except Exception as toast_error:
            self.logger.error(
                f'Failed to send failure toast for {work_info.id}: {toast_error}'
            )

    async def _send_scheduled_toast(self, work_info: WorkInfo) -> None:
        try:
            event_name = work_info.data.get('name', work_info.name)
            api_key = work_info.data.get('api_key')
            metadata = work_info.data.get('metadata', {})
            metadata = metadata if isinstance(metadata, dict) else {}
            ref_type = metadata.get('ref_type')
            if not api_key or not event_name:
                self.logger.warning(
                    f'Cannot send scheduled toast for {work_info.id}: '
                    f'missing api_key={api_key} or event_name={event_name}'
                )
                return

            published = await mark_as_scheduled_toast(
                api_key=api_key,
                job_id=work_info.id,
                event_name=event_name,
                job_tag=ref_type,
                status='OK',
                timestamp=current_milli_time(),
                payload=metadata,
            )
            if not published:
                self.logger.warning(
                    f'Failed to send scheduled toast for {work_info.id}'
                )
        except Exception as toast_error:
            self.logger.error(
                f'Failed to send scheduled toast for {work_info.id}: {toast_error}'
            )
