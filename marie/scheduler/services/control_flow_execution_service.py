from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from marie.logging_core.logger import MarieLogger
from marie.messaging import mark_as_started as mark_as_started_toast
from marie.query_planner.base import QueryPlan
from marie.query_planner.branching import (
    BranchQueryDefinition,
    SkipReason,
    SwitchQueryDefinition,
)
from marie.query_planner.guardrail import (
    GuardrailQueryDefinition,
    GuardrailRouteMetadata,
)
from marie.scheduler.branch_evaluator import BranchEvaluationContext, BranchEvaluator
from marie.scheduler.dag_topology_cache import DagTopologyCache
from marie.scheduler.job_lock import AsyncJobLock
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.planner_util import get_node_from_dag
from marie.scheduler.repository import JobRepository
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.services.scheduler_runtime import SchedulerRuntime
from marie.scheduler.state import WorkState
from marie.scheduler.util import queue_is_subscribed, validate_queue_scope
from marie.utils.scheduler_trace import scheduler_trace
from marie.utils.utils import current_milli_time


def exclusive_skip_closure(
    dag_plan: QueryPlan, skipped_node_ids: list[str]
) -> list[str]:
    """Return skipped nodes whose every incoming path is also skipped."""
    skipped = set(skipped_node_ids)
    parents: dict[str, set[str]] = {}
    dependents: dict[str, list[str]] = defaultdict(list)

    for node in dag_plan.nodes:
        parents[node.task_id] = set(node.dependencies)
        for dependency_id in node.dependencies:
            dependents[dependency_id].append(node.task_id)

    pending = deque(skipped_node_ids)
    while pending:
        skipped_node_id = pending.popleft()
        for child_id in dependents.get(skipped_node_id, []):
            if child_id in skipped:
                continue
            if parents[child_id].issubset(skipped):
                skipped.add(child_id)
                pending.append(child_id)

    return [node.task_id for node in dag_plan.nodes if node.task_id in skipped]


class ControlFlowExecutionOutcome(Enum):
    COMPLETED = 'completed'
    COMPLETED_WITH_ERROR = 'completed_with_error'
    ADMISSION_REFUSED = 'admission_refused'
    ACTIVATION_REFUSED = 'activation_refused'
    COMPLETION_REJECTED = 'completion_rejected'
    CLEANED_UP = 'cleaned_up'
    FAILED = 'failed'

    @property
    def made_progress(self) -> bool:
        return self in {self.COMPLETED, self.COMPLETED_WITH_ERROR}


class ControlFlowExecutionService:
    """Apply scheduler-owned control-flow transitions."""

    def __init__(
        self,
        repository: JobRepository,
        frontier: MemoryFrontier,
        dag_service: DAGManagementService,
        status_update_lock: AsyncJobLock,
        topology_cache: DagTopologyCache,
        job_cache: dict[str, WorkInfo],
        lease_owner: str,
        run_ttl_seconds: int,
        gateway_instance_id: str,
        notify_callback: Callable[[], Awaitable[bool]],
        runtime: SchedulerRuntime,
        *,
        subscribed_queues: frozenset[str] | None,
    ) -> None:
        self.logger = MarieLogger(ControlFlowExecutionService.__name__)
        self.repository = repository
        validate_queue_scope(subscribed_queues)
        self.subscribed_queues = subscribed_queues
        self.frontier = frontier
        self.dag_service = dag_service
        self._status_update_lock = status_update_lock
        self._topology_cache = topology_cache
        self._job_cache = job_cache
        self._lease_owner = lease_owner
        self._run_ttl_seconds = run_ttl_seconds
        self._gateway_instance_id = gateway_instance_id
        self._notify_callback = notify_callback
        self._runtime = runtime
        self._branch_evaluator = BranchEvaluator()

    @staticmethod
    def _is_branch_node(node: Any) -> bool:
        return bool(
            node
            and hasattr(node, 'definition')
            and isinstance(
                node.definition, (BranchQueryDefinition, SwitchQueryDefinition)
            )
        )

    @staticmethod
    def _is_guardrail_node(node: Any) -> bool:
        return bool(
            node
            and hasattr(node, 'definition')
            and isinstance(node.definition, GuardrailQueryDefinition)
        )

    async def commit_guardrail_route_if_needed(
        self,
        job_id: str,
        work_item: WorkInfo,
        *,
        run_owner: str,
        run_attempt_id: str,
    ) -> tuple[bool, set[str], str | None] | None:
        """Commit an executable guardrail decision when the job is a guardrail."""
        dag_plan = await self.dag_service.get_dag(work_item.dag_id)
        if not dag_plan:
            return None

        node = get_node_from_dag(job_id, dag_plan)
        if not self._is_guardrail_node(node):
            return None

        report_decision = await self.repository.get_guardrail_report_decision(
            job_id=job_id,
            run_attempt_id=run_attempt_id,
        )
        if report_decision is None:
            raise ValueError(
                f"Guardrail attempt {run_attempt_id} produced no report asset"
            )

        selected_path_id = 'pass' if report_decision['outcome'] == 'VALID' else 'fail'
        route = GuardrailRouteMetadata(
            outcome=report_decision['outcome'],
            selected_path_ids=[selected_path_id],
            report_asset=report_decision['report_asset'],
            evaluated_at=report_decision['evaluated_at'],
        )
        route_metadata = route.model_dump(mode='json', by_alias=True)
        paths = {path.path_id: path for path in node.definition.paths}
        if selected_path_id not in paths:
            raise ValueError(
                f"Guardrail selected unknown path '{selected_path_id}' for job {job_id}"
            )

        selected_targets = set(paths[selected_path_id].target_node_ids)
        unselected_targets = {
            target_id
            for path_id, path in paths.items()
            if path_id != selected_path_id
            for target_id in path.target_node_ids
        }
        overlap = selected_targets & unselected_targets
        if overlap:
            raise ValueError(
                f"Guardrail paths overlap for job {job_id}: {sorted(overlap)}"
            )
        skipped_job_ids = exclusive_skip_closure(dag_plan, list(unselected_targets))

        async with self._status_update_lock[job_id]:
            (
                committed,
                skipped_ids,
                reject_reason,
            ) = await self.repository.commit_guardrail_route(
                job_id=job_id,
                queue_name=work_item.name,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                branch_metadata=route_metadata,
                skipped_job_ids=skipped_job_ids,
            )

        if committed:
            work_item.branch_metadata = route_metadata
            work_item.state = WorkState.COMPLETED
            self._job_cache[job_id] = work_item
            await self.frontier.on_job_completed_with_skips(job_id, skipped_ids)
        return committed, skipped_ids, reject_reason

    async def handle_successful_job_completion(
        self, job_id: str, work_item: WorkInfo
    ) -> None:
        """Advance the frontier and apply a completed branch decision."""
        dag_plan = await self.dag_service.get_dag(work_item.dag_id)
        node = get_node_from_dag(job_id, dag_plan) if dag_plan else None
        if node and self._is_branch_node(node):
            self.logger.info(
                f"Completed branch node detected: {job_id}. Evaluating paths..."
            )
            await self._evaluate_and_mark_branch_paths(job_id, work_item, dag_plan)
        await self.frontier.on_job_completed(job_id)

    async def process_node(self, work_item: WorkInfo) -> ControlFlowExecutionOutcome:
        """Execute a scheduler-local control-flow node."""
        if not queue_is_subscribed(work_item.name, self.subscribed_queues) or (
            self.subscribed_queues is not None
            and not self.dag_service.is_admitted(work_item.dag_id)
            and await self.dag_service.consumption_rejection_reason(work_item.dag_id)
        ):
            await self.dag_service.evict_dag(
                work_item.dag_id, reason="queue_not_subscribed"
            )
            return ControlFlowExecutionOutcome.ADMISSION_REFUSED
        try:
            node_type = self._trace_started(work_item)
            admission_outcome = await self._admit_node(work_item, node_type)
            if admission_outcome is not None:
                return admission_outcome

            if not await self._activate(work_item):
                await self._release_lease(work_item.id)
                return ControlFlowExecutionOutcome.ACTIVATION_REFUSED

            return await self._process_activated_node(
                work_item,
                node_type,
                notify=True,
            )
        except Exception as error:
            return await self._handle_node_error(work_item, error)

    async def process_nodes(
        self, work_items: list[WorkInfo]
    ) -> list[ControlFlowExecutionOutcome]:
        """Execute one leased control-flow batch with batched persistence."""
        if not work_items:
            return []

        outcomes: dict[str, ControlFlowExecutionOutcome] = {}
        candidates: list[WorkInfo] = []
        node_types: dict[str, str] = {}
        rejected_dags = {
            item.dag_id
            for item in work_items
            if not queue_is_subscribed(item.name, self.subscribed_queues)
        }
        if self.subscribed_queues is not None:
            for dag_id in {item.dag_id for item in work_items} - rejected_dags:
                if not self.dag_service.is_admitted(
                    dag_id
                ) and await self.dag_service.consumption_rejection_reason(dag_id):
                    rejected_dags.add(dag_id)
        for dag_id in rejected_dags:
            await self.dag_service.evict_dag(dag_id, reason="queue_not_subscribed")

        for work_item in work_items:
            if work_item.dag_id in rejected_dags:
                outcomes[work_item.id] = ControlFlowExecutionOutcome.ADMISSION_REFUSED
                continue
            try:
                node_type = self._trace_started(work_item)
                node_types[work_item.id] = node_type
                admission_outcome = await self._admit_node(work_item, node_type)
                if admission_outcome is None:
                    candidates.append(work_item)
                else:
                    outcomes[work_item.id] = admission_outcome
            except Exception as error:
                outcomes[work_item.id] = await self._handle_node_error(work_item, error)

        if not candidates:
            return [outcomes[item.id] for item in work_items]
        activated, activation_outcomes = await self._activate_nodes(candidates)
        outcomes.update(activation_outcomes)

        simple_nodes = [
            work_item
            for work_item in activated
            if node_types[work_item.id] in {'noop', 'merger'}
        ]
        dynamic_nodes = [
            work_item
            for work_item in activated
            if node_types[work_item.id] not in {'noop', 'merger'}
        ]

        outcomes.update(await self._process_simple_nodes(simple_nodes, node_types))
        if dynamic_nodes:
            dynamic_outcomes = await asyncio.gather(
                *(
                    self._process_activated_node(
                        work_item,
                        node_types[work_item.id],
                        notify=False,
                    )
                    for work_item in dynamic_nodes
                )
            )
            outcomes.update(
                (work_item.id, outcome)
                for work_item, outcome in zip(dynamic_nodes, dynamic_outcomes)
            )

        ordered = [outcomes[work_item.id] for work_item in work_items]
        if any(outcome.made_progress for outcome in ordered):
            try:
                await self._notify_callback()
            except Exception as error:
                scheduler_trace(
                    'control_flow_batch_notify_failed',
                    jobs=len(work_items),
                    error=repr(error),
                )
                self.logger.error(
                    "[CONTROL_FLOW] Failed to notify after completing batch: %s",
                    error,
                    exc_info=True,
                )
        return ordered

    def _trace_started(self, work_item: WorkInfo) -> str:
        entrypoint = work_item.data.get('metadata', {}).get('on', '')
        node_type = entrypoint.split('://', 1)[0].lower()
        scheduler_trace(
            'control_flow_started',
            job_id=work_item.id,
            dag_id=work_item.dag_id,
            node_type=node_type,
            job_name=work_item.name,
            job_level=work_item.job_level,
        )
        self.logger.debug(
            f"[CONTROL_FLOW] Processing {node_type} node: "
            f"{work_item.id} in DAG {work_item.dag_id}"
        )
        return node_type

    async def _admit_node(
        self, work_item: WorkInfo, node_type: str
    ) -> ControlFlowExecutionOutcome | None:
        dag_id = work_item.dag_id
        if dag_id in self.dag_service.active_dags:
            return None

        dag = await self.dag_service.get_dag(dag_id)
        if not dag:
            self.logger.error(
                f"[CONTROL_FLOW] Missing DAG {dag_id} for "
                f"{node_type} node {work_item.id}"
            )
            await self._release_lease(work_item.id)
            return ControlFlowExecutionOutcome.CLEANED_UP

        admitted = await self.dag_service.admit_dag(
            dag_id, dag, source=f"control_flow:{node_type}"
        )
        if admitted:
            return None
        await self._release_lease(work_item.id)
        return ControlFlowExecutionOutcome.ADMISSION_REFUSED

    async def _activate_nodes(
        self, work_items: list[WorkInfo]
    ) -> tuple[list[WorkInfo], dict[str, ControlFlowExecutionOutcome]]:
        active: list[WorkInfo] = []
        pending: list[WorkInfo] = []
        outcomes: dict[str, ControlFlowExecutionOutcome] = {}

        for work_item in work_items:
            if (
                work_item.state == WorkState.ACTIVE
                and work_item.run_owner == self._lease_owner
                and work_item.run_attempt_id
            ):
                active.append(work_item)
            else:
                pending.append(work_item)

        activated: dict[str, str] = {}
        if pending:
            try:
                activated = await self.repository.activate_from_lease(
                    job_ids=[work_item.id for work_item in pending],
                    owner=self._lease_owner,
                    run_ttl_seconds=self._run_ttl_seconds,
                    gateway_instance_id=self._gateway_instance_id,
                )
            except Exception as error:
                for work_item in pending:
                    outcomes[work_item.id] = await self._handle_node_error(
                        work_item, error
                    )
                pending = []

        for work_item in pending:
            run_attempt_id = activated.get(work_item.id)
            if run_attempt_id is None:
                self.logger.error(
                    f"[CONTROL_FLOW] Failed to mark control flow node "
                    f"{work_item.id} active"
                )
                await self._release_lease(work_item.id)
                outcomes[work_item.id] = ControlFlowExecutionOutcome.ACTIVATION_REFUSED
                continue

            work_item.run_owner = self._lease_owner
            work_item.run_attempt_id = run_attempt_id
            work_item.state = WorkState.ACTIVE
            active.append(work_item)

        for work_item in active:
            self._job_cache[work_item.id] = work_item
            await self.frontier.update_job_state(work_item.id, WorkState.ACTIVE)

        return active, outcomes

    async def _process_simple_nodes(
        self,
        work_items: list[WorkInfo],
        node_types: dict[str, str],
    ) -> dict[str, ControlFlowExecutionOutcome]:
        outcomes: dict[str, ControlFlowExecutionOutcome] = {}
        attempts: dict[str, tuple[str, str]] = {}
        job_levels: dict[str, dict[str, int]] = {}

        for work_item in work_items:
            if not work_item.run_attempt_id:
                self._trace_missing_attempt(work_item)
                outcomes[work_item.id] = ControlFlowExecutionOutcome.COMPLETION_REJECTED
                continue
            try:
                levels = self._job_levels(work_item)
                job_levels[work_item.id] = levels
                self._schedule_started_toast(work_item, levels)
                attempts[work_item.id] = (work_item.name, work_item.run_attempt_id)
            except Exception as error:
                outcomes[work_item.id] = await self._handle_node_error(work_item, error)

        completed_ids: set[str] = set()
        if attempts:
            try:
                async with AsyncExitStack() as stack:
                    for job_id in sorted(attempts):
                        await stack.enter_async_context(
                            self._status_update_lock[job_id]
                        )
                    completed_ids = await self.repository.complete_job_attempts(
                        attempts,
                        run_owner=self._lease_owner,
                        output_metadata={},
                    )
            except Exception as error:
                for work_item in work_items:
                    if work_item.id in attempts:
                        outcomes[work_item.id] = await self._handle_node_error(
                            work_item, error
                        )
                return outcomes

        completed_work_items: list[WorkInfo] = []
        for work_item in work_items:
            if work_item.id in outcomes:
                continue
            if work_item.id not in completed_ids:
                outcomes[work_item.id] = ControlFlowExecutionOutcome.COMPLETION_REJECTED
                continue
            completed_work_items.append(work_item)

        if completed_work_items:
            completed_outcomes = await asyncio.gather(
                *(
                    self._finish_precompleted_node(
                        work_item,
                        node_types[work_item.id],
                        job_levels[work_item.id],
                    )
                    for work_item in completed_work_items
                )
            )
            outcomes.update(
                (work_item.id, outcome)
                for work_item, outcome in zip(completed_work_items, completed_outcomes)
            )
        return outcomes

    async def _finish_precompleted_node(
        self,
        work_item: WorkInfo,
        node_type: str,
        job_levels: dict[str, int],
    ) -> ControlFlowExecutionOutcome:
        try:
            await self._finish_completed_node(
                work_item,
                node_type,
                job_levels,
                notify=False,
            )
            return ControlFlowExecutionOutcome.COMPLETED
        except Exception as error:
            return await self._handle_node_error(
                work_item,
                error,
                durably_completed=True,
            )

    async def _process_activated_node(
        self,
        work_item: WorkInfo,
        node_type: str,
        *,
        notify: bool,
    ) -> ControlFlowExecutionOutcome:
        durably_completed = False
        try:
            job_levels = self._job_levels(work_item)
            self._schedule_started_toast(work_item, job_levels)
            skipped_ids: list[str] = []
            if node_type in ('branch', 'switch'):
                # A completed parent must never expose an uncommitted branch decision.
                completed, skipped_ids = await self._evaluate_and_mark_branch_paths(
                    work_item.id,
                    work_item,
                    self.dag_service.active_dags[work_item.dag_id],
                    complete_attempt=True,
                )
            else:
                completed = await self._complete_attempt(work_item)
            if not completed:
                return ControlFlowExecutionOutcome.COMPLETION_REJECTED
            durably_completed = True
            if skipped_ids:
                await self.frontier.on_jobs_skipped(skipped_ids)
            await self._finish_completed_node(
                work_item,
                node_type,
                job_levels,
                notify=notify,
            )
            return ControlFlowExecutionOutcome.COMPLETED
        except Exception as error:
            return await self._handle_node_error(
                work_item,
                error,
                durably_completed=durably_completed,
            )

    def _job_levels(self, work_item: WorkInfo) -> dict[str, int]:
        _, job_levels = self._topology_cache.get_sorted_nodes_and_levels(
            self.dag_service.active_dags[work_item.dag_id],
            work_item.dag_id,
        )
        return job_levels

    def _schedule_started_toast(
        self, work_item: WorkInfo, job_levels: dict[str, int]
    ) -> None:
        if work_item.job_level != max(job_levels.values()):
            return

        metadata = work_item.data.get('metadata', {})
        task = asyncio.create_task(
            mark_as_started_toast(
                api_key=work_item.data.get('api_key'),
                job_id=work_item.dag_id,
                event_name=work_item.data.get('name', work_item.name),
                job_tag=metadata.get('ref_type'),
                status='OK',
                timestamp=current_milli_time(),
                payload=metadata,
            ),
            name=f"control-flow-toast-{work_item.dag_id}",
        )
        self._runtime.track_event_task(task)
        task.add_done_callback(self._toast_done)

    def _toast_done(self, task: asyncio.Task[Any]) -> None:
        self._runtime.discard_event_task(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self.logger.warning("Control-flow started notification failed: %s", error)

    async def _finish_completed_node(
        self,
        work_item: WorkInfo,
        node_type: str,
        job_levels: dict[str, int],
        *,
        notify: bool,
    ) -> None:
        dag_id = work_item.dag_id
        if node_type not in ('branch', 'switch', 'noop', 'merger'):
            self.logger.warning(
                f"[CONTROL_FLOW] Unknown control flow type: "
                f"{node_type} for {work_item.id}"
            )

        self.frontier.leased_until.pop(work_item.id, None)
        await self.frontier.on_job_completed(work_item.id)
        if notify:
            await self._notify_callback()

        if job_levels.get(work_item.id, -1) == min(job_levels.values()):
            await self.dag_service.resolve_dag_status_with_retry(
                work_item.id,
                work_item,
                source='control_flow',
            )

        scheduler_trace(
            'control_flow_completed',
            job_id=work_item.id,
            dag_id=dag_id,
            node_type=node_type,
            job_name=work_item.name,
            job_level=work_item.job_level,
        )

    def _trace_missing_attempt(self, work_item: WorkInfo) -> None:
        self.logger.error(
            f"[CONTROL_FLOW] Missing run attempt for control flow node {work_item.id}"
        )
        scheduler_trace(
            'control_flow_terminal_rejected',
            job_id=work_item.id,
            dag_id=work_item.dag_id,
            reason='missing_attempt',
        )

    async def _handle_node_error(
        self,
        work_item: WorkInfo,
        error: Exception,
        *,
        durably_completed: bool = False,
    ) -> ControlFlowExecutionOutcome:
        scheduler_trace(
            'control_flow_failed',
            job_id=work_item.id,
            dag_id=work_item.dag_id,
            job_name=work_item.name,
            error=repr(error),
        )
        self.logger.error(
            f"[CONTROL_FLOW] Error processing control flow node "
            f"{work_item.id}: {error}",
            exc_info=True,
        )
        try:
            await self._release_lease(work_item.id)
        except Exception as cleanup_error:
            self.logger.error(
                f"[CONTROL_FLOW] Error during cleanup for "
                f"{work_item.id}: {cleanup_error}"
            )
        if durably_completed:
            return ControlFlowExecutionOutcome.COMPLETED_WITH_ERROR
        return ControlFlowExecutionOutcome.FAILED

    async def _activate(self, work_item: WorkInfo) -> bool:
        if (
            work_item.state == WorkState.ACTIVE
            and work_item.run_owner == self._lease_owner
            and work_item.run_attempt_id
        ):
            self._job_cache[work_item.id] = work_item
            await self.frontier.update_job_state(work_item.id, WorkState.ACTIVE)
            return True

        activated = await self.repository.activate_from_lease(
            job_ids=[work_item.id],
            owner=self._lease_owner,
            run_ttl_seconds=self._run_ttl_seconds,
            gateway_instance_id=self._gateway_instance_id,
        )
        if work_item.id not in activated:
            self.logger.error(
                f"[CONTROL_FLOW] Failed to mark control flow node {work_item.id} active"
            )
            return False

        work_item.run_owner = self._lease_owner
        work_item.run_attempt_id = activated[work_item.id]
        work_item.state = WorkState.ACTIVE
        self._job_cache[work_item.id] = work_item
        await self.frontier.update_job_state(work_item.id, WorkState.ACTIVE)
        return True

    async def _complete_attempt(self, work_item: WorkInfo) -> bool:
        if not work_item.run_owner or not work_item.run_attempt_id:
            self.logger.error(
                f"[CONTROL_FLOW] Missing run attempt for control flow node "
                f"{work_item.id}"
            )
            scheduler_trace(
                'control_flow_terminal_rejected',
                job_id=work_item.id,
                dag_id=work_item.dag_id,
                reason='missing_attempt',
            )
            return False

        async with self._status_update_lock[work_item.id]:
            completed = await self.repository.complete_job(
                job_id=work_item.id,
                queue_name=work_item.name,
                output_metadata={},
                run_owner=work_item.run_owner,
                run_attempt_id=work_item.run_attempt_id,
            )
        if completed:
            return True

        self.logger.warning(
            f"[CONTROL_FLOW] Terminal update rejected for control flow node "
            f"{work_item.id} (run_owner={work_item.run_owner}, "
            f"run_attempt_id={work_item.run_attempt_id})"
        )
        scheduler_trace(
            'control_flow_terminal_rejected',
            job_id=work_item.id,
            dag_id=work_item.dag_id,
            reason='attempt_mismatch',
            run_owner=work_item.run_owner,
            run_attempt_id=work_item.run_attempt_id,
        )
        return False

    async def _release_lease(self, job_id: str) -> None:
        await self.repository.release_lease(job_ids=[job_id], owner=self._lease_owner)
        await self.frontier.release_lease_local(job_id)

    async def _evaluate_and_mark_branch_paths(
        self,
        branch_node_id: str,
        work_item: WorkInfo,
        dag_plan: QueryPlan,
        *,
        complete_attempt: bool = False,
    ) -> tuple[bool, list[str]]:
        try:
            self.logger.info(f"Evaluating branch paths for node: {branch_node_id}")
            branch_node = get_node_from_dag(branch_node_id, dag_plan)
            if not branch_node or not self._is_branch_node(branch_node):
                self.logger.warning(
                    f"Node {branch_node_id} is not a branch node, skipping evaluation"
                )
                return False, []

            branch_definition = branch_node.definition
            context = BranchEvaluationContext(
                work_info=work_item,
                dag_plan=dag_plan,
                branch_node=branch_node,
                execution_results=await self.repository.get_dependency_outputs(
                    work_item.dag_id, work_item.name, branch_node.dependencies
                )
                if branch_node.dependencies
                else {},
            )

            active_path_ids: list[str] = []
            branch_metadata: dict[str, Any]
            if isinstance(branch_definition, BranchQueryDefinition):
                active_path_ids = await self._branch_evaluator.evaluate_branch(
                    branch_definition, context
                )
                evaluation_mode = branch_definition.evaluation_mode
                branch_metadata = {
                    'node_type': 'BRANCH',
                    'selected_path_ids': active_path_ids,
                    'evaluation_mode': (
                        evaluation_mode.value
                        if hasattr(evaluation_mode, 'value')
                        else evaluation_mode
                    ),
                    'default_path_id': branch_definition.default_path_id,
                    'all_paths': [path.path_id for path in branch_definition.paths],
                    'evaluated_at': datetime.now(timezone.utc).isoformat(),
                }
            elif isinstance(branch_definition, SwitchQueryDefinition):
                active_path_ids = (
                    await self._branch_evaluator.evaluate_switch(
                        branch_definition, context
                    )
                    or []
                )
                switch_value = self._branch_evaluator.jsonpath_evaluator.evaluate(
                    branch_definition.switch_field, context.context
                )
                branch_metadata = {
                    'node_type': 'SWITCH',
                    'switch_field': branch_definition.switch_field,
                    'switch_value': switch_value,
                    'selected_case': active_path_ids,
                    'all_cases': list(branch_definition.cases.keys()),
                    'evaluated_at': datetime.now(timezone.utc).isoformat(),
                }
            else:
                return False, []

            all_target_nodes: set[str] = set()
            active_target_nodes: set[str] = set()
            path_to_nodes: dict[str, list[str]] = {}

            if isinstance(branch_definition, BranchQueryDefinition):
                for path in branch_definition.paths:
                    path_to_nodes[path.path_id] = path.target_node_ids
                    all_target_nodes.update(path.target_node_ids)
                    if path.path_id in active_path_ids:
                        active_target_nodes.update(path.target_node_ids)
            else:
                for case_value, node_ids in branch_definition.cases.items():
                    path_to_nodes[str(case_value)] = node_ids
                    all_target_nodes.update(node_ids)
                active_target_nodes.update(active_path_ids)
                if branch_definition.default_case:
                    path_to_nodes['default'] = branch_definition.default_case
                    all_target_nodes.update(branch_definition.default_case)

            skipped_target_nodes = all_target_nodes - active_target_nodes
            skip_reason = SkipReason(
                branch_node_id=branch_node_id,
                reason=(f'Branch condition not met. Active paths: {active_path_ids}'),
                evaluated_condition={'active_paths': active_path_ids},
                selected_paths=active_path_ids,
                timestamp=datetime.now(timezone.utc),
            )
            committed_node_ids: list[str] = []
            if complete_attempt:
                if not work_item.run_owner or not work_item.run_attempt_id:
                    self._trace_missing_attempt(work_item)
                    return False, []
                skipped_node_ids = exclusive_skip_closure(
                    dag_plan, list(skipped_target_nodes)
                )
                async with self._status_update_lock[branch_node_id]:
                    committed, skipped_ids = await self.repository.commit_branch_route(
                        job_id=branch_node_id,
                        queue_name=work_item.name,
                        run_owner=work_item.run_owner,
                        run_attempt_id=work_item.run_attempt_id,
                        branch_metadata=branch_metadata,
                        skipped_job_ids=skipped_node_ids,
                        skip_metadata={
                            'skip_reason': skip_reason.model_dump(mode='json'),
                            'skipped_at': skip_reason.timestamp.isoformat(),
                        },
                    )
                if not committed:
                    self.logger.warning(
                        "Branch terminal update rejected for %s (run_attempt_id=%s)",
                        branch_node_id,
                        work_item.run_attempt_id,
                    )
                    scheduler_trace(
                        'control_flow_terminal_rejected',
                        job_id=branch_node_id,
                        dag_id=work_item.dag_id,
                        reason='attempt_mismatch',
                        run_owner=work_item.run_owner,
                        run_attempt_id=work_item.run_attempt_id,
                    )
                    return False, []
                committed_node_ids = [
                    node_id for node_id in skipped_node_ids if node_id in skipped_ids
                ]
            else:
                await self._update_job_branch_metadata(
                    job_id=branch_node_id,
                    queue_name=work_item.name,
                    branch_metadata=branch_metadata,
                )
            if active_target_nodes:
                await self._mark_selected_nodes(
                    branch_node_id,
                    work_item.name,
                    branch_definition,
                    active_path_ids,
                    active_target_nodes,
                    path_to_nodes,
                )

            if skipped_target_nodes and not complete_attempt:
                await self._mark_nodes_skipped(
                    list(skipped_target_nodes),
                    work_item.name,
                    skip_reason,
                    dag_plan,
                )
            return True, committed_node_ids
        except Exception as error:
            self.logger.error(
                f"Error evaluating branch paths for {branch_node_id}: {error}",
                exc_info=True,
            )
            raise

    async def _mark_selected_nodes(
        self,
        branch_node_id: str,
        queue_name: str,
        branch_definition: BranchQueryDefinition | SwitchQueryDefinition,
        active_path_ids: list[str],
        active_target_nodes: set[str],
        path_to_nodes: dict[str, list[str]],
    ) -> None:
        selected_at = datetime.now(timezone.utc).isoformat()
        if isinstance(branch_definition, BranchQueryDefinition):
            for path_id in active_path_ids:
                for node_id in path_to_nodes.get(path_id, []):
                    await self._update_job_branch_metadata(
                        job_id=node_id,
                        queue_name=queue_name,
                        branch_metadata={
                            'selected_by_branch': branch_node_id,
                            'selected_path_id': path_id,
                            'selected_at': selected_at,
                        },
                    )
            return

        for node_id in active_target_nodes:
            selected_case = next(
                (
                    str(case_value)
                    for case_value, node_ids in branch_definition.cases.items()
                    if node_id in node_ids
                ),
                None,
            )
            if (
                selected_case is None
                and branch_definition.default_case
                and node_id in branch_definition.default_case
            ):
                selected_case = 'default'
            await self._update_job_branch_metadata(
                job_id=node_id,
                queue_name=queue_name,
                branch_metadata={
                    'selected_by_switch': branch_node_id,
                    'selected_case': selected_case,
                    'selected_at': selected_at,
                },
            )

    async def _update_job_branch_metadata(
        self,
        job_id: str,
        queue_name: str,
        branch_metadata: dict[str, Any],
    ) -> None:
        try:
            await self.repository.update_job_metadata(
                job_id=job_id,
                queue_name=queue_name,
                metadata_updates={'branch_metadata': branch_metadata},
            )
        except Exception as error:
            self.logger.error(
                f"Error updating branch_metadata for job {job_id}: {error}",
                exc_info=True,
            )

    async def _mark_nodes_skipped(
        self,
        node_ids: list[str],
        queue_name: str,
        skip_reason: SkipReason,
        dag_plan: QueryPlan,
    ) -> None:
        if not node_ids:
            return

        try:
            skipped_node_ids = exclusive_skip_closure(dag_plan, node_ids)
            skipped_ids = await self.repository.mark_jobs_as_skipped(
                job_ids=skipped_node_ids,
                queue_name=queue_name,
                output_metadata={
                    'skip_reason': skip_reason.model_dump(mode='json'),
                    'skipped_at': skip_reason.timestamp.isoformat(),
                },
            )
            committed_node_ids = [
                node_id for node_id in skipped_node_ids if node_id in skipped_ids
            ]
            if not committed_node_ids:
                return

            for node_id in committed_node_ids:
                await self._update_job_branch_metadata(
                    job_id=node_id,
                    queue_name=queue_name,
                    branch_metadata={
                        'skip_reason': {
                            'branch_node_id': skip_reason.branch_node_id,
                            'reason': skip_reason.reason,
                            'selected_paths': skip_reason.selected_paths,
                            'evaluated_condition': skip_reason.evaluated_condition,
                            'timestamp': skip_reason.timestamp.isoformat(),
                        },
                        'skipped': True,
                    },
                )

            await self.frontier.on_jobs_skipped(committed_node_ids)
        except Exception as error:
            self.logger.error(f"Error marking nodes as skipped: {error}", exc_info=True)
            raise
