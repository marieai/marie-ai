from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from marie.job.common import JobStatus, validate_job_suspension
from marie.logging_core.logger import MarieLogger
from marie.scheduler.job_lock import AsyncJobLock
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.repository import JobRepository
from marie.scheduler.services.control_flow_execution_service import (
    ControlFlowExecutionService,
)
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.state import WorkState
from marie.scheduler.suspension import SuspensionStore
from marie.utils.scheduler_trace import scheduler_trace

DEFAULT_SCHEMA = "marie_scheduler"
TERMINAL_EVENT_STALE_ATTEMPT_TOTAL = "terminal_event_stale_attempt_total"


class AttemptLifecycleService:
    """Apply fenced terminal transitions and reconcile their in-memory state."""

    def __init__(
        self,
        repository: JobRepository,
        frontier: MemoryFrontier,
        dag_service: DAGManagementService,
        control_flow_service: ControlFlowExecutionService,
        status_update_lock: AsyncJobLock,
        job_cache: dict[str, WorkInfo],
        scheduler_lease_owner: str,
        gateway_instance_id: str,
        notify_callback: Callable[[], Awaitable[bool]],
        counter_callback: Callable[..., None],
        suspension_store: SuspensionStore | None = None,
        release_attempt_callback: (
            Callable[[WorkInfo, str], Awaitable[None]] | None
        ) = None,
    ) -> None:
        self.logger = MarieLogger(AttemptLifecycleService.__name__)
        self.repository = repository
        self.frontier = frontier
        self.dag_service = dag_service
        self.control_flow_service = control_flow_service
        self._status_update_lock = status_update_lock
        self._job_cache = job_cache
        self._scheduler_lease_owner = scheduler_lease_owner
        self._gateway_instance_id = gateway_instance_id
        self._notify_callback = notify_callback
        self._counter_callback = counter_callback
        self._suspension_store = suspension_store
        self._release_attempt_callback = release_attempt_callback

    async def transition_terminal(
        self,
        job_id: str,
        work_item: WorkInfo,
        status: JobStatus,
        *,
        run_owner: str | None,
        run_attempt_id: str | None,
        source: str,
        output_metadata: dict[str, Any] | None = None,
        message: Any = None,
        runtime_env: Any = None,
    ) -> bool:
        """Apply one terminal event if it matches the active durable attempt."""
        if not run_owner or not run_attempt_id:
            self._trace_missing_attempt(job_id, work_item, status, source)
            return False

        metadata = dict(output_metadata or {})
        if status == JobStatus.SUSPENDED:
            return await self._suspend(
                job_id, work_item, run_owner, run_attempt_id, runtime_env
            )
        if status in (
            JobStatus.FAILED,
            JobStatus.STOPPED,
        ) and await self.recover_suspension(
            job_id, work_item, run_owner=run_owner, run_attempt_id=run_attempt_id
        ):
            return True
        if status == JobStatus.SUCCEEDED:
            if isinstance(runtime_env, dict) and isinstance(
                runtime_env.get("job_output"), dict
            ):
                metadata.update(runtime_env["job_output"])
            accepted = await self._complete(
                job_id,
                work_item,
                run_owner,
                run_attempt_id,
                source,
                metadata,
            )
        elif status == JobStatus.FAILED:
            metadata.update(
                self._failure_metadata(
                    message=message,
                    runtime_env=runtime_env,
                    source=source,
                )
            )
            allow_retry = self._failure_allows_retry(runtime_env)
            if not allow_retry:
                metadata["retryable"] = False
            accepted = await self._fail(
                job_id,
                work_item,
                run_owner,
                run_attempt_id,
                source,
                metadata,
                allow_retry=allow_retry,
            )
        elif status == JobStatus.STOPPED:
            accepted = await self._stop(
                job_id,
                work_item,
                run_owner,
                run_attempt_id,
                source,
            )
        else:
            raise ValueError(f"Expected terminal status, received {status}")

        return accepted

    async def recover_suspension(
        self,
        job_id: str,
        work_item: WorkInfo,
        *,
        run_owner: str | None = None,
        run_attempt_id: str | None = None,
    ) -> bool:
        """Recover an acknowledged durable wait after its runtime marker is lost."""
        if self._suspension_store is None:
            return False
        receipt = await self._suspension_store.receipt(
            job_id, run_owner=run_owner, run_attempt_id=run_attempt_id
        )
        if receipt is None:
            return False
        return await self._suspend(
            job_id,
            work_item,
            receipt["run_owner"],
            receipt["run_attempt_id"],
            {"job_suspension": {"id": receipt["id"]}},
        )

    async def _suspend(
        self,
        job_id: str,
        work_item: WorkInfo,
        run_owner: str,
        run_attempt_id: str,
        runtime_env: Any,
    ) -> bool:
        if (
            self._suspension_store is None
            or not isinstance(runtime_env, dict)
            or "job_output" in runtime_env
        ):
            return False
        try:
            marker = validate_job_suspension(runtime_env.get("job_suspension"))
        except ValueError:
            return False

        async with self._status_update_lock[job_id]:
            current = await self._suspension_store.acknowledge(
                marker["id"],
                job_id=job_id,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
            )
            if current is None:
                return False
            if current["current_suspension_id"] == marker["id"] and current[
                "state"
            ] in (WorkState.SUSPENDED.value, WorkState.CREATED.value):
                changed = await self.frontier.on_job_suspended(job_id, run_attempt_id)
                if changed:
                    resident = self.frontier.jobs_by_id[job_id]
                    if current["state"] == WorkState.CREATED.value:
                        ready = await self.repository.get_job_by_id(job_id)
                        if ready is not None:
                            await self.frontier.on_job_resumed(resident, ready)
                    resident = self.frontier.jobs_by_id.get(job_id)
                    if resident is not None:
                        self._job_cache[job_id] = resident
            if self._release_attempt_callback is not None:
                await self._release_attempt_callback(work_item, run_attempt_id)
        await self.dag_service.request_admission("executor_capacity_released")
        await self._notify_callback()
        return True

    async def _complete(
        self,
        job_id: str,
        work_item: WorkInfo,
        run_owner: str,
        run_attempt_id: str,
        source: str,
        output_metadata: dict[str, Any],
    ) -> bool:
        guardrail_commit = (
            await self.control_flow_service.commit_guardrail_route_if_needed(
                job_id,
                work_item,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
            )
        )
        if guardrail_commit is None:
            lock = self._status_update_lock[job_id]
            lock_wait_started = time.perf_counter()
            contended = lock.locked()
            async with lock:
                scheduler_trace(
                    "terminal_job_lock_acquired",
                    job_id=job_id,
                    dag_id=work_item.dag_id,
                    status=JobStatus.SUCCEEDED.value,
                    source=source,
                    contended=contended,
                    wait_ms=(time.perf_counter() - lock_wait_started) * 1000.0,
                )
                accepted, _ = await self.repository.transition_job_attempt_terminal(
                    job_id=job_id,
                    queue_name=work_item.name,
                    dag_id=str(work_item.dag_id),
                    run_owner=run_owner,
                    run_attempt_id=run_attempt_id,
                    scheduler_lease_owner=self._scheduler_lease_owner,
                    gateway_instance_id=self._gateway_instance_id,
                    terminal_status=JobStatus.SUCCEEDED.value,
                    source=source,
                    output_metadata=output_metadata,
                    schema=DEFAULT_SCHEMA,
                )
            completed = int(accepted)
            reject_reason = "db_update_zero_rows"
            audit_recorded = True
        else:
            committed, _, reject_reason = guardrail_commit
            completed = int(committed)
            audit_recorded = False

        if completed <= 0:
            await self._reject(
                job_id,
                work_item,
                JobStatus.SUCCEEDED,
                run_owner,
                run_attempt_id,
                source,
                reject_reason or "db_update_zero_rows",
                audit_recorded=audit_recorded,
            )
            return False

        work_item.state = WorkState.COMPLETED
        self._job_cache[job_id] = work_item
        await self._accept(
            job_id,
            work_item,
            JobStatus.SUCCEEDED,
            run_owner,
            run_attempt_id,
            WorkState.COMPLETED,
            source,
            audit_recorded=audit_recorded,
        )
        if guardrail_commit is None:
            await self.control_flow_service.handle_successful_job_completion(
                job_id, work_item
            )
        await self._finish(job_id, work_item, source, terminal=True)
        return True

    async def _fail(
        self,
        job_id: str,
        work_item: WorkInfo,
        run_owner: str,
        run_attempt_id: str,
        source: str,
        output_metadata: dict[str, Any],
        *,
        allow_retry: bool,
    ) -> bool:
        self.logger.error(
            f"Job failure received: job_id={job_id} "
            f"dag_id={work_item.dag_id} details={output_metadata}"
        )
        lock = self._status_update_lock[job_id]
        lock_wait_started = time.perf_counter()
        contended = lock.locked()
        async with lock:
            scheduler_trace(
                "terminal_job_lock_acquired",
                job_id=job_id,
                dag_id=work_item.dag_id,
                status=JobStatus.FAILED.value,
                source=source,
                contended=contended,
                wait_ms=(time.perf_counter() - lock_wait_started) * 1000.0,
            )
            (
                accepted,
                final_state,
            ) = await self.repository.transition_job_attempt_terminal(
                job_id=job_id,
                queue_name=work_item.name,
                dag_id=str(work_item.dag_id),
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                scheduler_lease_owner=self._scheduler_lease_owner,
                gateway_instance_id=self._gateway_instance_id,
                terminal_status=JobStatus.FAILED.value,
                source=source,
                output_metadata=output_metadata,
                allow_retry=allow_retry,
                schema=DEFAULT_SCHEMA,
            )

        if not accepted or final_state is None:
            await self._reject(
                job_id,
                work_item,
                JobStatus.FAILED,
                run_owner,
                run_attempt_id,
                source,
                "db_update_zero_rows",
                audit_recorded=True,
            )
            return False

        work_state = WorkState(final_state)
        work_item.state = work_state
        self._job_cache[job_id] = work_item
        await self._accept(
            job_id,
            work_item,
            JobStatus.FAILED,
            run_owner,
            run_attempt_id,
            work_state,
            source,
            audit_recorded=True,
        )
        if work_state == WorkState.RETRY:
            await self.frontier.on_job_retry(job_id, work_item)
        else:
            await self.frontier.on_job_failed(job_id)
        await self._finish(
            job_id,
            work_item,
            source,
            terminal=work_state == WorkState.FAILED,
        )
        return True

    async def _stop(
        self,
        job_id: str,
        work_item: WorkInfo,
        run_owner: str,
        run_attempt_id: str,
        source: str,
    ) -> bool:
        lock = self._status_update_lock[job_id]
        lock_wait_started = time.perf_counter()
        contended = lock.locked()
        async with lock:
            scheduler_trace(
                "terminal_job_lock_acquired",
                job_id=job_id,
                dag_id=work_item.dag_id,
                status=JobStatus.STOPPED.value,
                source=source,
                contended=contended,
                wait_ms=(time.perf_counter() - lock_wait_started) * 1000.0,
            )
            (
                accepted,
                final_state,
            ) = await self.repository.transition_job_attempt_terminal(
                job_id=job_id,
                queue_name=work_item.name,
                dag_id=str(work_item.dag_id),
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                scheduler_lease_owner=self._scheduler_lease_owner,
                gateway_instance_id=self._gateway_instance_id,
                terminal_status=JobStatus.STOPPED.value,
                source=source,
                schema=DEFAULT_SCHEMA,
            )

        if not accepted or final_state is None:
            await self._reject(
                job_id,
                work_item,
                JobStatus.STOPPED,
                run_owner,
                run_attempt_id,
                source,
                "db_update_zero_rows",
                audit_recorded=True,
            )
            return False

        work_item.state = WorkState.CANCELLED
        work_item.run_owner = None
        work_item.run_attempt_id = None
        self._job_cache[job_id] = work_item
        await self._accept(
            job_id,
            work_item,
            JobStatus.STOPPED,
            run_owner,
            run_attempt_id,
            WorkState.CANCELLED,
            source,
            audit_recorded=True,
        )
        await self.frontier.on_job_cancelled(job_id)
        await self._finish(job_id, work_item, source, terminal=True)
        return True

    async def _finish(
        self,
        job_id: str,
        work_item: WorkInfo,
        source: str,
        *,
        terminal: bool,
    ) -> None:
        if terminal:
            resolution_started = time.perf_counter()
            scheduler_trace(
                "terminal_dag_resolution_started",
                job_id=job_id,
                dag_id=work_item.dag_id,
                source=source,
            )
            dag_resolved = await self.dag_service.resolve_dag_status_with_retry(
                job_id,
                work_item,
                source=source,
            )
            scheduler_trace(
                "terminal_dag_resolution_completed",
                job_id=job_id,
                dag_id=work_item.dag_id,
                source=source,
                dag_resolved=dag_resolved,
                elapsed_ms=(time.perf_counter() - resolution_started) * 1000.0,
            )
        wake_started = time.perf_counter()
        await self.dag_service.request_admission("executor_capacity_released")
        wake_queued = await self._notify_callback()
        scheduler_trace(
            "terminal_scheduler_wake_completed",
            job_id=job_id,
            dag_id=work_item.dag_id,
            source=source,
            terminal=terminal,
            wake_queued=wake_queued,
            elapsed_ms=(time.perf_counter() - wake_started) * 1000.0,
        )

    async def _accept(
        self,
        job_id: str,
        work_item: WorkInfo,
        status: JobStatus,
        run_owner: str,
        run_attempt_id: str,
        work_state: WorkState,
        source: str,
        *,
        audit_recorded: bool = False,
    ) -> None:
        if not audit_recorded:
            await self._record_audit(
                job_id=job_id,
                work_item=work_item,
                status=status,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                terminal_work_state=work_state.value,
                source=source,
                accepted=True,
            )
        scheduler_trace(
            "job_terminal_attempt_accepted",
            job_id=job_id,
            dag_id=work_item.dag_id,
            status=status.value,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
            final_state=work_state.value,
            source=source,
            **self._ha_trace_fields(),
        )

    async def _reject(
        self,
        job_id: str,
        work_item: WorkInfo,
        status: JobStatus,
        run_owner: str,
        run_attempt_id: str,
        source: str,
        reason: str,
        *,
        audit_recorded: bool = False,
    ) -> None:
        scheduler_trace(
            "job_terminal_attempt_rejected",
            job_id=job_id,
            dag_id=work_item.dag_id,
            status=status.value,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
            reason=reason,
            source=source,
            **self._ha_trace_fields(),
        )
        if not audit_recorded:
            await self._record_audit(
                job_id=job_id,
                work_item=work_item,
                status=status,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                terminal_work_state=None,
                source=source,
                accepted=False,
                reject_reason=reason,
            )
        self._counter_callback(
            TERMINAL_EVENT_STALE_ATTEMPT_TOTAL,
            job_id=job_id,
            dag_id=work_item.dag_id,
            status=status.value,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
            source=source,
        )

    async def _record_audit(
        self,
        *,
        job_id: str,
        work_item: WorkInfo,
        status: JobStatus,
        run_owner: str,
        run_attempt_id: str,
        terminal_work_state: str | None,
        source: str,
        accepted: bool,
        reject_reason: str | None = None,
    ) -> None:
        try:
            await self.repository.record_job_attempt_terminal(
                job_id=job_id,
                job_name=work_item.name,
                dag_id=str(work_item.dag_id),
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                scheduler_lease_owner=self._scheduler_lease_owner,
                gateway_instance_id=self._gateway_instance_id,
                terminal_status=status.value,
                terminal_work_state=terminal_work_state,
                source=source,
                accepted=accepted,
                reject_reason=reject_reason,
            )
        except Exception as audit_error:
            scheduler_trace(
                "job_attempt_audit_failed",
                job_id=job_id,
                dag_id=work_item.dag_id,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                source=source,
                accepted=accepted,
                error=repr(audit_error),
                **self._ha_trace_fields(),
            )
            self.logger.warning(
                f"Failed to record terminal audit for attempt "
                f"{run_attempt_id}: {audit_error}"
            )

    def _trace_missing_attempt(
        self,
        job_id: str,
        work_item: WorkInfo,
        status: JobStatus,
        source: str,
    ) -> None:
        scheduler_trace(
            "job_terminal_attempt_rejected",
            job_id=job_id,
            dag_id=work_item.dag_id,
            status=status.value,
            reason="missing_attempt",
            source=source,
            **self._ha_trace_fields(),
        )
        self.logger.warning(
            f"Ignoring {status.value.lower()} event without run attempt: "
            f"job_id={job_id}"
        )

    def _ha_trace_fields(self) -> dict[str, str]:
        return {
            "gateway_instance_id": self._gateway_instance_id,
            "scheduler_lease_owner": self._scheduler_lease_owner,
        }

    @staticmethod
    def _failure_metadata(
        *, message: Any, runtime_env: Any, source: str
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {"failure_source": source}
        if message:
            metadata["error_message"] = str(message)
        if not isinstance(runtime_env, dict):
            return metadata

        error = runtime_env.get("error")
        if isinstance(error, dict):
            metadata["error"] = {
                key: error[key]
                for key in ("type", "message", "filename", "name", "line_no")
                if key in error
            }
        elif error:
            metadata["error"] = str(error)
        return metadata

    @staticmethod
    def _failure_allows_retry(runtime_env: Any) -> bool:
        if not isinstance(runtime_env, dict):
            return True
        error = runtime_env.get("error")
        return not (
            isinstance(error, dict)
            and error.get("type") in {"MaxTokensExceededError", "RepetitionError"}
        )
