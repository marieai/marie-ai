from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from marie.job.common import DuplicateJobSubmissionError, JobStatus
from marie.job.dispatch_confirmation import (
    DispatchConfirmation,
    DispatchRejected,
    DispatchUnresolved,
)
from marie.scheduler.state import WorkState
from marie.scheduler.suspension import SuspensionStore
from marie.utils.scheduler_trace import scheduler_trace

if TYPE_CHECKING:
    from marie.job.job_manager import JobManager
    from marie.logging_core.logger import MarieLogger
    from marie.scheduler.models import WorkInfo

    from marie.scheduler.repository import JobRepository


@dataclass(kw_only=True, slots=True)
class AttemptHandoff:
    """Submit one scheduler attempt and wait for the supervisor's pre-send signal."""

    job: WorkInfo
    job_manager: JobManager
    repository: JobRepository
    logger: MarieLogger
    run_ttl_seconds: float
    run_owner: str | None
    run_attempt_id: str | None
    ha_trace_fields: dict[str, str]
    confirmation: DispatchConfirmation = field(
        default_factory=DispatchConfirmation, init=False
    )

    def _trace(self, event: str, **fields: Any) -> None:
        scheduler_trace(
            event,
            job_id=self.job.id,
            dag_id=self.job.dag_id,
            run_owner=self.run_owner,
            run_attempt_id=self.run_attempt_id,
            **self.ha_trace_fields,
            **fields,
        )

    async def enqueue(self, *, is_retry: bool | None) -> bool:
        """Return on confirmation or raise the disposition of an unconfirmed attempt."""
        self.logger.debug(f"Attempting to dispatch work item: {self.job.id}")
        entrypoint = self.job.data.get("metadata", {}).get("on")
        if not entrypoint:
            self._trace("gateway_dispatch_rejected", reason="missing_entrypoint")
            self.logger.error(
                f"The entrypoint 'on' is not defined in metadata for job {self.job.id}"
            )
            raise DispatchRejected("missing_entrypoint")

        timeout = max(0.1, float(self.run_ttl_seconds) - 1.0)
        try:
            started = time.perf_counter()
            self._trace(
                "gateway_dispatch_start", entrypoint=entrypoint, is_retry=is_retry
            )
            metadata = self.job.data.copy()
            if self.job._organization_id is not None:
                metadata['metadata'] = {
                    **metadata['metadata'],
                    'organization_id': str(self.job._organization_id),
                }
            if self.job.dag_id:
                metadata.update(dag_id=self.job.dag_id, node_task_id=self.job.id)
            if self.run_owner:
                metadata["run_owner"] = self.run_owner
            if self.run_attempt_id:
                metadata.update(
                    run_attempt_id=self.run_attempt_id,
                    run_lease_seconds=self.run_ttl_seconds,
                )
            if is_retry is None:
                is_retry = self.job.state in (WorkState.RETRY, WorkState.RETRY.value)

            await asyncio.wait_for(
                self._submit_and_confirm(entrypoint, metadata, bool(is_retry), started),
                timeout=timeout,
            )
            self.logger.debug(f"Dispatch confirmed for job: {self.job.id}")
            return True
        except asyncio.TimeoutError as error:
            self._trace(
                "gateway_dispatch_timeout",
                entrypoint=entrypoint,
                timeout_seconds=timeout,
            )
            self.logger.error(
                f"Timeout waiting for dispatch confirmation for job {self.job.id}"
            )
            if not self.confirmation.handed_off:
                raise DispatchRejected("dispatch_timeout") from error
            return await self._await_late_confirmation(error)
        except DispatchUnresolved:
            raise
        except asyncio.CancelledError:
            if self.confirmation.handed_off and not self.confirmation.is_set():
                await self._mark_unknown()
            raise
        except Exception as error:
            self._trace(
                "gateway_dispatch_failed", entrypoint=entrypoint, error=repr(error)
            )
            self.logger.error(
                f"Failed to dispatch job {self.job.id}: {error}", exc_info=True
            )
            if self.confirmation.handed_off and not isinstance(error, DispatchRejected):
                await self._mark_unknown()
                raise DispatchUnresolved(str(error)) from error
            raise DispatchRejected(str(error)) from error

    async def _submit_and_confirm(
        self, entrypoint: str, metadata: dict[str, Any], is_retry: bool, started: float
    ) -> None:
        try:
            await self._submit(entrypoint, metadata, is_retry)
        except DuplicateJobSubmissionError:
            if self.run_owner and self.run_attempt_id:
                existing = await self.job_manager.job_info_client().get_info(
                    self.job.id
                )
                if existing and (existing.run_owner, existing.run_attempt_id) == (
                    self.run_owner,
                    self.run_attempt_id,
                ):
                    raise DispatchUnresolved("attempt_already_submitted")
                status = existing.status if existing else None
            else:
                status = await self.job_manager.get_job_status(self.job.id)
            if status is None:
                raise
            predecessor = None
            if not status.is_attempt_terminal():
                predecessor = await self._suspended_runtime_predecessor()
                if predecessor is None:
                    raise
            self.logger.info(
                "Replaying admitted job %s over previous runtime status %s",
                self.job.id,
                status.value,
            )
            self._trace(
                "gateway_dispatch_terminal_replay",
                entrypoint=entrypoint,
                previous_status=status.value,
            )
            await self._submit(entrypoint, metadata, True, predecessor)

        self.confirmation.handed_off = True
        self._trace("gateway_dispatch_submitted", entrypoint=entrypoint)
        await self.confirmation.admitted()
        self._trace(
            "gateway_dispatch_confirmed",
            entrypoint=entrypoint,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def _submit(
        self,
        entrypoint: str,
        metadata: dict[str, Any],
        is_retry: bool,
        predecessor: tuple[str, str] | None = None,
    ) -> None:
        # Both the initial submission and a duplicate replay must still own the attempt.
        if self.run_owner and self.run_attempt_id:
            self.confirmation.admission = await self.repository.dispatch_admission(
                self.job.id, self.run_owner, self.run_attempt_id
            )
            if self.confirmation.admission is None:
                raise DispatchUnresolved("dag_or_attempt_lease_lost")
        conditional = (
            {"expected_previous_attempt": predecessor}
            if predecessor is not None
            else {}
        )
        await self.job_manager.submit_job(
            entrypoint=entrypoint,
            submission_id=self.job.id,
            metadata=metadata,
            confirmation_event=self.confirmation,
            is_retry=is_retry,
            run_owner=self.run_owner,
            run_attempt_id=self.run_attempt_id,
            **conditional,
        )

    async def _suspended_runtime_predecessor(self) -> tuple[str, str] | None:
        if not self.run_owner or not self.run_attempt_id:
            return None
        previous = await self.job_manager.job_info_client().get_info(self.job.id)
        if previous is None or not previous.run_owner or not previous.run_attempt_id:
            return None
        predecessor = (previous.run_owner, previous.run_attempt_id)
        if predecessor == (self.run_owner, self.run_attempt_id):
            return None
        async with self.repository._pool.acquire() as conn:
            current = await conn.fetchval(
                """SELECT EXISTS(SELECT FROM marie_scheduler.job
                WHERE id=%s AND state='active' AND run_owner=%s AND run_attempt_id=%s
                AND run_lease_expires_at > clock_timestamp())""",
                self.job.id,
                self.run_owner,
                self.run_attempt_id,
            )
        if not current:
            return None
        receipt = await SuspensionStore(self.repository._pool).receipt(
            self.job.id, run_owner=predecessor[0], run_attempt_id=predecessor[1]
        )
        return predecessor if receipt is not None else None

    async def _mark_unknown(self) -> JobStatus | None:
        if not self.run_owner or not self.run_attempt_id:
            return None
        return await self.job_manager.job_info_client().mark_dispatch_unknown(
            self.job.id, (self.run_owner, self.run_attempt_id)
        )

    async def _await_late_confirmation(self, error: asyncio.TimeoutError) -> bool:
        if not self.confirmation.is_set() and self.run_owner and self.run_attempt_id:
            status = await self._mark_unknown()
            if self.confirmation.is_set():
                await self.confirmation.admitted()
                return True
            if status == JobStatus.RUNNING or (status and status.is_attempt_terminal()):
                return True
            if status is None:
                raise DispatchUnresolved("attempt_replaced") from error
        try:
            await asyncio.wait_for(
                self.confirmation.admitted(), timeout=self.run_ttl_seconds
            )
        except asyncio.TimeoutError as late_error:
            raise DispatchUnresolved("dispatch_timeout") from late_error
        return True
