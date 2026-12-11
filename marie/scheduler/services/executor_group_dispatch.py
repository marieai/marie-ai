from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

from marie.scheduler.services.executor_slot_reservation import (
    SemaphoreReservationStatus,
)
from marie.utils.scheduler_trace import scheduler_trace

if TYPE_CHECKING:
    from marie.logging_core.logger import MarieLogger
    from marie.scheduler.memory_frontier import MemoryFrontier
    from marie.scheduler.models import WorkInfo
    from marie.scheduler.repository import JobRepository
    from marie.state.semaphore_store import SemaphoreStore


@dataclass(slots=True, kw_only=True)
class ExecutorGroupDispatcher:
    """Dispatch leased jobs in executor groups using the current cycle's resources."""

    repository: JobRepository
    frontier: MemoryFrontier
    semaphore_store: SemaphoreStore
    logger: MarieLogger
    lease_owner: str
    ticket_ttl: int
    collision_counts: dict[str, int]
    reserve_slots: Callable[
        [str, list[WorkInfo], dict[str, str]],
        Awaitable[dict[str, SemaphoreReservationStatus]],
    ]
    release_lease: Callable[[list[str]], Awaitable[set[str]]]
    activate: Callable[[list[str], dict[str, str]], Awaitable[dict[str, str]]]
    register_handoffs: Callable[[str, list[WorkInfo], dict[str, str]], int]

    async def dispatch(
        self,
        executor: str,
        jobs: list[WorkInfo],
        slots_by_executor: dict[str, int],
        slots_before_by_job: dict[str, int],
    ) -> int:
        """Reserve tickets, activate their attempts, and return the handoff count."""
        run_attempt_ids = {job.id: str(uuid4()) for job in jobs}
        statuses = await self.reserve_slots(executor, jobs, run_attempt_ids)
        rejected = [
            job.id
            for job in jobs
            if statuses.get(job.id)
            not in (
                SemaphoreReservationStatus.RESERVED,
                SemaphoreReservationStatus.TICKET_EXISTS,
            )
        ]
        if rejected:
            await self.release_lease(rejected)
            for job_id in rejected:
                await self.frontier.release_lease_local(job_id)

        reserved = []
        for job in jobs:
            status = statuses.get(job.id, SemaphoreReservationStatus.CONTENTION)
            if status != SemaphoreReservationStatus.TICKET_EXISTS:
                self.collision_counts.pop(job.id, None)
            if status == SemaphoreReservationStatus.RESERVED:
                scheduler_trace(
                    "slot_reserved",
                    job_id=job.id,
                    dag_id=job.dag_id,
                    executor=executor,
                    owner=job.id,
                    slots_before=slots_before_by_job.get(job.id),
                    ttl_seconds=self.ticket_ttl,
                )
                reserved.append(job)
                continue

            scheduler_trace(
                "slot_unavailable",
                job_id=job.id,
                dag_id=job.dag_id,
                executor=executor,
                reason=status.value,
                slots_by_executor=dict(slots_by_executor),
            )
            self.logger.warning(
                f"[WORK_DIST] Semaphore reservation rejected for "
                f"executor={executor}, job={job.id}, reason={status.value}; "
                f"slots_by_executor={slots_by_executor}"
            )
            if status == SemaphoreReservationStatus.TICKET_EXISTS:
                await self._defer_ticket_collision(executor, job)

        if not reserved:
            return 0

        reserved_attempt_ids = {job.id: run_attempt_ids[job.id] for job in reserved}
        try:
            attempts = await self.activate(
                [job.id for job in reserved], reserved_attempt_ids
            )
        except Exception as error:
            attempts = {}
            self.logger.error(
                f"[WORK_DIST] DB activation failed for executor={executor}: {error}",
                exc_info=True,
            )

        # Register every activated attempt before cleanup can suspend or fail.
        launched = self.register_handoffs(executor, reserved, attempts)
        for job in reserved:
            if job.id not in attempts:
                await self._release_unactivated(executor, job, run_attempt_ids[job.id])
        return launched

    async def _defer_ticket_collision(self, executor: str, job: WorkInfo) -> None:
        count = self.collision_counts.get(job.id, 0) + 1
        self.collision_counts[job.id] = count
        base_delay = min(30.0, 2.0 ** min(count - 1, 5))
        delay = min(30.0, base_delay * random.uniform(0.8, 1.2))
        deferred = await self.repository.defer_leased_job(
            job_id=job.id, owner=self.lease_owner, delay_seconds=delay
        )
        if deferred:
            job.start_after = datetime.now(timezone.utc) + timedelta(seconds=delay)
            scheduler_trace(
                "slot_ticket_conflict_deferred",
                job_id=job.id,
                dag_id=job.dag_id,
                executor=executor,
                delay_seconds=delay,
                collision_count=count,
            )
        else:
            await self.release_lease([job.id])
        await self.frontier.release_lease_local(job.id)

    async def _release_unactivated(
        self, executor: str, job: WorkInfo, run_attempt_id: str
    ) -> None:
        scheduler_trace(
            "job_db_activate_failed",
            job_id=job.id,
            dag_id=job.dag_id,
            executor=executor,
            run_owner=self.lease_owner,
        )
        try:
            await self.release_lease([job.id])
        except Exception:
            self.logger.exception("Failed to release acquisition lease for %s", job.id)
        await self.frontier.release_lease_local(job.id)
        try:
            await asyncio.to_thread(
                self.semaphore_store.release,
                executor,
                job.id,
                owner=job.id,
                run_attempt_id=run_attempt_id,
            )
        except Exception:
            self.logger.exception("Failed to release reservation for %s", job.id)
