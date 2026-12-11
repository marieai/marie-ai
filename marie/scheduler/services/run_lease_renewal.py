from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from marie.job.common import JobStatus
from marie.scheduler.util import executor_name
from marie.utils.scheduler_trace import scheduler_trace

if TYPE_CHECKING:
    from marie.job.common import JobInfoStorageClient
    from marie.logging_core.logger import MarieLogger
    from marie.scheduler.models import OwnedRunLease
    from marie.scheduler.repository import JobRepository
    from marie.state.semaphore_store import SemaphoreStore


RUN_LEASE_EXTEND_STALE_ATTEMPT_TOTAL = "run_lease_extend_stale_attempt_total"


async def run_lease_renewal_loop(
    *,
    is_running: Callable[[], bool],
    interval_seconds: float,
    renew_dag_ownership: Callable[[], Awaitable[None]],
    renew_attempts: Callable[[], Awaitable[None]],
    logger: MarieLogger,
) -> None:
    """Renew DAG ownership before its job attempts on each scheduler tick."""
    while is_running():
        started = time.monotonic()
        try:
            await renew_dag_ownership()
            await renew_attempts()
        except Exception as error:
            logger.error(f"Error renewing active run leases: {error}", exc_info=True)
        elapsed = time.monotonic() - started
        await asyncio.sleep(max(0.0, interval_seconds - elapsed))


@dataclass(kw_only=True, slots=True)
class RunLeaseRenewal:
    """Renew the current gateway's active attempts one database page at a time."""

    repository: JobRepository
    job_info_client: JobInfoStorageClient
    semaphore_store: SemaphoreStore
    owner: str
    ttl_seconds: int
    count_event: Callable[..., None]
    logger: MarieLogger
    ha_trace_fields: dict[str, str]

    async def renew_once(self) -> None:
        """Finish scanning owned attempts before pruning abandoned unknown markers."""
        started = time.perf_counter()
        unconfirmed = getattr(self.job_info_client, "unconfirmed_attempts", set())
        unseen = unconfirmed.copy()
        outcomes: Counter[str] = Counter()
        async for page in self.repository.run_lease_renewal_pages(
            self.owner, self.ttl_seconds
        ):
            results = await asyncio.gather(
                *(self._renew_one(row, unconfirmed, unseen) for row in page),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    outcomes["error"] += 1
                    self.logger.error(
                        f"Run lease renewal failed for one active job: {result}"
                    )
                else:
                    outcomes[result] += 1
        # A completed scan excludes attempts that have already been recovered or replaced.
        unconfirmed.difference_update(unseen)
        if not outcomes:
            return
        scheduler_trace(
            "run_lease_renewal_pass",
            active=sum(outcomes.values()),
            attempted=(
                outcomes["extended"]
                + outcomes["rejected"]
                + outcomes["attempt_mismatch"]
            ),
            extended=outcomes["extended"],
            rejected=outcomes["rejected"] + outcomes["attempt_mismatch"],
            missing_identity=outcomes["missing_identity"],
            missing_job_info=outcomes["missing_job_info"],
            not_running=outcomes["not_running"],
            missing_entrypoint=outcomes["missing_entrypoint"],
            semaphore_rejected=outcomes["semaphore_rejected"],
            foreign_owner=outcomes["foreign_owner"],
            dispatch_unknown=outcomes["dispatch_unknown"],
            errors=outcomes["error"],
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            **self.ha_trace_fields,
        )

    async def _renew_one(
        self, work_item: OwnedRunLease, unconfirmed: set[str], unseen: set[str]
    ) -> str:
        job_id = work_item.id
        run_owner = work_item.run_owner
        run_attempt_id = work_item.run_attempt_id
        if not run_owner or not run_attempt_id:
            return "missing_identity"
        if run_owner != self.owner:
            scheduler_trace(
                "run_lease_extend_rejected",
                job_id=job_id,
                dag_id=work_item.dag_id,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                reason="foreign_owner",
                **self.ha_trace_fields,
            )
            return "foreign_owner"

        unseen.discard(run_attempt_id)
        job_info = await self.job_info_client.get_info(job_id)
        if job_info is None:
            return "missing_job_info"
        if job_info.status not in (JobStatus.PENDING, JobStatus.RUNNING):
            return "not_running"
        if job_info.run_owner != run_owner or job_info.run_attempt_id != run_attempt_id:
            scheduler_trace(
                "run_lease_extend_rejected",
                job_id=job_id,
                dag_id=work_item.dag_id,
                status=job_info.status.value,
                run_owner=job_info.run_owner,
                run_attempt_id=job_info.run_attempt_id,
                reason="renewal_attempt_mismatch",
                **self.ha_trace_fields,
            )
            return "attempt_mismatch"

        if job_info.status == JobStatus.PENDING:
            if run_attempt_id in unconfirmed:
                await self.job_info_client.mark_dispatch_unknown(
                    job_id, (run_owner, run_attempt_id)
                )
                return "dispatch_unknown"
            if (getattr(job_info, 'runtime_env', None) or {}).get(
                "dispatch_unknown"
            ) is True:
                return "dispatch_unknown"
            entrypoint = work_item.entrypoint
            if not entrypoint:
                return "missing_entrypoint"
            semaphore_renewed = await asyncio.to_thread(
                self.semaphore_store.renew,
                executor_name(entrypoint),
                job_id,
                owner=job_id,
                run_attempt_id=run_attempt_id,
            )
            if not semaphore_renewed:
                scheduler_trace(
                    "scheduler_semaphore_renew_rejected",
                    job_id=job_id,
                    dag_id=work_item.dag_id,
                    status=job_info.status.value,
                    run_owner=run_owner,
                    run_attempt_id=run_attempt_id,
                    reason="pending_ticket_missing_or_stale",
                    **self.ha_trace_fields,
                )
                return "semaphore_rejected"

        extended = await self.repository.extend_run_lease(
            job_ids=[job_id],
            owner=run_owner,
            run_attempt_id=run_attempt_id,
            extend_seconds=self.ttl_seconds,
        )
        if job_id in extended:
            scheduler_trace(
                "run_lease_extended",
                job_id=job_id,
                dag_id=work_item.dag_id,
                run_owner=run_owner,
                run_attempt_id=run_attempt_id,
                source="renewal_loop",
                **self.ha_trace_fields,
            )
            return "extended"

        self.count_event(
            RUN_LEASE_EXTEND_STALE_ATTEMPT_TOTAL,
            job_id=job_id,
            dag_id=work_item.dag_id,
            status=job_info.status.value,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
            source="renewal_loop",
        )
        return "rejected"
