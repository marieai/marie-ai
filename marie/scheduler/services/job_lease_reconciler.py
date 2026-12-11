from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from marie.scheduler.state import WorkState
from marie.utils.scheduler_trace import scheduler_trace

if TYPE_CHECKING:
    from marie.logging_core.logger import MarieLogger
    from marie.scheduler.memory_frontier import MemoryFrontier
    from marie.scheduler.models import WorkInfo
    from marie.scheduler.repository import JobRepository
    from marie.scheduler.services.dag_management_service import DAGManagementService


PEER_LEASE_RECHECK_SECONDS = 0.025  # bound the delay if the peer releases early


@dataclass(kw_only=True, slots=True)
class JobLeaseReconciler:
    """Repair local scheduler state after PostgreSQL grants only part of a batch."""

    repository: JobRepository
    frontier: MemoryFrontier
    dag_service: DAGManagementService
    job_cache: dict[str, WorkInfo]
    lease_owner: str
    notify: Callable[[], Awaitable[bool]]
    logger: MarieLogger

    async def reconcile_observed(
        self, wi: WorkInfo, db_wi: WorkInfo | None, *, context: str
    ) -> bool:
        """Apply a successful database observation to the local frontier."""
        if db_wi is None:
            await self._evict_missing_db_work_item(wi, context=context)
            return True

        state = db_wi.state
        trace_name = (
            "control_flow_db_lease_miss_reconciled"
            if context == "control_flow"
            else "db_lease_miss_reconciled"
        )
        scheduler_trace(
            trace_name,
            job_id=wi.id,
            dag_id=wi.dag_id,
            db_state=state.value if isinstance(state, WorkState) else str(state),
            context=context,
        )

        if state == WorkState.ACTIVE:
            if await self.frontier.update_job_state(
                wi.id,
                state,
                run_owner=db_wi.run_owner,
                run_attempt_id=db_wi.run_attempt_id,
            ):
                self.job_cache[wi.id] = db_wi
                await self.frontier.release_lease_local(wi.id)
            return True
        if state in (WorkState.CREATED, WorkState.RETRY):
            observed = db_wi._observed_acquisition_lease
            if observed and observed[0] != self.lease_owner:
                delay = min(PEER_LEASE_RECHECK_SECONDS, observed[1] - time.monotonic())
                if delay > 0:
                    if await self.frontier.defer_peer_lease_recheck(wi, delay):
                        wi.start_after = db_wi.start_after
                        self.job_cache[wi.id] = db_wi
                    return False
            wi.start_after = db_wi.start_after
        self.job_cache[wi.id] = db_wi

        if state == WorkState.COMPLETED:
            await self.frontier.on_job_completed(wi.id)
            return True
        if state == WorkState.SKIPPED:
            await self.frontier.on_job_skipped(wi.id)
            return True
        if state in (WorkState.FAILED, WorkState.EXPIRED):
            await self.frontier.on_job_failed(wi.id)
            return True
        if state == WorkState.CANCELLED:
            await self.frontier.on_job_cancelled(wi.id)
            return True
        if state == WorkState.SUSPENDED:
            await self.frontier.update_job_state(wi.id, state)
            await self.frontier.release_lease_local(wi.id)
            return True

        await self.frontier.release_lease_local(wi.id)
        return False

    async def _evict_missing_db_work_item(self, wi: WorkInfo, *, context: str) -> None:
        self.job_cache.pop(wi.id, None)
        reason = f"{context}: work item {wi.id} missing from database"
        self.logger.warning(
            f"[WORK_DIST] Evicting stale in-memory work item {wi.id} "
            f"(dag_id={wi.dag_id}, context={context}); database row is missing"
        )
        scheduler_trace(
            "db_missing_work_item_evicted",
            job_id=wi.id,
            dag_id=wi.dag_id,
            context=context,
        )

        if wi.dag_id:
            await self.dag_service.evict_dag(wi.dag_id, reason)
        else:
            await self.frontier.on_job_cancelled(wi.id)

        await self.notify()

    async def read_misses(self, missed: list[WorkInfo]) -> dict[str, WorkInfo] | None:
        """Return observed rows, or None if the read failed and local claims were released."""
        if not missed:
            return {}
        try:
            return await self.repository.get_jobs_by_ids([wi.id for wi in missed])
        except Exception:
            self.logger.exception(
                "Could not read %d jobs after a partial lease", len(missed)
            )
            for wi in missed:
                await self.frontier.release_lease_local(wi.id)
            return None

    async def reconcile_shortfall(
        self, selected_wis: list[WorkInfo], leased_ids: set[str]
    ) -> int:
        """Reconcile executor misses, removing evicted siblings from leased_ids."""
        reconciled = 0
        evicted_dag_ids: set[str] = set()
        missed = [wi for wi in selected_wis if wi.id not in leased_ids]
        rows = await self.read_misses(missed)
        if rows is None:
            return 0

        for wi in missed:
            db_wi = rows.get(wi.id)
            reconciled += int(
                await self.reconcile_observed(wi, db_wi, context="dispatch_shortfall")
            )
            if db_wi is None and wi.dag_id:
                evicted_dag_ids.add(wi.dag_id)

        if evicted_dag_ids and leased_ids:
            stale_leased_ids = [
                wi.id
                for wi in selected_wis
                if wi.id in leased_ids and wi.dag_id in evicted_dag_ids
            ]
            if stale_leased_ids:
                try:
                    await self.repository.release_lease(
                        job_ids=stale_leased_ids, owner=self.lease_owner
                    )
                except Exception as exc:
                    self.logger.error(
                        f"[WORK_DIST] Failed to release leased jobs from evicted DAGs "
                        f"{sorted(evicted_dag_ids)}: {exc}",
                        exc_info=True,
                    )
                leased_ids.difference_update(stale_leased_ids)

        return reconciled
