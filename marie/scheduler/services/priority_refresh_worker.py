from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from marie.logging_core.logger import MarieLogger
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.services.dag_submission_service import DagSubmissionService
from marie.scheduler.services.scheduler_runtime import SchedulerRuntime
from marie.utils.scheduler_trace import scheduler_trace


class _RefreshSettings(Protocol):
    priority_refresh_enabled: bool
    priority_refresh_interval: int
    priority_refresh_interval_seconds: float
    priority_refresh_timeout_seconds: float
    priority_refresh_hydrate_limit: int
    sla_warning_top_n: int


@dataclass(frozen=True, slots=True)
class PriorityRefreshResult:
    refresh_id: int
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class PriorityRefreshWorker:
    """Coalesce priority refresh requests and update frontier ordering and SLA reports."""

    def __init__(
        self, settings: _RefreshSettings, frontier: MemoryFrontier, logger: MarieLogger
    ) -> None:
        self.settings = settings
        self.frontier = frontier
        self.logger = logger
        self._sequence = 0
        self._pending = asyncio.Event()
        self._source = "startup"
        self._refreshing = False
        self._next_refresh_at = (
            time.monotonic() + self.settings.priority_refresh_interval_seconds
            if self.settings.priority_refresh_enabled
            else float("inf")
        )

    @property
    def due_in(self) -> float:
        """Return the maximum time the dispatch poll can sleep before a refresh is due."""
        return max(0.0, self._next_refresh_at - time.monotonic())

    def request_if_due(self, submission_count: int) -> None:
        if self.settings.priority_refresh_enabled and self.due_in == 0:
            scheduler_trace(
                "scheduler_priority_refresh_due",
                source="scheduler_loop",
                submission_count=submission_count,
                refresh_interval_seconds=self.settings.priority_refresh_interval_seconds,
            )
            self.request("scheduler_loop", submission_count)

    def start(
        self,
        runtime: SchedulerRuntime,
        dag_service: DAGManagementService,
        submissions: DagSubmissionService,
        is_running: Callable[[], bool],
    ) -> None:
        """Run against the services opened for this scheduler start."""
        self._pending.clear()
        runtime.create_task(
            self.run(dag_service, submissions, is_running),
            name="scheduler-priority-refresh",
        )

    async def on_submission(self, submission_count: int) -> None:
        if not self.settings.priority_refresh_enabled:
            return
        refresh_interval = self.settings.priority_refresh_interval
        if submission_count % refresh_interval == 0:
            due_in = self.due_in
            if due_in == 0:
                self.request("submission", submission_count)
            self.logger.info(
                f"Requested job priority refresh after {submission_count} submissions "
                f"(interval: {refresh_interval}, due_in={due_in:.3f}s)"
            )

    def request(self, source: str, submission_count: int) -> None:
        """Queue at most one additional priority refresh."""
        if not self.settings.priority_refresh_enabled:
            return
        already_pending = self._pending.is_set()
        self._source = source
        self._pending.set()
        self._next_refresh_at = (
            time.monotonic() + self.settings.priority_refresh_interval_seconds
        )
        scheduler_trace(
            "scheduler_priority_refresh_requested",
            source=source,
            coalesced=already_pending,
            refresh_running=self._refreshing,
            submission_count=submission_count,
        )

    async def run(
        self,
        dag_service: DAGManagementService,
        submissions: DagSubmissionService,
        is_running: Callable[[], bool],
    ) -> None:
        """Run bounded priority refreshes outside the dispatch loop."""
        while is_running():
            try:
                await self._pending.wait()
                self._pending.clear()
                source = self._source
                refresh_started = time.perf_counter()
                self._refreshing = True
                try:
                    result = await asyncio.wait_for(
                        self.refresh(dag_service, submissions, source=source),
                        timeout=self.settings.priority_refresh_timeout_seconds,
                    )
                    if result.succeeded:
                        scheduler_trace(
                            "scheduler_priority_refresh_completed",
                            source=source,
                            refresh_id=result.refresh_id,
                            submission_count=submissions.submission_count,
                            refresh_interval_seconds=self.settings.priority_refresh_interval_seconds,
                            elapsed_ms=(time.perf_counter() - refresh_started) * 1000.0,
                        )
                    else:
                        scheduler_trace(
                            "scheduler_priority_refresh_failed",
                            source=source,
                            refresh_id=result.refresh_id,
                            submission_count=submissions.submission_count,
                            elapsed_ms=(time.perf_counter() - refresh_started) * 1000.0,
                            error=result.error,
                        )
                        self.logger.error(
                            f"Failed to refresh job priorities: {result.error}"
                        )
                except asyncio.TimeoutError:
                    scheduler_trace(
                        "scheduler_priority_refresh_failed",
                        source=source,
                        submission_count=submissions.submission_count,
                        elapsed_ms=(time.perf_counter() - refresh_started) * 1000.0,
                        error="timeout",
                        timeout_seconds=self.settings.priority_refresh_timeout_seconds,
                    )
                    self.logger.warning(
                        "Priority refresh timed out after %.1fs",
                        self.settings.priority_refresh_timeout_seconds,
                    )
                finally:
                    self._refreshing = False
            except asyncio.CancelledError:
                break

    async def refresh(
        self,
        dag_service: DAGManagementService,
        submissions: DagSubmissionService,
        *,
        source: str,
    ) -> PriorityRefreshResult:
        """Sync DB priority edits into memory and log current SLA pressure."""
        self._sequence += 1
        refresh_id = self._sequence
        scheduler_trace(
            "scheduler_priority_refresh_start",
            source=source,
            refresh_id=refresh_id,
            submission_count=submissions.submission_count,
            hydrate_missing_limit=self.settings.priority_refresh_hydrate_limit,
        )
        try:
            phase_started = time.perf_counter()
            scheduler_trace(
                "scheduler_priority_refresh_frontier_start",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
                hydrate_missing_limit=self.settings.priority_refresh_hydrate_limit,
            )
            refresh_stats = await dag_service.refresh_frontier_priorities(
                hydrate_missing_limit=self.settings.priority_refresh_hydrate_limit,
                refresh_id=refresh_id,
                source=source,
            )
            scheduler_trace(
                "scheduler_priority_refresh_frontier_done",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
                elapsed_ms=(time.perf_counter() - phase_started) * 1000.0,
                tracked=refresh_stats.get("tracked", 0),
                fetched=refresh_stats.get("fetched", 0),
                changed=refresh_stats.get("changed", 0),
                hydrated_missing=refresh_stats.get("hydrated_missing", 0),
            )

            phase_started = time.perf_counter()
            scheduler_trace(
                "scheduler_priority_refresh_ready_ordering_start",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
            )
            await self.frontier.refresh_ready_ordering()
            scheduler_trace(
                "scheduler_priority_refresh_ready_ordering_done",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
                elapsed_ms=(time.perf_counter() - phase_started) * 1000.0,
            )
            self._next_refresh_at = (
                time.monotonic() + self.settings.priority_refresh_interval_seconds
            )

            phase_started = time.perf_counter()
            scheduler_trace(
                "scheduler_priority_refresh_summary_start",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
                top_n=self.settings.sla_warning_top_n,
            )
            frontier_summary = await self.frontier.priority_refresh_summary(
                top_n=self.settings.sla_warning_top_n
            )
            sla_summary = frontier_summary.get("sla", {})
            scheduler_trace(
                "scheduler_priority_refresh_summary_done",
                source=source,
                refresh_id=refresh_id,
                submission_count=submissions.submission_count,
                elapsed_ms=(time.perf_counter() - phase_started) * 1000.0,
                frontier_jobs=frontier_summary.get("totals", {}).get("jobs", 0),
                frontier_dags=frontier_summary.get("totals", {}).get("dags", 0),
                ready=frontier_summary.get("totals", {}).get("ready", 0),
                blocked=frontier_summary.get("totals", {}).get("blocked", 0),
                soft_missed=sla_summary.get("soft_missed", 0),
                hard_missed=sla_summary.get("hard_missed", 0),
                highest_bucket=sla_summary.get("highest_bucket", 0),
            )
            if not sla_summary:
                self.logger.info(
                    "[SLA] Refresh checkpoint: "
                    f"db_tracked={refresh_stats.get('tracked', 0)}, "
                    f"db_fetched={refresh_stats.get('fetched', 0)}, "
                    f"changed={refresh_stats.get('changed', 0)}, "
                    f"hydrated_missing={refresh_stats.get('hydrated_missing', 0)}, "
                    "no frontier-tracked jobs"
                )
                return PriorityRefreshResult(refresh_id=refresh_id)

            self.logger.info(
                "[SLA] Refresh checkpoint: "
                f"db_tracked={refresh_stats.get('tracked', 0)}, "
                f"db_fetched={refresh_stats.get('fetched', 0)}, "
                f"changed={refresh_stats.get('changed', 0)}, "
                f"hydrated_missing={refresh_stats.get('hydrated_missing', 0)}, "
                f"frontier_tracked={sla_summary.get('tracked', 0)}, "
                f"approaching={sla_summary.get('approaching_soft', 0)}, "
                f"soft_missed={sla_summary.get('soft_missed', 0)}, "
                f"hard_missed={sla_summary.get('hard_missed', 0)}, "
                f"highest_bucket={sla_summary.get('highest_bucket', 0)}"
            )
            top_urgent = sla_summary.get("top_urgent", [])
            if top_urgent:
                self.logger.warning(f"[SLA] Top urgent jobs: {top_urgent}")
            hard_missed = int(sla_summary.get("hard_missed", 0))
            if hard_missed > 0:
                self.logger.warning(
                    f"[SLA] {hard_missed} jobs have missed hard SLA; "
                    "planner ranking continues to prefer them"
                )
            return PriorityRefreshResult(refresh_id=refresh_id)
        except Exception as e:
            return PriorityRefreshResult(
                refresh_id=refresh_id,
                error=str(e),
            )
