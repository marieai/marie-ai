import asyncio
import heapq
import time
from collections import defaultdict
from copy import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, NamedTuple, Optional

from marie.logging_core.predefined import default_logger as logger
from marie.query_planner.base import QueryPlan
from marie.scheduler.models import WorkInfo
from marie.scheduler.sla import (
    DEFAULT_INTERVAL_SECONDS,
    compute_sla_priority_bucket,
    summarize_sla_work_items,
)
from marie.scheduler.state import WorkState, is_terminal_state
from marie.scheduler.util import executor_name, is_control_flow_entrypoint

DEFAULT_RETRY_DELAY_SECONDS = 2
_COOPERATIVE_BATCH_SIZE = 256


class ReadyEntry(NamedTuple):
    # Field order defines the frontier's static approximation of planner ordering.
    key: tuple[int, int, int, int]  # (-priority, -sla_bucket, control_rank, -job_level)
    added_at: float  # monotonic timestamp when first ready
    seq: int  # FIFO tie-breaker
    ver: int  # version to invalidate stale entries
    jid: str  # job id


class ReadyCapture(NamedTuple):
    """Bounded ready capture and coverage counts for one selection cycle."""

    jobs: list[WorkInfo]
    dag_remaining: dict[str, int]
    eligible_by_executor: dict[str, int]
    captured_by_executor: dict[str, int]
    eligible_by_dag: dict[str, int]
    captured_by_dag: dict[str, int]
    ready_heap_entries: int
    ready_set_entries: int
    stale_heap_entries: int


_ReverseReadyEntry = tuple[int, int, int, int, float, int, ReadyEntry]


def _offer_bounded(
    heap: list[_ReverseReadyEntry], entry: ReadyEntry, limit: int
) -> None:
    if limit <= 0:
        return

    reverse_entry = (
        -entry.key[0],
        -entry.key[1],
        -entry.key[2],
        -entry.key[3],
        -entry.added_at,
        -entry.seq,
        entry,
    )
    if len(heap) < limit:
        heapq.heappush(heap, reverse_entry)
    elif entry < heap[0][-1]:
        heapq.heapreplace(heap, reverse_entry)


def _allocate_capture_quotas(weights: dict[str, int], budget: int) -> dict[str, int]:
    positive = {key: weight for key, weight in weights.items() if weight > 0}
    if not positive or budget <= 0:
        return {}

    if budget < len(positive):
        keys = sorted(positive, key=lambda key: (-positive[key], key))[:budget]
        return {key: 1 for key in keys}

    total_weight = sum(positive.values())
    quotas = {
        key: max(1, budget * weight // total_weight) for key, weight in positive.items()
    }
    used = sum(quotas.values())

    if used > budget:
        for key in sorted(quotas, key=lambda item: (quotas[item], item), reverse=True):
            while used > budget and quotas[key] > 1:
                quotas[key] -= 1
                used -= 1

    remainders = sorted(
        positive,
        key=lambda key: (-(budget * positive[key] % total_weight), key),
    )
    for key in remainders:
        if used >= budget:
            break
        quotas[key] += 1
        used += 1

    return quotas


class MemoryFrontier:
    """
    In-memory DAG frontier with:
      - Global ready pool (priority + age fairness) using a min-heap
      - Atomic peek/take (asyncio.Lock)
      - Soft-leases to avoid duplicate scheduling within this process
    """

    def __init__(
        self,
        *,
        higher_priority_wins: bool = True,
        default_lease_ttl: float = 5.0,
        sla_priority_interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
    ):
        # Job graph / indices
        self.jobs_by_id: dict[str, WorkInfo] = {}
        self.dag_nodes: dict[str, set[str]] = defaultdict(set)
        self.dependents: dict[str, list[str]] = defaultdict(list)  # parent -> children
        self.parents: dict[str, list[str]] = defaultdict(list)  # child -> parents
        self.unmet_count: dict[str, int] = defaultdict(int)

        # Keep this aligned with the planner's static sort factors.
        self._ready_heap: list[ReadyEntry] = []

        self._ready_set: set[str] = set()  # fast membership / lazy deletion
        self._added_at: dict[str, float] = {}  # first time job became ready
        self._seq = 0  # tie breaker to keep heap stable
        self._ver: dict[str, int] = defaultdict(int)

        # Soft leases: job_id -> unix expiry seconds
        self.leased_until: dict[str, float] = {}

        self.higher_priority_wins = higher_priority_wins
        self.default_lease_ttl = float(default_lease_ttl)
        self.sla_priority_interval_seconds = max(1, int(sla_priority_interval_seconds))

        self._lock = asyncio.Lock()
        self._now = time.monotonic

    def _priority_key(self, wi: WorkInfo) -> tuple[int, int, int, int]:
        """Approximate planner ordering with static frontier-local factors.

        Control-flow nodes are intentionally ranked after real executor work for
        equal priority/SLA so new DAG wrappers do not starve already-ready leaf
        work under sustained submission.
        """
        priority = int(wi.priority)
        sla_bucket = compute_sla_priority_bucket(
            datetime.now(timezone.utc),
            wi.soft_sla,
            wi.hard_sla,
            interval_seconds=self.sla_priority_interval_seconds,
        )
        level = int(wi.job_level)
        priority_key = -priority if self.higher_priority_wins else priority
        entrypoint = self._entrypoint(wi)
        control_rank = 1 if is_control_flow_entrypoint(entrypoint) else 0
        return (priority_key, -sla_bucket, control_rank, -level)

    def _push_ready(self, wi: WorkInfo) -> None:
        # Always bump version when (re)adding to ready
        self._ver[wi.id] += 1
        v = self._ver[wi.id]
        self._ready_set.add(wi.id)
        if wi.id not in self._added_at:
            self._added_at[wi.id] = self._now()
        self._seq += 1
        heapq.heappush(
            self._ready_heap,
            ReadyEntry(
                self._priority_key(wi), self._added_at[wi.id], self._seq, v, wi.id
            ),
        )

    async def _rebuild_ready_heap_locked(self) -> None:
        rebuilt: list[ReadyEntry] = []
        versions: dict[str, int] = {}
        added_at_updates: dict[str, float] = {}
        missing: list[str] = []
        sequence = self._seq

        for index, jid in enumerate(self._ready_set, start=1):
            if index % _COOPERATIVE_BATCH_SIZE == 0:
                await asyncio.sleep(0)

            wi = self.jobs_by_id.get(jid)
            if wi is None:
                missing.append(jid)
                continue

            version = self._ver.get(jid, 0) + 1
            added_at = self._added_at.get(jid)
            if added_at is None:
                added_at = self._now()
                added_at_updates[jid] = added_at
            sequence += 1
            versions[jid] = version
            rebuilt.append(
                ReadyEntry(
                    self._priority_key(wi),
                    added_at,
                    sequence,
                    version,
                    jid,
                )
            )

        await asyncio.to_thread(heapq.heapify, rebuilt)
        self._ready_set.difference_update(missing)
        self._ver.update(versions)
        self._added_at.update(added_at_updates)
        self._seq = sequence
        self._ready_heap = rebuilt

    def _entry_is_current(self, entry: ReadyEntry) -> bool:
        return self._ver.get(entry.jid, 0) == entry.ver

    def _remove_from_ready_set(self, job_id: str) -> None:
        self._ready_set.discard(job_id)

    @staticmethod
    def _is_schedulable_state(state: Any) -> bool:
        if state is None:
            return True
        if isinstance(state, WorkState):
            return state in (WorkState.CREATED, WorkState.RETRY)
        if isinstance(state, str):
            try:
                return WorkState(state.lower()) in (WorkState.CREATED, WorkState.RETRY)
            except ValueError:
                return False
        return False

    def _still_ready(self, job_id: str) -> bool:
        if job_id not in self.jobs_by_id:
            return False
        wi = self.jobs_by_id[job_id]
        if not self._is_schedulable_state(wi.state):
            return False
        if self.unmet_count.get(job_id, 1) != 0:
            return False
        if job_id not in self._ready_set:
            return False
        # Check start_after time (for retry delays)
        if wi.start_after and wi.start_after > datetime.now(timezone.utc):
            return False
        # if soft-leased and not expired, don't expose it
        if job_id in self.leased_until and self.leased_until[job_id] > self._now():
            return False
        return True

    @staticmethod
    def _entrypoint(wi: WorkInfo) -> str:
        md = {}
        if isinstance(wi.data, dict):
            md = (
                wi.data.get("metadata", {})
                if isinstance(wi.data.get("metadata", {}), dict)
                else {}
            )
        return md.get("on", "")

    async def add_dag(self, dag: "QueryPlan", nodes: list[WorkInfo]) -> None:
        """Adds a new DAG to the frontier, building the dependency graph."""
        async with self._lock:
            # Build graph + unmet dependency counts
            for wi in nodes:
                self.jobs_by_id[wi.id] = wi
                self.dag_nodes[wi.dag_id].add(wi.id)
                deps = wi.dependencies or []
                self.unmet_count[wi.id] = len(deps)
                for d in deps:
                    self.dependents[d].append(wi.id)  # parent -> child
                    self.parents[wi.id].append(d)  # child  -> parent

            # Seed roots into ready heap
            for wi in nodes:
                if self.unmet_count[wi.id] == 0:
                    self._push_ready(wi)

    async def get_jobs_by_dag_id(self, dag_id: str) -> list[WorkInfo]:
        """
        Returns all WorkInfo objects associated with a given DAG ID.
        """
        async with self._lock:
            node_ids = self.dag_nodes.get(dag_id, set())
            return [
                self.jobs_by_id[job_id]
                for job_id in node_ids
                if job_id in self.jobs_by_id
            ]

    async def update_job_state(
        self,
        job_id: str,
        state: WorkState,
        *,
        run_owner: str | None = None,
        run_attempt_id: str | None = None,
    ) -> bool:
        """Updates the state of a single job in the frontier."""
        async with self._lock:
            if job_id in self.jobs_by_id:
                resident = self.jobs_by_id[job_id]
                if state == WorkState.ACTIVE and run_attempt_id is not None:
                    if (
                        resident.state == WorkState.ACTIVE
                        and resident.run_attempt_id not in (None, run_attempt_id)
                    ):
                        return False
                    resident.run_owner = run_owner
                    resident.run_attempt_id = run_attempt_id
                resident.state = state
                return True
            logger.warning(
                f"Job with id {job_id} not found in memory frontier for state update."
            )
            return False

    async def on_job_suspended(self, job_id: str, run_attempt_id: str) -> bool:
        """Forget an ended attempt's local lease without satisfying dependents."""
        async with self._lock:
            wi = self.jobs_by_id.get(job_id)
            if (
                wi is None
                or wi.state not in (WorkState.ACTIVE, WorkState.SUSPENDED)
                or wi.run_attempt_id not in (None, run_attempt_id)
            ):
                return False
            wi.state = WorkState.SUSPENDED
            wi.run_owner = None
            wi.run_attempt_id = None
            self.leased_until.pop(job_id, None)
            self._ready_set.discard(job_id)
            return True

    async def on_job_resumed(self, previous: WorkInfo, current: WorkInfo) -> bool:
        """Refresh a suspended resident from durable state without touching siblings."""
        async with self._lock:
            if (
                self.jobs_by_id.get(previous.id) is not previous
                or previous.state != WorkState.SUSPENDED
                or current.state != WorkState.CREATED
            ):
                return False
            self.jobs_by_id[current.id] = current
            self.leased_until.pop(current.id, None)
            if self.unmet_count[current.id] == 0:
                self._push_ready(current)
            return True

    async def on_job_completed(self, job_id: str) -> list[WorkInfo]:
        """
        Marks a job as complete, decrements the dependency count of its children,
        and moves any newly ready children to the ready heap.
        """
        async with self._lock:
            # we do this to ensure that the job is marked appropriately when job completes
            # this will allow us to interrogate the state of the job later
            # Update the job's state to COMPLETED
            if job_id in self.jobs_by_id:
                self.jobs_by_id[job_id].state = WorkState.COMPLETED
                self._remove_from_ready_set(job_id)
                self.leased_until.pop(job_id, None)
            else:
                logger.warning(
                    f"Job with id {job_id} not found in memory frontier for completion."
                )

            now_ready = []
            for child_id in self.dependents.get(job_id, []):
                if child_id not in self.jobs_by_id:
                    continue
                # decrease unmet count
                self.unmet_count[child_id] = max(0, self.unmet_count[child_id] - 1)
                if self.unmet_count[child_id] == 0:
                    wi = self.jobs_by_id[child_id]
                    # if child wasn’t ready before, set added_at now for fair aging
                    if child_id not in self._added_at:
                        self._added_at[child_id] = self._now()
                    self._push_ready(wi)
                    now_ready.append(wi)
            return now_ready

    async def on_job_completed_with_skips(
        self, job_id: str, skipped_job_ids: Iterable[str]
    ) -> list[WorkInfo]:
        """Complete one job and skip its unselected descendants atomically."""
        async with self._lock:
            skipped = set(skipped_job_ids)
            completed = self.jobs_by_id.get(job_id)
            if completed is None:
                logger.warning(
                    f"Job with id {job_id} not found in memory frontier for completion."
                )
            else:
                completed.state = WorkState.COMPLETED
                self._remove_from_ready_set(job_id)
                self.leased_until.pop(job_id, None)

            newly_skipped: set[str] = set()
            for skipped_id in sorted(skipped):
                wi = self.jobs_by_id.get(skipped_id)
                if wi is None:
                    logger.warning(
                        f"Job with id {skipped_id} not found in memory frontier for skip."
                    )
                    continue
                already_skipped = wi.state == WorkState.SKIPPED or (
                    isinstance(wi.state, str)
                    and wi.state.lower() == WorkState.SKIPPED.value
                )
                if not already_skipped:
                    newly_skipped.add(skipped_id)
                wi.state = WorkState.SKIPPED
                self._remove_from_ready_set(skipped_id)
                self.leased_until.pop(skipped_id, None)

            now_ready: list[WorkInfo] = []
            for terminal_id in [job_id, *sorted(newly_skipped)]:
                for child_id in self.dependents.get(terminal_id, []):
                    if child_id in skipped:
                        continue
                    wi = self.jobs_by_id.get(child_id)
                    if wi is None:
                        continue
                    unmet = self.unmet_count[child_id]
                    if unmet == 0:
                        continue
                    self.unmet_count[child_id] = unmet - 1
                    if self.unmet_count[child_id] == 0 and self._is_schedulable_state(
                        wi.state
                    ):
                        if child_id not in self._added_at:
                            self._added_at[child_id] = self._now()
                        self._push_ready(wi)
                        now_ready.append(wi)

            return now_ready

    async def on_job_failed(self, job_id: str) -> list[WorkInfo]:
        """
        Handles permanent job failure. Updates state to FAILED and does not
        re-add to ready queue.
        """
        async with self._lock:
            # Conservative: don't enqueue descendants automatically
            # Update the job's state to FAILED
            if job_id in self.jobs_by_id:
                self.jobs_by_id[job_id].state = WorkState.FAILED
                self._remove_from_ready_set(job_id)
                self.leased_until.pop(job_id, None)
            else:
                logger.warning(
                    f"Job with id {job_id} not found in memory frontier for failure."
                )

            return []

    async def on_job_cancelled(self, job_id: str) -> list[WorkInfo]:
        """
        Handles permanent job cancellation. Updates state to CANCELLED and does
        not re-add to the ready queue.
        """
        async with self._lock:
            if job_id in self.jobs_by_id:
                self.jobs_by_id[job_id].state = WorkState.CANCELLED
                self._remove_from_ready_set(job_id)
                self.leased_until.pop(job_id, None)
            else:
                logger.warning(
                    f"Job with id {job_id} not found in memory frontier for cancellation."
                )

            return []

    async def on_jobs_skipped(self, job_ids: Iterable[str]) -> list[WorkInfo]:
        """Mark jobs skipped and satisfy their dependencies for surviving children."""
        async with self._lock:
            newly_skipped: list[str] = []
            newly_skipped_set: set[str] = set()
            for job_id in job_ids:
                wi = self.jobs_by_id.get(job_id)
                if wi is None:
                    logger.warning(
                        f"Job with id {job_id} not found in memory frontier for skip."
                    )
                    continue

                already_skipped = wi.state == WorkState.SKIPPED or (
                    isinstance(wi.state, str)
                    and wi.state.lower() == WorkState.SKIPPED.value
                )
                if not already_skipped and job_id not in newly_skipped_set:
                    newly_skipped.append(job_id)
                    newly_skipped_set.add(job_id)
                wi.state = WorkState.SKIPPED
                self._remove_from_ready_set(job_id)
                self.leased_until.pop(job_id, None)

            now_ready: list[WorkInfo] = []
            for job_id in newly_skipped:
                for child_id in self.dependents.get(job_id, []):
                    if child_id in newly_skipped_set:
                        continue

                    wi = self.jobs_by_id.get(child_id)
                    if wi is None:
                        continue

                    unmet = self.unmet_count[child_id]
                    if unmet == 0:
                        continue

                    self.unmet_count[child_id] = unmet - 1
                    if self.unmet_count[child_id] == 0 and self._is_schedulable_state(
                        wi.state
                    ):
                        self._push_ready(wi)
                        now_ready.append(wi)

            return now_ready

    async def on_job_skipped(self, job_id: str) -> list[WorkInfo]:
        """Mark one job skipped and satisfy it as a parent dependency."""
        return await self.on_jobs_skipped([job_id])

    async def on_job_retry(
        self, job_id: str, work_item: WorkInfo, start_after: datetime | None = None
    ) -> None:
        """
        Handles job marked for retry. Updates state to RETRY, calculates
        start_after from retry_delay, and re-adds to ready queue.

        :param job_id: The ID of the job to retry
        :param work_item: The WorkInfo containing retry configuration
        """
        async with self._lock:
            if job_id not in self.jobs_by_id:
                logger.warning(f"Job {job_id} not found in memory frontier for retry")
                return

            wi = self.jobs_by_id[job_id]
            wi.state = WorkState.RETRY
            wi.run_owner = None
            wi.run_attempt_id = None

            # Clear the old lease so retry_delay is honored exactly
            # (otherwise effective retry = max(start_after, old_lease_expiry))
            self.leased_until.pop(job_id, None)

            if start_after is not None:
                wi.start_after = start_after
            else:
                retry_delay_seconds = (
                    work_item.retry_delay or DEFAULT_RETRY_DELAY_SECONDS
                )
                wi.start_after = datetime.now(timezone.utc) + timedelta(
                    seconds=retry_delay_seconds
                )

            self._push_ready(wi)
            logger.info(
                f"Job {job_id} re-added to ready queue for retry "
                f"(start_after={wi.start_after})"
            )

    async def mark_leased(self, job_id: str, ttl_s: Optional[float] = None) -> None:
        """Applies a soft lease to a job to prevent re-scheduling."""
        async with self._lock:
            ttl = self.default_lease_ttl if ttl_s is None else float(ttl_s)
            now = self._now()
            self.leased_until[job_id] = now + ttl

    async def release_lease_local(self, job_id: str) -> None:
        """
        Releases a soft lease on a job, potentially re-adding it to the ready
        heap if its dependencies are still met.
        """
        async with self._lock:
            # Soft-lease ends; if deps still met, place back (at front by age)
            self.leased_until.pop(job_id, None)
            wi = self.jobs_by_id.get(job_id)
            if wi is None:
                return
            if not self._is_schedulable_state(wi.state):
                return
            if self.unmet_count.get(job_id, 1) == 0:
                # keep original added_at to preserve aging
                self._push_ready(wi)

    async def peek_ready(self, max_n: int, filter_fn=None) -> list[WorkInfo]:
        """Return up to max_n in true heap order without mutating state."""
        async with self._lock:
            if max_n <= 0 or not self._ready_heap:
                return []

            stale_seen = 0

            def eligible_items():
                nonlocal stale_seen
                seen: set[str] = set()
                for entry in self._ready_heap:
                    if not self._entry_is_current(entry) or (
                        entry.jid not in self._ready_set
                    ):
                        stale_seen += 1
                        continue
                    if entry.jid in seen:
                        continue
                    if not self._still_ready(entry.jid):
                        continue
                    wi = self.jobs_by_id.get(entry.jid)
                    if wi is None or (filter_fn and not filter_fn(wi)):
                        continue
                    seen.add(entry.jid)
                    yield entry

            top = heapq.nsmallest(max_n, eligible_items())
            if stale_seen > 1024:
                await self.compact_ready_heap(max_scan=len(self._ready_heap))
            return [self.jobs_by_id[e.jid] for e in top]

    async def capture_ready(
        self,
        max_n: int,
        slots_by_executor: dict[str, int],
        *,
        filter_fn: Optional[Callable[[WorkInfo], bool]] = None,
    ) -> ReadyCapture:
        """Build a bounded ready set with executor and DAG coverage."""
        async with self._lock:
            dag_remaining = self._dag_remaining_counts_locked()
            ready_heap_entries = len(self._ready_heap)
            ready_set_entries = len(self._ready_set)
            if max_n <= 0 or not self._ready_heap:
                return ReadyCapture(
                    [],
                    dag_remaining,
                    {},
                    {},
                    {},
                    {},
                    ready_heap_entries,
                    ready_set_entries,
                    0,
                )

            runnable_slots = {
                executor: max(0, int(count))
                for executor, count in slots_by_executor.items()
                if count > 0
            }
            executor_budget = min(max_n, 4 * sum(runnable_slots.values()))
            executor_quotas = _allocate_capture_quotas(runnable_slots, executor_budget)

            remaining_budget = max_n - sum(executor_quotas.values())
            dag_budget = min(64, remaining_budget)
            dag_quotas = _allocate_capture_quotas(
                {dag_id: 1 for dag_id in self.dag_nodes}, dag_budget
            )

            global_heap: list[_ReverseReadyEntry] = []
            executor_heaps: dict[str, list[_ReverseReadyEntry]] = {
                executor: [] for executor in executor_quotas
            }
            dag_heaps: dict[str, list[_ReverseReadyEntry]] = {
                dag_id: [] for dag_id in dag_quotas
            }
            eligible_by_executor: dict[str, int] = defaultdict(int)
            eligible_by_dag: dict[str, int] = defaultdict(int)
            stale_seen = 0
            seen: set[str] = set()

            for entry in self._ready_heap:
                if not self._entry_is_current(entry) or (
                    entry.jid not in self._ready_set
                ):
                    stale_seen += 1
                    continue
                if entry.jid in seen or not self._still_ready(entry.jid):
                    continue

                wi = self.jobs_by_id.get(entry.jid)
                if wi is None or (filter_fn and not filter_fn(wi)):
                    continue

                seen.add(entry.jid)
                executor = executor_name(self._entrypoint(wi))
                eligible_by_executor[executor] += 1
                eligible_by_dag[wi.dag_id] += 1

                _offer_bounded(global_heap, entry, max_n)
                if executor in executor_heaps:
                    _offer_bounded(
                        executor_heaps[executor], entry, executor_quotas[executor]
                    )
                if wi.dag_id in dag_heaps:
                    _offer_bounded(dag_heaps[wi.dag_id], entry, dag_quotas[wi.dag_id])

            captured_entries: dict[str, ReadyEntry] = {}
            for heap in (*executor_heaps.values(), *dag_heaps.values()):
                for reverse_entry in heap:
                    entry = reverse_entry[-1]
                    captured_entries[entry.jid] = entry

            for reverse_entry in sorted(global_heap, key=lambda item: item[-1]):
                if len(captured_entries) >= max_n:
                    break
                entry = reverse_entry[-1]
                captured_entries.setdefault(entry.jid, entry)

            selected_entries = sorted(captured_entries.values())
            jobs = [self.jobs_by_id[entry.jid] for entry in selected_entries]
            captured_by_executor: dict[str, int] = defaultdict(int)
            captured_by_dag: dict[str, int] = defaultdict(int)
            for wi in jobs:
                captured_by_executor[executor_name(self._entrypoint(wi))] += 1
                captured_by_dag[wi.dag_id] += 1

            if stale_seen > 1024:
                await self.compact_ready_heap(max_scan=len(self._ready_heap))

            return ReadyCapture(
                jobs,
                dag_remaining,
                dict(eligible_by_executor),
                dict(captured_by_executor),
                dict(eligible_by_dag),
                dict(captured_by_dag),
                ready_heap_entries,
                ready_set_entries,
                stale_seen,
            )

    async def take(
        self,
        ids: Iterable[str],
        *,
        lease_ttl: Optional[float] = None,
    ) -> list[WorkInfo]:
        """
        Atomically mark the given ids as selected and return the corresponding WorkInfos.

        Behavior:
          - Only takes items that are *still ready* (deps met, not hard/soft leased, in ready_set).
          - Removes them from the ready_set so they won't be re-peeked.
          - Applies a soft lease (TTL) so parallel poll loops don’t double-schedule.
          - Returns the list of WorkInfos that were actually taken (in the same order as `ids`).
        """
        async with self._lock:
            taken: list[WorkInfo] = []
            now = self._now()
            ttl = self.default_lease_ttl if lease_ttl is None else float(lease_ttl)
            for jid in ids:
                if not self._still_ready(jid):
                    continue
                self._ready_set.discard(jid)
                self.leased_until[jid] = now + ttl
                wi = self.jobs_by_id.get(jid)
                if wi is not None:
                    taken.append(wi)
            return taken

    async def select_ready(
        self,
        max_n: int,
        *,
        filter_fn: Optional[Callable[[WorkInfo], bool]] = None,
        lease_ttl: Optional[float] = None,
        scan_budget: int = 4096,  # prevents pathological pops
    ) -> list[WorkInfo]:
        """Pop in heap order; skip & restore non-eligible; soft-lease selected."""
        async with self._lock:
            if max_n <= 0 or not self._ready_heap:
                return []
            now = self._now()
            ttl = self.default_lease_ttl if lease_ttl is None else float(lease_ttl)
            selected: list[WorkInfo] = []
            skipped: list[ReadyEntry] = []
            scans = 0

            while len(selected) < max_n and self._ready_heap and scans < scan_budget:
                scans += 1
                entry = heapq.heappop(self._ready_heap)
                if not self._entry_is_current(entry):
                    continue
                if not self._still_ready(entry.jid):
                    wi_deferred = self.jobs_by_id.get(entry.jid)
                    if (
                        wi_deferred is not None
                        and self._is_schedulable_state(wi_deferred.state)
                        and entry.jid in self._ready_set
                        and self.unmet_count.get(entry.jid, 1) == 0
                    ):
                        skipped.append(entry)
                    continue
                wi = self.jobs_by_id.get(entry.jid)
                if wi is None or (filter_fn and not filter_fn(wi)):
                    skipped.append(entry)
                    continue
                selected.append(wi)
                self._ready_set.discard(entry.jid)
                self.leased_until[entry.jid] = now + ttl

            for it in skipped:
                if self._entry_is_current(it) and (it.jid in self._ready_set):
                    heapq.heappush(self._ready_heap, it)
            return selected

    async def reap_expired_soft_leases(self) -> int:
        async with self._lock:
            now = self._now()
            reap = [jid for jid, until in self.leased_until.items() if until <= now]
            for jid in reap:
                self.leased_until.pop(jid, None)
                wi = self.jobs_by_id.get(jid)
                if (
                    wi
                    and self._is_schedulable_state(wi.state)
                    and self.unmet_count.get(jid, 1) == 0
                ):
                    self._push_ready(wi)
            return len(reap)

    async def refresh_priorities(self, priorities_by_job_id: dict[str, int]) -> int:
        """
        Apply DB-sourced priority changes to tracked jobs and rebuild ready ordering.
        Returns the number of changed jobs.
        """
        async with self._lock:
            changed = 0
            previous_priorities: dict[str, int] = {}
            try:
                for index, (jid, new_priority) in enumerate(
                    priorities_by_job_id.items(), start=1
                ):
                    if index % _COOPERATIVE_BATCH_SIZE == 0:
                        await asyncio.sleep(0)

                    wi = self.jobs_by_id.get(jid)
                    if wi is None:
                        continue
                    new_priority = int(new_priority)
                    if int(wi.priority) == new_priority:
                        continue
                    previous_priorities[jid] = int(wi.priority)
                    wi.priority = new_priority
                    changed += 1

                if changed > 0:
                    await self._rebuild_ready_heap_locked()
            except BaseException:
                for jid, previous_priority in previous_priorities.items():
                    self.jobs_by_id[jid].priority = previous_priority
                raise

            return changed

    async def refresh_ready_ordering(self) -> None:
        """Rebuild ready ordering so time-based SLA changes are reflected in heap order."""
        async with self._lock:
            await self._rebuild_ready_heap_locked()

    async def priority_refresh_summary(self, top_n: int = 5) -> dict[str, Any]:
        async with self._lock:
            work_items: list[WorkInfo] = []
            blocked = 0
            for index, work_item in enumerate(self.jobs_by_id.values(), start=1):
                work_items.append(work_item.model_copy())
                blocked += int(self.unmet_count.get(work_item.id, 0) > 0)
                if index % _COOPERATIVE_BATCH_SIZE == 0:
                    await asyncio.sleep(0)

            ready = 0
            for index, job_id in enumerate(self._ready_set, start=1):
                ready += int(self._still_ready(job_id))
                if index % _COOPERATIVE_BATCH_SIZE == 0:
                    await asyncio.sleep(0)

            edges = 0
            for index, children in enumerate(self.dependents.values(), start=1):
                edges += len(children)
                if index % _COOPERATIVE_BATCH_SIZE == 0:
                    await asyncio.sleep(0)

            totals = {
                "dags": len(self.dag_nodes),
                "jobs": len(work_items),
                "edges": edges,
                "ready": ready,
                "leased": len(self.leased_until),
                "blocked": blocked,
            }

        sla_summary = await asyncio.to_thread(
            summarize_sla_work_items,
            work_items,
            now=datetime.now(timezone.utc),
            top_n=top_n,
            interval_seconds=self.sla_priority_interval_seconds,
        )
        return {"totals": totals, "sla": sla_summary}

    @staticmethod
    def _executor_of(wi: WorkInfo) -> str:
        ep = wi.data.get("metadata", {}).get("on", "")
        if "://" in ep:
            return ep.split("://", 1)[0]
        return ""

    async def summary(self, detail: bool = False, top_n: int = 5) -> dict[str, Any]:
        """Snapshot the frontier and compute SLA pressure off the event loop."""
        async with self._lock:
            work_items: list[WorkInfo] = []
            for index, work_item in enumerate(self.jobs_by_id.values(), start=1):
                work_items.append(copy(work_item))
                if index % _COOPERATIVE_BATCH_SIZE == 0:
                    await asyncio.sleep(0)
            out = self._summary_locked(detail=detail, top_n=top_n)

        out["sla"] = await asyncio.to_thread(
            summarize_sla_work_items,
            work_items,
            now=datetime.now(timezone.utc),
            top_n=top_n if detail else 0,
            interval_seconds=self.sla_priority_interval_seconds,
        )
        return out

    def _summary_locked(self, detail: bool, top_n: int) -> dict[str, Any]:
        now = self._now()

        # Totals
        total_jobs = len(self.jobs_by_id)
        total_dags = len(self.dag_nodes)
        total_edges = sum(len(v) for v in self.dependents.values())
        leased_total = len(self.leased_until)

        # Ready set (filter lazy-deleted / leased)
        ready_ids = [jid for jid in list(self._ready_set) if self._still_ready(jid)]
        ready_total = len(ready_ids)

        # Per-executor ready counts
        ready_by_exec: dict[str, int] = defaultdict(int)
        for jid in ready_ids:
            wi = self.jobs_by_id.get(jid)
            if not wi:
                continue
            ready_by_exec[self._executor_of(wi)] += 1

        # Unmet dependency stats
        unmet_vals = [self.unmet_count.get(jid, 0) for jid in self.jobs_by_id.keys()]
        unmet_nonzero = [v for v in unmet_vals if v > 0]

        # Ready age stats (seconds)
        ages = []
        for jid in ready_ids:
            at = self._added_at.get(jid)
            if at is not None:
                ages.append(max(0.0, now - at))
        ages.sort()

        def _quantiles(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"p50": 0.0, "p90": 0.0, "max": 0.0}

            def q(p: float) -> float:
                if len(vals) == 1:
                    return vals[0]
                idx = min(len(vals) - 1, max(0, int(round(p * (len(vals) - 1)))))
                return vals[idx]

            return {"p50": q(0.5), "p90": q(0.9), "max": vals[-1]}

        out: dict[str, Any] = {
            "totals": {
                "dags": total_dags,
                "jobs": total_jobs,
                "edges": total_edges,
                "ready": ready_total,
                "leased": leased_total,
                "blocked": len(unmet_nonzero),  # jobs with unmet deps > 0
            },
            "ready_by_executor": dict(ready_by_exec),
            "unmet_dependencies": {
                "count_nonzero": len(unmet_nonzero),
                "max": max(unmet_nonzero) if unmet_nonzero else 0,
                "avg": (
                    (sum(unmet_nonzero) / len(unmet_nonzero)) if unmet_nonzero else 0.0
                ),
            },
            "ready_age_seconds": _quantiles(ages),
        }

        if detail and ready_total:
            # Top-N stalest (oldest added_at) per executor
            per_exec_stale: dict[str, list[dict[str, Any]]] = {}
            ids_by_exec: dict[str, list[str]] = defaultdict(list)
            for jid in ready_ids:
                wi = self.jobs_by_id.get(jid)
                if not wi:
                    continue
                ids_by_exec[self._executor_of(wi)].append(jid)

            for exe, jids in ids_by_exec.items():
                jids.sort(key=lambda j: self._added_at.get(j, now))  # oldest first
                chosen = jids[: max(1, top_n)]
                entries = []
                for jid in chosen:
                    wi = self.jobs_by_id.get(jid)
                    if not wi:
                        continue
                    entries.append(
                        {
                            "id": wi.id,
                            "name": wi.name,
                            "priority": int(wi.priority),
                            "job_level": getattr(wi, "job_level", None),
                            "ready_for_s": max(0.0, now - self._added_at.get(jid, now)),
                        }
                    )
                per_exec_stale[exe] = entries
            out["stalest_ready"] = per_exec_stale

        return out

    def _dag_remaining_counts_locked(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for dag_id, node_ids in self.dag_nodes.items():
            remaining = 0
            for jid in node_ids:
                wi = self.jobs_by_id.get(jid)
                if wi is not None and not is_terminal_state(wi.state):
                    remaining += 1
            counts[dag_id] = remaining
        return counts

    def dag_remaining_counts(self) -> dict[str, int]:
        """Return {dag_id: count_of_non_terminal_jobs} for every tracked DAG."""
        return self._dag_remaining_counts_locked()

    async def finalize_dag(self, dag_id: str) -> dict[str, int]:
        """
        Permanently remove all in-memory state for a completed DAG.
        Safe to call multiple times; no-op if unknown.
        Returns counts of removed items for metrics.
        """

        async with self._lock:
            removed_jobs = 0
            removed_edges = 0

            node_ids = self.dag_nodes.pop(dag_id, None)
            if not node_ids:
                return {"removed_jobs": 0, "removed_edges": 0, "heap_compacted": 0}

            # remove graph edges and per-job state
            for jid in list(node_ids):
                # (a) remove as PARENT -> children
                children = self.dependents.pop(jid, [])
                removed_edges += len(children)
                # Each child had jid as a parent — remove that back-link
                for ch in children:
                    if ch in self.parents:
                        try:
                            lst = self.parents[ch]
                            # remove jid if present
                            idx = lst.index(jid)
                            lst.pop(idx)
                            removed_edges += 1
                            if not lst:
                                self.parents.pop(ch, None)
                        except ValueError:
                            pass

                # remove as CHILD -> parents
                plist = self.parents.pop(jid, [])
                for p in plist:
                    cl = self.dependents.get(p)
                    if cl:
                        try:
                            idx = cl.index(jid)
                            cl.pop(idx)
                            removed_edges += 1
                            if not cl:
                                self.dependents.pop(p, None)
                        except ValueError:
                            pass

                # purge per-job state
                self.jobs_by_id.pop(jid, None)
                self._ready_set.discard(jid)
                self._added_at.pop(jid, None)
                self.leased_until.pop(jid, None)
                self.unmet_count.pop(jid, None)
                self._ver.pop(jid, None)
                removed_jobs += 1

            compacted = await self.compact_ready_heap(full=True)

            return {
                "removed_jobs": removed_jobs,
                "removed_edges": removed_edges,
                "heap_compacted": compacted,
            }

    async def compact_ready_heap(
        self, max_scan: int = 5000, *, full: bool = False
    ) -> int:
        """
        Compact the ready heap by removing outdated or unnecessary entries.

        This method ensures the integrity of the ready heap by validating entries
        against current job IDs and versions. If `full` is set to True, all entries
        are scanned and only valid ones are retained. Otherwise, the scan is limited
        by the `max_scan` parameter.

        :param max_scan: The maximum number of entries to scan when `full` is False.
        :param full: If True, performs a full scan of the heap; otherwise, performs
            a partial scan limited by `max_scan`.
        :return: The number of entries removed from the heap.
        """

        if full:
            kept: list[ReadyEntry] = []
            for entry in self._ready_heap:
                if (entry.jid in self._ready_set) and (
                    self._ver.get(entry.jid, 0) == entry.ver
                ):
                    kept.append(entry)

            removed = len(self._ready_heap) - len(kept)
            heapq.heapify(kept)
            self._ready_heap = kept
            return removed

        removed = 0
        if not self._ready_heap:
            return 0
        tmp: list[ReadyEntry] = []
        scans = 0
        while self._ready_heap and scans < max_scan:
            scans += 1
            entry = heapq.heappop(self._ready_heap)
            if (entry.jid in self._ready_set) and self._entry_is_current(entry):
                tmp.append(entry)
            else:
                removed += 1
        for e in tmp:
            heapq.heappush(self._ready_heap, e)
        return removed
