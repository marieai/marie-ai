import asyncio
import time
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from marie.logging_core.logger import MarieLogger
from marie.scheduler.job_lock import AsyncJobLock
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState
from marie.scheduler.util import (
    executor_name,
    is_control_flow_entrypoint,
    validate_queue_scope,
)
from marie.utils.scheduler_trace import scheduler_trace

from marie.query_planner.base import QueryPlan
from marie.scheduler.repository import JobRepository

ADMISSION_OVERSCAN = 4
ADMISSION_RETRY_MIN_SECONDS = 1.0
ADMISSION_RETRY_MAX_SECONDS = 5.0


@dataclass
class _AdmissionCapacity:
    generation: int = -1
    slots: dict[str, int] | None = None


class DAGManagementService:
    """
    Service for managing DAG lifecycle, hydration, and synchronization.
    Handles all DAG-related operations including loading from database,
    tracking in memory, and responding to state changes.
    """

    def __init__(
        self,
        repository: JobRepository,
        frontier: MemoryFrontier,
        active_dags: Dict[str, QueryPlan],
        notify_callback: Optional[Callable] = None,
        max_active_dags: int = 0,
        admission_lock: Optional[asyncio.Lock] = None,
        slot_snapshot_provider: Optional[Callable[[], Dict[str, int]]] = None,
        job_cache: Optional[dict[str, WorkInfo]] = None,
        resolution_retry_limit: int = 3,
        resolution_retry_delay: float = 1.0,
        resolution_retry_backoff: bool = True,
        resolution_retry_max_delay: float = 30.0,
        admission_batch_size: int = 100,
        sla_priority_interval_seconds: int = 15 * 60,
        *,
        subscribed_queues: frozenset[str] | None,
        owned_admission: bool = False,
    ):
        """
        Initialize the DAG management service.

        :param repository: JobRepository for database operations
        :param frontier: MemoryFrontier for in-memory DAG tracking (owned by scheduler)
        :param active_dags: Shared active-DAG read model; this service owns mutations
        :param notify_callback: Callback function to trigger scheduler events
        """
        self.logger = MarieLogger(DAGManagementService.__name__)
        self.repository = repository
        validate_queue_scope(subscribed_queues)
        self.subscribed_queues = subscribed_queues
        self.frontier = frontier
        self.owned_admission = owned_admission
        self.active_dags = active_dags
        self._admitted_dags: dict[str, QueryPlan] = {}
        self._notify_callback = notify_callback
        self.max_active_dags = max_active_dags
        self._admission_lock = admission_lock or asyncio.Lock()
        self._slot_snapshot_provider = slot_snapshot_provider or (lambda: {})
        self._job_cache = job_cache if job_cache is not None else {}
        self._dag_resolution_lock = AsyncJobLock()
        self._terminal_dag_states: dict[str, str] = {}
        self._resolution_retry_limit = max(0, resolution_retry_limit)
        self._resolution_retry_delay = max(0.0, resolution_retry_delay)
        self._resolution_retry_backoff = resolution_retry_backoff
        self._resolution_retry_max_delay = max(0.0, resolution_retry_max_delay)
        self._admission_batch_size = max(1, admission_batch_size)
        self._sla_priority_interval_seconds = max(1, sla_priority_interval_seconds)
        self._admission_event = asyncio.Event()
        self._admission_task: Optional[asyncio.Task] = None
        self._admission_running = False
        self._admission_source = "startup"
        self._capacity_deferred_dag_ids: dict[str, None] = {}
        self._capacity_generation = 0

        # Sync task
        self._sync_task: Optional[asyncio.Task] = None
        self._running = False

    # ==================== DAG Hydration ====================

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

    @staticmethod
    def _entrypoint(wi: WorkInfo) -> str:
        metadata = wi.data.get("metadata", {}) if isinstance(wi.data, dict) else {}
        return metadata.get("on", "") if isinstance(metadata, dict) else ""

    async def _admission_gate(
        self, nodes: List[WorkInfo], capacity: _AdmissionCapacity
    ) -> tuple[bool, set[str]]:
        jobs = {wi.id: wi for wi in nodes}
        dependents: dict[str, list[str]] = defaultdict(list)
        blocked_executors: set[str] = set()

        for wi in nodes:
            for dep in wi.dependencies or []:
                dependents[dep].append(wi.id)

        ready = deque(
            wi.id
            for wi in nodes
            if self._is_schedulable_state(wi.state) and not (wi.dependencies or [])
        )
        if capacity.generation != self._capacity_generation:
            capacity.generation = self._capacity_generation
            capacity.slots = None
        if not ready:
            return False, set()
        traversed_control: set[str] = set()
        seen: set[str] = set()

        while ready:
            job_id = ready.popleft()
            if job_id in seen:
                continue
            seen.add(job_id)

            wi = jobs.get(job_id)
            if wi is None or not self._is_schedulable_state(wi.state):
                continue

            entrypoint = self._entrypoint(wi)
            if is_control_flow_entrypoint(entrypoint):
                traversed_control.add(job_id)
                for child_id in dependents.get(job_id, []):
                    child = jobs.get(child_id)
                    if child is None or not self._is_schedulable_state(child.state):
                        continue
                    if all(
                        dep in traversed_control for dep in child.dependencies or []
                    ):
                        ready.append(child_id)
                continue

            executor = executor_name(entrypoint)
            if capacity.slots is None:
                capacity.slots = (
                    await asyncio.to_thread(self._slot_snapshot_provider) or {}
                )
            if capacity.slots.get(executor, 0) > 0:
                return True, set()
            blocked_executors.add(executor)

        if traversed_control and not blocked_executors:
            return True, set()

        return False, blocked_executors

    async def admit_dag(self, dag_id: str, dag: QueryPlan, *, source: str) -> bool:
        admitted, _ = await self._admit_dag(dag_id, dag, source=source)
        return admitted

    async def _admit_hydrated_dag(
        self, dag_id: str, dag: QueryPlan, nodes: List[WorkInfo], *, source: str
    ) -> tuple[bool, str]:
        return await self._admit_dag(dag_id, dag, nodes=nodes, source=source)

    async def request_admission(self, source: str) -> bool:
        """Wake the single durable admission worker."""
        if source in {"deployment_update", "executor_capacity_released"}:
            self._capacity_generation += 1
            self._capacity_deferred_dag_ids.clear()
        coalesced = self._admission_event.is_set()
        self._admission_source = source
        self._admission_event.set()
        scheduler_trace(
            "scheduler_dag_admission_requested",
            source=source,
            coalesced=coalesced,
            active_dags=len(self.active_dags),
            max_active_dags=self.max_active_dags,
        )
        return not coalesced

    async def start_admission(self) -> None:
        if self._admission_task and not self._admission_task.done():
            return
        self._admission_running = True
        self._admission_task = asyncio.create_task(
            self._admission_loop(), name="scheduler-dag-admission"
        )
        await self.request_admission("startup")

    async def stop_admission(self) -> None:
        self._admission_running = False
        self._admission_event.set()
        if self._admission_task:
            self._admission_task.cancel()
            try:
                await self._admission_task
            except asyncio.CancelledError:
                pass
            self._admission_task = None

    async def _admission_loop(self) -> None:
        while self._admission_running:
            try:
                await self._admission_event.wait()
                self._admission_event.clear()
                source = self._admission_source
                retry_delay = ADMISSION_RETRY_MIN_SECONDS

                while self._admission_running:
                    capacity_deferred_before = len(self._capacity_deferred_dag_ids)
                    result = await self.admit_durable_candidates(source=source)
                    if result["admitted"] == 0:
                        if result["deferred"] == 0:
                            break
                        if (
                            len(self._capacity_deferred_dag_ids)
                            > capacity_deferred_before
                        ):
                            source = "capacity_scan"
                            retry_delay = ADMISSION_RETRY_MIN_SECONDS
                            continue
                        try:
                            await asyncio.wait_for(
                                self._admission_event.wait(), timeout=retry_delay
                            )
                        except asyncio.TimeoutError:
                            source = "deferred_retry"
                            retry_delay = min(
                                retry_delay * 2, ADMISSION_RETRY_MAX_SECONDS
                            )
                        else:
                            self._admission_event.clear()
                            source = self._admission_source
                            retry_delay = ADMISSION_RETRY_MIN_SECONDS
                        continue
                    retry_delay = ADMISSION_RETRY_MIN_SECONDS
                    if (
                        self.max_active_dags > 0
                        and len(self.active_dags) >= self.max_active_dags
                    ):
                        break
            except asyncio.CancelledError:
                break
            except Exception as error:
                self.logger.error(
                    f"Durable DAG admission failed: {error}", exc_info=True
                )

    @staticmethod
    def _work_info_from_hydrated_job(dag_id: str, job_dict: dict) -> WorkInfo:
        state_raw = job_dict.get("state")
        work_info = WorkInfo(
            id=str(job_dict["id"]),
            name=job_dict["name"],
            priority=job_dict["priority"],
            state=WorkState(state_raw) if state_raw else None,
            retry_limit=job_dict["retry_limit"],
            start_after=job_dict["start_after"],
            expire_in_seconds=job_dict.get("expire_in_seconds", 0),
            data=job_dict["data"],
            retry_delay=job_dict["retry_delay"],
            retry_backoff=job_dict["retry_backoff"],
            keep_until=job_dict["keep_until"],
            dag_id=dag_id,
            job_level=job_dict["job_level"],
            soft_sla=job_dict.get("soft_sla"),
            hard_sla=job_dict.get("hard_sla"),
            run_owner=job_dict.get("run_owner"),
            run_attempt_id=(
                str(job_dict["run_attempt_id"])
                if job_dict.get("run_attempt_id") is not None
                else None
            ),
        )
        work_info.dependencies = [
            str(dep) for dep in job_dict.get("dependencies") or []
        ]
        return work_info

    async def admit_durable_candidates(self, *, source: str) -> dict[str, int]:
        """Fill the bounded frontier from SQL-ranked durable DAG candidates."""
        capacity = (
            self._admission_batch_size
            if self.max_active_dags <= 0
            else max(0, self.max_active_dags - len(self.active_dags))
        )
        target = min(capacity, self._admission_batch_size)
        if target <= 0:
            return {"candidates": 0, "admitted": 0, "deferred": 0, "skipped": 0}

        candidate_limit = min(
            self._admission_batch_size,
            max(target, target * ADMISSION_OVERSCAN),
        )
        candidate_rows = await self.repository.load_admission_batch(
            limit=candidate_limit,
            sla_interval_seconds=self._sla_priority_interval_seconds,
            excluded_dag_ids=(
                *self.active_dags,
                *self._capacity_deferred_dag_ids,
            ),
            subscribed_queues=self.subscribed_queues,
        )
        if not candidate_rows:
            return {"candidates": 0, "admitted": 0, "deferred": 0, "skipped": 0}

        skipped = 0
        admitted = 0
        deferred = 0
        advisory_capacity = _AdmissionCapacity()
        for dag_id, serialized_dag, jobs in candidate_rows:
            if dag_id in self.active_dags:
                continue
            nodes = []
            for job in jobs:
                try:
                    nodes.append(self._work_info_from_hydrated_job(dag_id, job))
                except Exception as error:
                    skipped += 1
                    self.logger.error(
                        f"Failed to parse admission job for DAG {dag_id}: {error}"
                    )
            if not nodes or not serialized_dag:
                skipped += 1
                continue
            try:
                dag = QueryPlan.model_validate(serialized_dag)
            except Exception as error:
                skipped += 1
                self.logger.error(f"Failed to parse admission DAG {dag_id}: {error}")
                continue

            scheduler_trace(
                "dag_frontier_add_start",
                dag_id=dag_id,
                job_id=dag_id,
                job_count=len(nodes),
                source=source,
            )
            was_admitted, reason = await self._admit_dag(
                dag_id,
                dag,
                nodes=nodes,
                source=f"durable_admission:{source}",
                capacity=advisory_capacity,
            )
            if was_admitted:
                self._capacity_deferred_dag_ids.pop(dag_id, None)
                admitted += 1
                scheduler_trace(
                    "dag_frontier_added",
                    dag_id=dag_id,
                    job_id=dag_id,
                    job_count=len(nodes),
                    source=source,
                    admission_reason=reason,
                )
                if admitted >= target:
                    break
            else:
                if reason in {
                    "dag_missing",
                    "invalid_queue_identity",
                    "queue_not_subscribed",
                }:
                    skipped += 1
                    continue
                deferred += 1
                # A release during the background read already requested a fresh pass.
                if (
                    reason == "executor_capacity"
                    and advisory_capacity.generation == self._capacity_generation
                ):
                    self._capacity_deferred_dag_ids[dag_id] = None
                scheduler_trace(
                    "dag_frontier_deferred",
                    dag_id=dag_id,
                    job_id=dag_id,
                    job_count=len(nodes),
                    source=source,
                    reason=reason,
                )

        scheduler_trace(
            "scheduler_dag_admission_completed",
            source=source,
            candidates=len(candidate_rows),
            admitted=admitted,
            deferred=deferred,
            skipped=skipped,
            active_dags=len(self.active_dags),
            max_active_dags=self.max_active_dags,
        )
        if admitted and self._notify_callback:
            await self._notify_callback()
        return {
            "candidates": len(candidate_rows),
            "admitted": admitted,
            "deferred": deferred,
            "skipped": skipped,
        }

    async def _admit_dag(
        self,
        dag_id: str,
        dag: QueryPlan,
        *,
        source: str,
        nodes: Optional[List[WorkInfo]] = None,
        capacity: _AdmissionCapacity | None = None,
    ) -> tuple[bool, str]:
        async with self._admission_lock:
            if dag_id in self.active_dags:
                reason = await self.consumption_rejection_reason(dag_id)
                if reason:
                    await self.evict_dag(dag_id, reason=reason)
                    return False, reason
                self._admitted_dags[dag_id] = self.active_dags[dag_id]
                return True, "already_active"

            if (
                self.max_active_dags > 0
                and len(self.active_dags) >= self.max_active_dags
            ):
                self.logger.debug(
                    f"Skipping DAG {dag_id} from {source}; "
                    f"active_dags={len(self.active_dags)}/{self.max_active_dags}"
                )
                return False, "active_limit"

            if nodes is not None:
                admissible, blocked_executors = await self._admission_gate(
                    nodes, capacity or _AdmissionCapacity()
                )
                if not admissible:
                    blocked_summary = ", ".join(sorted(blocked_executors)) or "none"
                    self.logger.debug(
                        f"Skipping DAG {dag_id} from {source}; "
                        f"no runnable executor path (blocked={blocked_summary})"
                    )
                    return False, "executor_capacity"

            if not await self.repository.mark_dag_as_active(
                dag_id, subscribed_queues=self.subscribed_queues
            ):
                if self.owned_admission:
                    return False, "dag_claim_unavailable"
                reason = await self.consumption_rejection_reason(dag_id)
                if reason:
                    await self.evict_dag(dag_id, reason=reason)
                    return False, reason
                try:
                    diagnostic = await self.repository.diagnose_dag_activation_failure(
                        dag_id
                    )
                except Exception as diagnostic_error:
                    diagnostic = {
                        "dag_id": dag_id,
                        "reason": "diagnostic_query_failed",
                        "error": repr(diagnostic_error),
                    }
                scheduler_trace(
                    "hydrated_dag_activation_failed",
                    source=source,
                    **diagnostic,
                )
                if diagnostic.get("dag_state") in {
                    "cancelled",
                    "completed",
                    "expired",
                    "failed",
                }:
                    candidate_type = "hydration" if nodes is not None else "admission"
                    self.logger.info(
                        f"Discarded stale {candidate_type} candidate {dag_id} "
                        f"from {source}; "
                        f"dag_state={diagnostic.get('dag_state')} "
                        f"job_states={diagnostic.get('job_states')} "
                        f"blocking_jobs={diagnostic.get('blocking_jobs')} "
                        f"historical_blocking_jobs="
                        f"{diagnostic.get('historical_blocking_jobs')} "
                        f"dag_state_history={diagnostic.get('dag_state_history')}"
                    )
                    return False, "stale_terminal_state"

                self.logger.warning(
                    f"Failed to mark DAG {dag_id} active in database "
                    f"from {source}; leaving it out of active_dags. "
                    f"diagnostic={diagnostic}"
                )
                return False, "db_activation_failed"

            if self.owned_admission and self.repository.dag_epochs[dag_id] > 1:
                # The previous owner may have completed a parent between discovery and takeover.
                rows = await self.repository.load_hydratable_jobs(
                    [dag_id], subscribed_queues=self.subscribed_queues
                )
                nodes = [
                    self._work_info_from_hydrated_job(dag_id, job) for _, job in rows
                ]
            if nodes is not None:
                await self.frontier.add_dag(dag, nodes)
            self._terminal_dag_states.pop(dag_id, None)
            self.active_dags[dag_id] = dag
            self._admitted_dags[dag_id] = dag
            active_limit = self.max_active_dags or "unbounded"
            self.logger.info(
                f"[dag] started dag_id={dag_id} source={source} "
                f"active_dags={len(self.active_dags)}/{active_limit}"
            )
            return True, "admitted"

    def is_admitted(self, dag_id: str) -> bool:
        """Distinguish validated admission from an externally inserted cache entry."""
        return (
            dag_id in self.active_dags
            and self._admitted_dags.get(dag_id) is self.active_dags[dag_id]
        )

    async def consumption_rejection_reason(self, dag_id: str) -> str | None:
        """Check durable identity before a restricted consumer admits a DAG."""
        if self.subscribed_queues is None:
            return None
        identity = await self.repository.get_dag_queue_identity(dag_id)
        if identity is None:
            return "dag_missing"
        queue, consistent = identity
        if not consistent:
            return "invalid_queue_identity"
        if queue not in self.subscribed_queues:
            return "queue_not_subscribed"
        return None

    async def hydrate_single_dag(self, dag_id: str) -> bool:
        """
        Hydrate a specific DAG from the database into the MemoryFrontier.

        :param dag_id: The ID of the DAG to hydrate
        :return: True if DAG was hydrated, False if not found or failed
        """
        try:
            self.logger.debug(f"Hydrating single DAG from DB: {dag_id}")

            # Load DAG and jobs from repository
            serialized_dag, job_rows = await self.repository.load_dag_and_jobs(
                dag_id, subscribed_queues=self.subscribed_queues
            )

            if serialized_dag is None:
                self.logger.warning(
                    f"DAG {dag_id} not found in database or not eligible for hydration"
                )
                return False

            # DAG is stored as JSON and the PostgreSQL driver returns it as a dict.
            # Convert to QueryPlan object using Pydantic
            try:
                dag = QueryPlan.model_validate(serialized_dag)
            except Exception as e:
                self.logger.error(f"Failed to parse DAG {dag_id}: {e}")
                traceback.print_exc()
                return False

            # Parse the jobs (also stored as JSON)
            nodes = []
            for _, job_dict in job_rows:
                try:
                    nodes.append(self._work_info_from_hydrated_job(dag_id, job_dict))
                except Exception as e:
                    self.logger.error(f"Failed to parse job for DAG {dag_id}: {e}")
                    traceback.print_exc()
                    continue

            if not nodes:
                self.logger.warning(f"No jobs found for DAG {dag_id}")
                return False

            admitted, _ = await self._admit_hydrated_dag(
                dag_id, dag, nodes, source="hydrate_single_dag"
            )
            if not admitted:
                return False

            self.logger.info(
                f"Successfully hydrated DAG {dag_id} with {len(nodes)} job(s)"
            )
            return True

        except Exception as e:
            self.logger.error(f"Failed to hydrate DAG {dag_id}: {e}")
            traceback.print_exc()
            return False

    async def get_dag(self, dag_id: str) -> Optional[QueryPlan]:
        """
        Retrieve a DAG by its ID, using in-memory cache if available.
        Falls back to loading from db if missing.

        :param dag_id: DAG ID
        :return: QueryPlan object if found, None otherwise
        """
        # Return from cache if present
        if dag_id in self.active_dags:
            return self.active_dags[dag_id]

        # Not in memory, try to load from DB
        dag = await self.repository.get_dag_by_id(dag_id)
        if dag:
            self.logger.debug(f"Loaded DAG from DB: {dag_id}")
        else:
            self.logger.warning(f"DAG not found: {dag_id}")

        return dag

    async def evict_dag(
        self,
        dag_id: str,
        reason: str,
        *,
        clear_terminal_state: bool = True,
    ) -> bool:
        if clear_terminal_state:
            self._terminal_dag_states.pop(dag_id, None)

        dag_jobs = await self.frontier.get_jobs_by_dag_id(dag_id)
        stats = await self.frontier.finalize_dag(dag_id)
        for dag_job in dag_jobs:
            self._job_cache.pop(dag_job.id, None)

        if self.owned_admission:
            self.repository.dag_epochs.pop(dag_id, None)
        removed = self.active_dags.pop(dag_id, None) is not None
        self._admitted_dags.pop(dag_id, None)
        self._capacity_deferred_dag_ids.pop(dag_id, None)
        self.logger.debug(
            f"Evicted DAG {dag_id} from memory ({reason}); "
            f"removed={removed}, finalize_stats={stats}"
        )
        return removed

    async def reset_all_dags(self) -> Dict[str, Any]:
        """
        Reset the active DAGs dictionary, clearing all currently tracked DAGs.
        This can be useful for debugging or when you need to force a fresh state.

        :return: Dictionary with reset operation details
        """
        try:
            cleared_count = len(self.active_dags) if self.active_dags else 0
            cleared_dags = list(self.active_dags.keys()) if self.active_dags else []

            for dag_id in cleared_dags:
                await self.evict_dag(dag_id, "active DAG reset")

            self.active_dags.clear()

            self.logger.info(f"Reset active DAGs: cleared {cleared_count} DAGs")
            if cleared_dags:
                self.logger.debug(f"Cleared DAGs: {cleared_dags}")

            return {
                "success": True,
                "cleared_count": cleared_count,
                "cleared_dags": cleared_dags,
                "message": f"Successfully reset active DAGs, cleared {cleared_count} DAGs",
            }
        except Exception as e:
            error_msg = f"Failed to reset active DAGs: {str(e)}"
            self.logger.error(error_msg)
            return {"success": False, "error": error_msg}

    # ==================== DAG State Change Handling ====================

    async def handle_state_change(self, payload: dict) -> None:
        """
        Handle a DAG state change notification from PostgreSQL.

        Optimized payload structure:
        - UPDATE: {'dag_id': '<id>', 'state': '<new_state>', 'op': 'UPDATE'}
        - DELETE: {'dag_id': '<id>', 'op': 'DELETE'}

        :param payload: The notification payload with minimal fields (dag_id, state, op)
        """
        try:
            op = payload.get("op")
            dag_id = payload.get("dag_id")
            if not dag_id:
                self.logger.warning(f"Received notification without dag_id: {payload}")
                return

            frontier_was_full = (
                self.max_active_dags > 0
                and len(self.active_dags) >= self.max_active_dags
            )
            removed = False
            admission_requested = False
            if op == "DELETE":
                removed = await self.evict_dag(dag_id, "deleted from database")
            elif op == "UPDATE":
                new_state = payload.get("state")
                turn = payload.get("agent_turn_number")
                current = self.active_dags.get(dag_id)
                if turn is not None and current is not None:
                    # The admission worker can claim a new turn before LISTEN catches up.
                    if turn < len(current.nodes) or (
                        turn == len(current.nodes) and new_state == "created"
                    ):
                        return
                if new_state == "created":
                    self._capacity_deferred_dag_ids.pop(dag_id, None)
                    removed = await self.evict_dag(dag_id, "reset to created")
                    await self.request_admission("dag_state_created")
                    admission_requested = True
                elif new_state in {"cancelled", "suspended"}:
                    removed = await self.evict_dag(
                        dag_id, f"state changed to {new_state}"
                    )
                elif new_state in {"completed", "failed"}:
                    removed = await self.evict_dag(
                        dag_id,
                        f"state changed to {new_state}",
                        clear_terminal_state=False,
                    )
                elif new_state in {"active", "running", "pending"}:
                    await self.refresh_resumed_jobs(dag_id)
                    if dag_id not in self.active_dags:
                        self.logger.debug(
                            f"DAG {dag_id} is '{new_state}' in DB but is not local "
                            "to this scheduler yet; it may be admitted by the current "
                            "cycle, owned by another scheduler, or hydrated later."
                        )
                else:
                    self.logger.warning(
                        f"Unknown DAG state '{new_state}' for DAG {dag_id}"
                    )
            else:
                self.logger.warning(f"Unknown operation '{op}' in DAG notification")

            if frontier_was_full and removed and not admission_requested:
                await self.request_admission("frontier_deficit")

            if self._notify_callback:
                await self._notify_callback()
        except Exception as error:
            self.logger.error(
                f"Error handling DAG state notification: {error}", exc_info=True
            )

    def _get_resolution_retry_delay(self, retry_number: int) -> float:
        if not self._resolution_retry_backoff or retry_number <= 1:
            return self._resolution_retry_delay
        return min(
            self._resolution_retry_max_delay,
            self._resolution_retry_delay * (2 ** (retry_number - 1)),
        )

    async def resolve_dag_status_with_retry(
        self,
        job_id: str,
        work_info: WorkInfo,
        *,
        source: str,
    ) -> bool:
        retry_number = 0
        while True:
            try:
                return await self.resolve_dag_status(job_id, work_info)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                retry_number += 1
                if retry_number > self._resolution_retry_limit:
                    self.logger.error(
                        f"Exhausted {self._resolution_retry_limit} DAG resolution "
                        f"retries for dag={work_info.dag_id}, job={job_id}, "
                        f"source={source}: {error}"
                    )
                    return False

                delay = self._get_resolution_retry_delay(retry_number)
                self.logger.warning(
                    f"Retrying DAG resolution {retry_number}/"
                    f"{self._resolution_retry_limit} for dag={work_info.dag_id}, "
                    f"job={job_id}, source={source} after error: {error}; "
                    f"waiting {delay:.2f}s"
                )
                if delay > 0:
                    await asyncio.sleep(delay)

    async def resolve_dag_status(
        self,
        job_id: str,
        work_info: WorkInfo,
    ) -> bool:
        dag_id = work_info.dag_id
        if not dag_id:
            self.logger.warning(
                f"Skipping DAG status resolution for job without dag_id: {job_id}"
            )
            return False

        lock = self._dag_resolution_lock[dag_id]
        lock_wait_started = time.perf_counter()
        contended = lock.locked()
        async with lock:
            scheduler_trace(
                "terminal_dag_lock_acquired",
                job_id=job_id,
                dag_id=dag_id,
                contended=contended,
                wait_ms=(time.perf_counter() - lock_wait_started) * 1000.0,
            )
            current = self.active_dags.get(dag_id)
            if (
                current is not None
                and (work_info.data or {}).get("metadata", {}).get("ref_type")
                == "agent_turn"
                and current.nodes
                and str(current.nodes[-1].task_id) != str(job_id)
            ):
                return False
            dag_state = await self.repository.resolve_dag_state(dag_id)
            if dag_state not in {"completed", "failed"}:
                return False

            previous_state = self._terminal_dag_states.get(dag_id)
            if previous_state is not None:
                self.logger.debug(
                    f"DAG {dag_id} was already handled as {previous_state}"
                )
                return False

            self._terminal_dag_states[dag_id] = dag_state
            try:
                if dag_state == "failed":
                    cancelled = await self.repository.cancel_pending_jobs_for_dag(
                        dag_id=dag_id,
                        output_metadata={
                            "on_complete": "failed",
                            "cancel_reason": "dag_failed",
                            "terminal_dag_state": dag_state,
                            "resolved_by_job_id": job_id,
                        },
                    )
                    self.logger.info(
                        f"Cancelled {cancelled} pending jobs for failed DAG {dag_id}"
                    )

                await self.evict_dag(
                    dag_id,
                    f"resolved as {dag_state}",
                    clear_terminal_state=False,
                )
                await self.request_admission("dag_terminal")
                active_limit = self.max_active_dags or "unbounded"
                self.logger.info(
                    f"[dag] terminal dag_id={dag_id} state={dag_state} "
                    f"resolved_by_job={job_id} "
                    f"active_dags={len(self.active_dags)}/{active_limit}"
                )
                return True
            except Exception:
                self._terminal_dag_states.pop(dag_id, None)
                raise

    # ==================== DAG Synchronization ====================

    async def start_sync(self, sync_interval: int = 30) -> None:
        if self._sync_task and not self._sync_task.done():
            self.logger.warning("DAG sync task already running")
            return

        self._running = True
        self._sync_task = asyncio.create_task(
            self._sync_loop(sync_interval), name="scheduler-dag-sync"
        )
        self.logger.info(f"Started DAG sync task (interval: {sync_interval}s)")

    async def stop_sync(self) -> None:
        self._running = False
        if self._sync_task:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
            self._sync_task = None
            self.logger.info("Stopped DAG sync task")

    async def _sync_loop(self, interval: int) -> None:
        scheduler_trace("scheduler_dag_sync_loop_start", interval=interval)

        while self._running:
            try:
                await self.sync_once()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                scheduler_trace("scheduler_dag_sync_cycle_failed", error=repr(error))
                self.logger.error(f"Error validating DAGs: {error}")

            await asyncio.sleep(interval)

        scheduler_trace("scheduler_dag_sync_loop_stopped")

    async def refresh_resumed_jobs(self, dag_id: str) -> None:
        """Recover same-DAG continuations, including after a missed notification."""
        if dag_id not in self.active_dags:
            return
        refreshed = False
        for previous in await self.frontier.get_jobs_by_dag_id(dag_id):
            if previous.state != WorkState.SUSPENDED:
                continue
            current = await self.repository.get_job_by_id(previous.id)
            if current is not None and await self.frontier.on_job_resumed(
                previous, current
            ):
                self._job_cache[current.id] = current
                refreshed = True
        if refreshed and self._notify_callback:
            await self._notify_callback()

    async def renew_ownership(self) -> None:
        claims = {
            dag_id: self.repository.dag_epochs[dag_id]
            for dag_id in self.active_dags
            if dag_id in self.repository.dag_epochs
        }
        renewed = await self.repository.renew_dag_claims(claims, self.subscribed_queues)
        lost = claims.keys() - renewed
        for dag_id in lost:
            async with self._admission_lock:
                if self.repository.dag_epochs.get(dag_id) == claims[dag_id]:
                    await self.evict_dag(dag_id, "DAG lease lost")
        if lost:
            await self.request_admission("dag_lease_lost")

    async def sync_once(self) -> None:
        if self.owned_admission:
            await self.repository.resolve_abandoned_dags(self.subscribed_queues)
        if not self.active_dags:
            await self.request_admission("dag_sync_deficit")
            scheduler_trace("scheduler_dag_sync_cycle_skipped", reason="no_active_dags")
            self.logger.debug("No active DAGs in memory to validate")
            return

        memory_dag_ids = list(self.active_dags.keys())
        scheduler_trace(
            "scheduler_dag_sync_cycle_start", active_dags=len(memory_dag_ids)
        )
        self.logger.debug(f"Validating {len(memory_dag_ids)} DAGs in memory")

        terminal_dags: set[str] = set()
        for dag_id in memory_dag_ids:
            try:
                rejection = await self.consumption_rejection_reason(dag_id)
                if rejection:
                    await self.evict_dag(dag_id, reason=rejection)
                    continue
                dag_state = await self.repository.resolve_dag_state(dag_id)
                if dag_state == "active":
                    await self.refresh_resumed_jobs(dag_id)
                if dag_state in {"completed", "failed"}:
                    terminal_dags.add(dag_id)
            except Exception as error:
                self.logger.warning(
                    f"Failed to resolve DAG state for {dag_id} during sync: {error}"
                )

        valid_db_dags = await self.repository.get_active_dag_ids(memory_dag_ids)
        if self.owned_admission and valid_db_dags:
            # A peer can persist a terminal notification before this gateway sees it.
            # Reconcile missing parent completions from the durable dependency edges.
            rows = await self.repository.load_hydratable_jobs(
                list(valid_db_dags), subscribed_queues=self.subscribed_queues
            )
            by_dag: dict[str, list[WorkInfo]] = {}
            for dag_id, job in rows:
                by_dag.setdefault(dag_id, []).append(
                    self._work_info_from_hydrated_job(dag_id, job)
                )
            async with self._admission_lock:
                for dag_id, nodes in by_dag.items():
                    if self.is_admitted(dag_id):
                        await self.frontier.add_dag(self.active_dags[dag_id], nodes)
        invalid_dags = (set(memory_dag_ids) - valid_db_dags).union(terminal_dags)

        if invalid_dags:
            frontier_was_full = (
                self.max_active_dags > 0
                and len(self.active_dags) >= self.max_active_dags
            )
            removed_any = False
            self.logger.info(f"Found {len(invalid_dags)} invalid DAGs in memory")
            for dag_id in sorted(invalid_dags):
                removed = await self.evict_dag(
                    dag_id,
                    "no longer active or deleted in database",
                    clear_terminal_state=dag_id not in terminal_dags,
                )
                removed_any = removed or removed_any
            if frontier_was_full and removed_any:
                await self.request_admission("dag_sync_deficit")
            if self._notify_callback:
                await self._notify_callback()
        else:
            self.logger.debug("All DAGs in memory are still valid")

        if self.max_active_dags <= 0 or len(self.active_dags) < self.max_active_dags:
            await self.request_admission("dag_sync_deficit")

        scheduler_trace(
            "scheduler_dag_sync_cycle_done",
            active_dags=len(memory_dag_ids),
            valid_dags=len(valid_db_dags),
            terminal_dags=len(terminal_dags),
            invalid_dags=len(invalid_dags),
        )

    async def refresh_frontier_priorities(
        self,
        hydrate_missing_limit: int = 100,
        refresh_id: Optional[int] = None,
        source: str = "unknown",
    ) -> Dict[str, int]:
        """Refresh tracked priorities and wake durable DAG admission."""
        tracked_job_ids = list(self.frontier.jobs_by_id.keys())
        changed = 0
        if tracked_job_ids:
            phase_started = time.perf_counter()
            scheduler_trace(
                "scheduler_priority_refresh_frontier_priority_load_start",
                source=source,
                refresh_id=refresh_id,
                tracked=len(tracked_job_ids),
            )
            priorities = await self.repository.get_job_priorities(tracked_job_ids)
            scheduler_trace(
                "scheduler_priority_refresh_frontier_priority_load_done",
                source=source,
                refresh_id=refresh_id,
                tracked=len(tracked_job_ids),
                fetched=len(priorities),
                elapsed_ms=(time.perf_counter() - phase_started) * 1000.0,
            )
            phase_started = time.perf_counter()
            scheduler_trace(
                "scheduler_priority_refresh_frontier_priority_apply_start",
                source=source,
                refresh_id=refresh_id,
                tracked=len(tracked_job_ids),
                fetched=len(priorities),
            )
            changed = await self.frontier.refresh_priorities(priorities)
            scheduler_trace(
                "scheduler_priority_refresh_frontier_priority_apply_done",
                source=source,
                refresh_id=refresh_id,
                tracked=len(tracked_job_ids),
                fetched=len(priorities),
                changed=changed,
                elapsed_ms=(time.perf_counter() - phase_started) * 1000.0,
            )
        else:
            priorities = {}

        await self.request_admission(f"priority_refresh:{source}")

        if changed > 0:
            self.logger.info(
                f"Refreshed priorities from DB: tracked={len(tracked_job_ids)}, "
                f"fetched={len(priorities)}, changed={changed}"
            )

        return {
            "tracked": len(tracked_job_ids),
            "fetched": len(priorities),
            "changed": changed,
            "hydrated_missing": 0,
        }

    def get_active_dag_count(self) -> int:
        """Get the count of active DAGs in memory."""
        return len(self.active_dags)

    def get_active_dag_ids(self) -> List[str]:
        """Get list of active DAG IDs."""
        return list(self.active_dags.keys())

    def is_dag_active(self, dag_id: str) -> bool:
        """Check if a DAG is currently active in memory."""
        return dag_id in self.active_dags
