import asyncio
import time
from enum import Enum

from marie.logging_core.logger import MarieLogger
from marie.scheduler.models import WorkInfo
from marie.state.semaphore_store import SemaphoreStore
from marie.utils.scheduler_trace import scheduler_trace

RESERVATION_STATUS_BATCH_SIZE = 32


class SemaphoreReservationStatus(str, Enum):
    RESERVED = "reserved"
    CAPACITY_FULL = "capacity_full"
    TICKET_EXISTS = "ticket_exists"
    CONTENTION = "contention"
    STORE_ERROR = "store_error"


async def reserve_executor_slots(
    store: SemaphoreStore,
    executor: str,
    jobs: list[WorkInfo],
    run_attempt_ids: dict[str, str],
    *,
    ttl: int,
    logger: MarieLogger,
) -> dict[str, SemaphoreReservationStatus]:
    """Reserve executor tickets and report an outcome for each job."""
    if not jobs:
        return {}

    job_ids = [wi.id for wi in jobs]
    started = time.perf_counter()
    fallback_used = False
    error: str | None = None
    scheduler_trace(
        "semaphore_reserve_batch_start",
        executor=executor,
        requested=len(job_ids),
        job_ids=job_ids,
    )
    try:
        reserved = await asyncio.to_thread(
            store.reserve_many,
            executor,
            job_ids,
            node="",
            ttl=ttl,
            owner_by_ticket={wi.id: wi.id for wi in jobs},
            run_attempt_id_by_ticket=run_attempt_ids,
        )
    except Exception as exc:
        fallback_used = True
        error = repr(exc)
        logger.error(
            f"[WORK_DIST] Batch semaphore reserve failed for executor={executor}; falling back to serial reserve: {exc}",
            exc_info=True,
        )
        results = await _reserve_serial(
            store, executor, jobs, run_attempt_ids, ttl=ttl, logger=logger
        )
    else:
        results = {job_id: SemaphoreReservationStatus.RESERVED for job_id in reserved}
        misses = [job_id for job_id in job_ids if job_id not in reserved]
        results.update(await classify_reservation_misses(store, executor, misses))

    scheduler_trace(
        "semaphore_reserve_batch_done",
        executor=executor,
        requested=len(job_ids),
        reserved=sum(
            status == SemaphoreReservationStatus.RESERVED for status in results.values()
        ),
        fallback_used=fallback_used,
        error=error,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        outcomes={job_id: status.value for job_id, status in results.items()},
    )
    return results


async def _reserve_serial(
    store: SemaphoreStore,
    executor: str,
    jobs: list[WorkInfo],
    run_attempt_ids: dict[str, str],
    *,
    ttl: int,
    logger: MarieLogger,
) -> dict[str, SemaphoreReservationStatus]:
    results: dict[str, SemaphoreReservationStatus] = {}
    for wi in jobs:
        try:
            ok = await asyncio.to_thread(
                store.reserve,
                executor,
                wi.id,
                node="",
                ttl=ttl,
                owner=wi.id,
                run_attempt_id=run_attempt_ids[wi.id],
            )
        except Exception as error:
            scheduler_trace(
                "slot_reserve_failed",
                job_id=wi.id,
                dag_id=wi.dag_id,
                executor=executor,
                owner=wi.id,
                error=repr(error),
            )
            logger.error(
                f"[WORK_DIST] Semaphore reserve ERROR for job={wi.id}, executor={executor}: {error}",
                exc_info=True,
            )
            results[wi.id] = SemaphoreReservationStatus.STORE_ERROR
            continue
        if ok:
            results[wi.id] = SemaphoreReservationStatus.RESERVED
        else:
            results.update(await classify_reservation_misses(store, executor, [wi.id]))
    return results


async def classify_reservation_misses(
    store: SemaphoreStore, executor: str, job_ids: list[str]
) -> dict[str, SemaphoreReservationStatus]:
    """Classify unreserved jobs using bounded etcd reads."""
    results = {}
    for start in range(0, len(job_ids), RESERVATION_STATUS_BATCH_SIZE):
        batch = job_ids[start : start + RESERVATION_STATUS_BATCH_SIZE]
        try:
            occupied, available = await asyncio.to_thread(
                store.reservation_availability, executor, batch
            )
        except Exception:
            # A combined response can exceed the receive limit, or a key can
            # be unreadable while the other tickets still have a valid status.
            for job_id in batch:
                results[job_id] = await _classify_reservation_miss(
                    store, executor, job_id
                )
            continue
        absent = (
            SemaphoreReservationStatus.CONTENTION
            if available > 0
            else SemaphoreReservationStatus.CAPACITY_FULL
        )
        results.update(
            {
                job_id: (
                    SemaphoreReservationStatus.TICKET_EXISTS
                    if job_id in occupied
                    else absent
                )
                for job_id in batch
            }
        )
    return results


async def _classify_reservation_miss(
    store: SemaphoreStore, executor: str, job_id: str
) -> SemaphoreReservationStatus:
    try:
        holder = await asyncio.to_thread(store.get_holder, executor, job_id)
        if holder is not None:
            return SemaphoreReservationStatus.TICKET_EXISTS
        available = await asyncio.to_thread(store.available_slot_count, executor)
    except Exception:
        return SemaphoreReservationStatus.STORE_ERROR
    if available <= 0:
        return SemaphoreReservationStatus.CAPACITY_FULL
    return SemaphoreReservationStatus.CONTENTION
