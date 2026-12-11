from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from marie.scheduler.services import executor_slot_reservation
from marie.scheduler.services.executor_slot_reservation import (
    SemaphoreReservationStatus,
    classify_reservation_misses,
    reserve_executor_slots,
)


@pytest.mark.asyncio
async def test_failed_miss_snapshot_preserves_individual_ticket_errors() -> None:
    store = MagicMock()
    store.reservation_availability.side_effect = [
        (set(), 0),
        RuntimeError("batch unavailable"),
    ]
    store.get_holder.side_effect = [
        object(),
        RuntimeError("holder unavailable"),
        None,
        None,
    ]
    store.available_slot_count.side_effect = [RuntimeError("capacity unavailable"), 1]
    first_batch = [f"ticket-{i}" for i in range(32)]
    second_batch = ["held", "unreadable", "bad-capacity", "free"]
    assert await classify_reservation_misses(
        store, "extract", first_batch + second_batch
    ) == {
        **dict.fromkeys(first_batch, SemaphoreReservationStatus.CAPACITY_FULL),
        "held": SemaphoreReservationStatus.TICKET_EXISTS,
        "unreadable": SemaphoreReservationStatus.STORE_ERROR,
        "bad-capacity": SemaphoreReservationStatus.STORE_ERROR,
        "free": SemaphoreReservationStatus.CONTENTION,
    }
    assert [call.args[1] for call in store.reservation_availability.call_args_list] == [
        first_batch,
        second_batch,
    ]


@pytest.mark.asyncio
async def test_partial_serial_fallback_traces_the_outcome_for_each_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = MagicMock()
    monkeypatch.setattr(executor_slot_reservation, "scheduler_trace", trace)
    store = MagicMock()
    store.reserve_many.side_effect = RuntimeError("batch unavailable")
    store.reserve.side_effect = [RuntimeError("ticket unavailable"), True]
    jobs = [SimpleNamespace(id=name, dag_id="dag") for name in ("first", "second")]

    outcomes = await reserve_executor_slots(
        store,
        "extract",
        jobs,
        {"first": "a", "second": "b"},
        ttl=15,
        logger=MagicMock(),
    )

    assert outcomes == {
        "first": SemaphoreReservationStatus.STORE_ERROR,
        "second": SemaphoreReservationStatus.RESERVED,
    }
    start, failed, done = trace.call_args_list
    assert start == call(
        "semaphore_reserve_batch_start",
        executor="extract",
        requested=2,
        job_ids=["first", "second"],
    )
    assert failed == call(
        "slot_reserve_failed",
        executor="extract",
        job_id="first",
        dag_id="dag",
        owner="first",
        error="RuntimeError('ticket unavailable')",
    )
    assert done.args == ("semaphore_reserve_batch_done",)
    elapsed = done.kwargs["elapsed_ms"]
    assert elapsed >= 0
    assert done.kwargs == {
        "executor": "extract",
        "requested": 2,
        "reserved": 1,
        "fallback_used": True,
        "error": "RuntimeError('batch unavailable')",
        "elapsed_ms": elapsed,
        "outcomes": {"first": "store_error", "second": "reserved"},
    }
