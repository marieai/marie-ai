import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import marie.scheduler.psql as scheduler_psql
import marie.scheduler.services.executor_group_dispatch as group_dispatch
from marie.scheduler.in_memory_scheduling_engine import InMemorySelection
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.psql import (
    SLOT_POLL_INTERVAL,
    ControlFlowBatchResult,
    DispatchCycleResult,
    PostgreSQLJobScheduler,
    SemaphoreReservationStatus,
    _PendingDispatch,
)
from marie.scheduler.services import ControlFlowExecutionOutcome, SchedulerRuntime
from marie.scheduler.state import WorkState


def selection_result(
    candidates: list[SimpleNamespace] | None = None,
    *,
    ranked: list[tuple[str, SimpleNamespace]] | None = None,
    requested: list[tuple[str, SimpleNamespace]] | None = None,
    selected: list[SimpleNamespace] | None = None,
    slots: dict[str, int] | None = None,
) -> InMemorySelection:
    candidates = candidates or []
    if ranked is None:
        ranked = [(wi.data.get("metadata", {}).get("on", ""), wi) for wi in candidates]
    if requested is None:
        requested = ranked
    if selected is None:
        selected = [wi for _, wi in requested]
    return InMemorySelection(
        candidates=tuple(candidates),
        ranked=tuple(ranked),
        requested=tuple(requested),
        selected=tuple(selected),
        candidate_window=100,
        slots_by_executor=tuple(sorted((slots or {}).items())),
        eligible_by_executor=(),
        captured_by_executor=(),
        eligible_by_dag=(),
        captured_by_dag=(),
    )


def build_scheduler() -> PostgreSQLJobScheduler:
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.logger = MagicMock()
    scheduler.running = True
    scheduler._fetch_counter = 0
    scheduler.frontier_batch_size = 100
    scheduler.max_concurrent_dags = 16
    scheduler.lease_ttl_seconds = 5
    scheduler.dispatch_confirmation_max_in_flight = 256
    scheduler._pending_dispatches = {}
    scheduler.runtime = SchedulerRuntime(scheduler.logger)
    scheduler.active_dags = {}
    scheduler.priority_refresh_enabled = False
    scheduler.submission_service = SimpleNamespace(
        submission_count=0,
        queue_size=0,
        pending_count=0,
    )
    scheduler.priority_refresh_interval_seconds = 5.0
    scheduler._event_queue = asyncio.Queue()
    scheduler._gateway_ready_event = None
    scheduler._paused = False
    scheduler._semaphore_store = MagicMock()
    scheduler.repository = SimpleNamespace(defer_leased_job=AsyncMock())
    scheduler._sem_default_ttl = 30
    scheduler._ticket_collision_counts = {}
    scheduler.lease_owner = "scheduler-1"
    scheduler.gateway_instance_id = "gateway-1"
    scheduler.cycle_log_interval_seconds = 10.0
    scheduler._wait_for_dispatch_wake = AsyncMock(return_value=False)
    frontier = SimpleNamespace(
        has_ready_candidates=AsyncMock(return_value=True),
        reap_expired_soft_leases=AsyncMock(return_value=0),
        peek_ready=AsyncMock(return_value=[]),
        summary=AsyncMock(return_value={}),
        take=AsyncMock(return_value=[]),
        release_lease_local=AsyncMock(),
        compact_ready_heap=AsyncMock(return_value=0),
    )
    scheduler.frontier = frontier
    scheduler.scheduling_engine = SimpleNamespace(
        select_ready=AsyncMock(return_value=selection_result())
    )
    scheduler.dag_service = SimpleNamespace(admit_dag=AsyncMock(return_value=True))
    scheduler._lease_jobs_db = AsyncMock(return_value=set())
    scheduler._release_lease_db = AsyncMock()
    scheduler._reserve_semaphore_slots = AsyncMock(return_value={})
    scheduler._activate_from_lease_db = AsyncMock(return_value={})
    scheduler._activate_and_enqueue_job = AsyncMock(return_value=True)
    scheduler._handle_dispatch_failure = AsyncMock()
    scheduler.get_dag_by_id = AsyncMock(return_value=None)
    scheduler.notify_event = AsyncMock(return_value=True)
    scheduler._job_cache = {}
    scheduler.lease_reconciler = scheduler._build_lease_reconciler()
    return scheduler


async def settle_dispatches(scheduler: PostgreSQLJobScheduler) -> None:
    tasks = list(scheduler._pending_dispatches.values())
    if tasks:
        await asyncio.gather(*tasks)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_semaphore_reservation_reports_reason_per_job() -> None:
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.logger = MagicMock()
    scheduler._sem_default_ttl = 30
    scheduler._semaphore_store = MagicMock()
    scheduler._semaphore_store.reserve_many.return_value = {"job-reserved"}
    scheduler._semaphore_store.reservation_availability.return_value = (
        {"job-existing"},
        0,
    )
    jobs = [
        SimpleNamespace(id="job-reserved", dag_id="dag-1"),
        SimpleNamespace(id="job-existing", dag_id="dag-1"),
        SimpleNamespace(id="job-full", dag_id="dag-1"),
    ]
    run_attempt_ids = {job.id: f"attempt-{job.id}" for job in jobs}

    results = await scheduler._reserve_semaphore_slots("extract", jobs, run_attempt_ids)

    assert results == {
        "job-reserved": SemaphoreReservationStatus.RESERVED,
        "job-existing": SemaphoreReservationStatus.TICKET_EXISTS,
        "job-full": SemaphoreReservationStatus.CAPACITY_FULL,
    }
    scheduler._semaphore_store.reservation_availability.assert_called_once_with(
        "extract", ["job-existing", "job-full"]
    )
    scheduler._semaphore_store.reserve_many.assert_called_once_with(
        "extract",
        [job.id for job in jobs],
        node="",
        ttl=30,
        owner_by_ticket={job.id: job.id for job in jobs},
        run_attempt_id_by_ticket=run_attempt_ids,
    )


@pytest.mark.asyncio
async def test_semaphore_reservation_fallback_preserves_attempt_id() -> None:
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler.subscribed_queues = None
    scheduler.logger = MagicMock()
    scheduler._sem_default_ttl = 30
    scheduler._semaphore_store = MagicMock()
    scheduler._semaphore_store.reserve_many.side_effect = RuntimeError("etcd retry")
    scheduler._semaphore_store.reserve.return_value = True
    job = SimpleNamespace(id="job-1", dag_id="dag-1")

    results = await scheduler._reserve_semaphore_slots(
        "extract", [job], {job.id: "attempt-1"}
    )

    assert results == {job.id: SemaphoreReservationStatus.RESERVED}
    scheduler._semaphore_store.reserve.assert_called_once_with(
        "extract",
        job.id,
        node="",
        ttl=30,
        owner=job.id,
        run_attempt_id="attempt-1",
    )


@pytest.mark.asyncio
async def test_dispatch_cycle_returns_short_poll_without_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    monkeypatch.setattr(scheduler_psql, "available_slots_by_executor", lambda _sem: {})

    result = await scheduler.run_dispatch_cycle(cycle_index=1)
    await settle_dispatches(scheduler)

    assert result == DispatchCycleResult(
        scheduled=False,
        wait_interval=SLOT_POLL_INTERVAL,
    )
    scheduler._wait_for_dispatch_wake.assert_not_awaited()
    scheduler.frontier.peek_ready.assert_awaited_once()


@pytest.mark.asyncio
async def test_dispatch_cycle_traces_capacity_through_candidate_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 3},
    )
    monkeypatch.setattr(
        scheduler_psql,
        "scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    await scheduler.run_dispatch_cycle(cycle_index=7)

    capacity = next(
        fields
        for event, fields in events
        if event == "scheduler_dispatch_capacity_snapshot"
    )
    captured = next(
        fields
        for event, fields in events
        if event == "scheduler_dispatch_candidate_capture_completed"
    )
    assert capacity["cycle_index"] == 7
    assert capacity["available_slots"] == 3
    assert capacity["cycle_elapsed_ms"] >= capacity["elapsed_ms"] >= 0.0
    assert captured["cycle_index"] == 7
    assert captured["candidates"] == 0
    assert captured["cycle_elapsed_ms"] >= captured["elapsed_ms"] >= 0.0


@pytest.mark.asyncio
async def test_dispatch_cycle_plans_leases_activates_and_dispatches_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [work_item], slots={"extract": 1}
    )
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.RESERVED
    }
    scheduler._activate_from_lease_db.return_value = {work_item.id: "attempt-1"}
    monkeypatch.setattr(group_dispatch, "uuid4", lambda: "attempt-1")
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(
        scheduler_psql,
        "debug_candidates_and_plan",
        AsyncMock(),
    )
    result = await scheduler.run_dispatch_cycle(cycle_index=1)
    await settle_dispatches(scheduler)

    assert result == DispatchCycleResult(scheduled=True)
    scheduler.frontier.peek_ready.assert_awaited_once()
    scheduler.scheduling_engine.select_ready.assert_awaited_once_with(
        slots_by_executor={"extract": 1},
        batch_size=100,
        dispatch_capacity=256,
        lease_ttl=5,
        resident_dag_ids={work_item.dag_id},
        max_resident_dags=16,
    )
    scheduler._lease_jobs_db.assert_awaited_once_with("extract", [work_item.id])
    scheduler._reserve_semaphore_slots.assert_awaited_once_with(
        "extract", [work_item], {work_item.id: "attempt-1"}
    )
    scheduler._activate_from_lease_db.assert_awaited_once_with(
        [work_item.id], {work_item.id: "attempt-1"}
    )
    scheduler._activate_and_enqueue_job.assert_awaited_once_with(
        work_item,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    scheduler._semaphore_store.bind_run_attempt.assert_not_called()
    scheduler.notify_event.assert_awaited_once_with()
    scheduler._wait_for_dispatch_wake.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_cycle_does_not_wait_for_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    confirmation_started = asyncio.Event()
    release_confirmation = asyncio.Event()

    async def wait_for_confirmation(*_args: object, **_kwargs: object) -> bool:
        confirmation_started.set()
        await release_confirmation.wait()
        return True

    scheduler._activate_and_enqueue_job = AsyncMock(side_effect=wait_for_confirmation)
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [work_item], slots={"extract": 1}
    )
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.RESERVED
    }
    scheduler._activate_from_lease_db.return_value = {work_item.id: "attempt-1"}
    monkeypatch.setattr(group_dispatch, "uuid4", lambda: "attempt-1")
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await asyncio.wait_for(
        scheduler.run_dispatch_cycle(cycle_index=1), timeout=0.1
    )
    await asyncio.wait_for(confirmation_started.wait(), timeout=0.1)

    assert result == DispatchCycleResult(scheduled=True)
    assert list(scheduler._pending_dispatches) == ["attempt-1"]
    scheduler._handle_dispatch_failure.assert_not_awaited()
    scheduler._semaphore_store.release.assert_not_called()

    release_confirmation.set()
    await settle_dispatches(scheduler)

    assert scheduler._pending_dispatches == {}
    scheduler.notify_event.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_dispatch_cycle_applies_confirmation_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    scheduler.dispatch_confirmation_max_in_flight = 1
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    confirmation_started = asyncio.Event()
    release_confirmation = asyncio.Event()

    async def wait_for_confirmation(*_args: object, **_kwargs: object) -> bool:
        confirmation_started.set()
        await release_confirmation.wait()
        return True

    scheduler._activate_and_enqueue_job = AsyncMock(side_effect=wait_for_confirmation)
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.side_effect = [
        selection_result([work_item], slots={"extract": 1}),
        selection_result(),
    ]
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.RESERVED
    }
    scheduler._activate_from_lease_db.return_value = {work_item.id: "attempt-1"}
    monkeypatch.setattr(group_dispatch, "uuid4", lambda: "attempt-1")
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    first = await scheduler.run_dispatch_cycle(cycle_index=1)
    await asyncio.wait_for(confirmation_started.wait(), timeout=0.1)
    second = await scheduler.run_dispatch_cycle(cycle_index=2)

    assert first == DispatchCycleResult(scheduled=True)
    assert second.scheduled is False
    assert len(scheduler._pending_dispatches) == 1
    assert scheduler._activate_and_enqueue_job.await_count == 1
    assert scheduler._activate_from_lease_db.await_count == 1

    release_confirmation.set()
    await settle_dispatches(scheduler)


@pytest.mark.asyncio
async def test_pending_dispatch_failure_settles_exact_attempt() -> None:
    scheduler = build_scheduler()
    scheduler._activate_and_enqueue_job.return_value = False
    work_item = SimpleNamespace(id="job-1", dag_id="dag-1")
    pending = _PendingDispatch(
        work_info=work_item,
        executor="extract",
        semaphore_owner=work_item.id,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )

    scheduler._start_pending_dispatch(pending)
    await settle_dispatches(scheduler)

    scheduler._handle_dispatch_failure.assert_awaited_once_with(
        work_item,
        "extract",
        work_item.id,
        False,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )
    assert scheduler._pending_dispatches == {}


@pytest.mark.asyncio
async def test_dispatch_cycle_reconciles_partial_database_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    leased = SimpleNamespace(
        id="job-leased",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    missing = SimpleNamespace(
        id="job-missing",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    selected = [leased, missing]
    scheduler.active_dags[leased.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = selected
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        selected, slots={"extract": 2}
    )
    scheduler._lease_jobs_db.return_value = {leased.id}
    scheduler.lease_reconciler = SimpleNamespace(
        reconcile_shortfall=AsyncMock(return_value=1)
    )
    scheduler._reserve_semaphore_slots.return_value = {
        leased.id: SemaphoreReservationStatus.RESERVED
    }
    scheduler._activate_from_lease_db.return_value = {leased.id: "attempt-1"}
    monkeypatch.setattr(group_dispatch, "uuid4", lambda: "attempt-1")
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 2},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await scheduler.run_dispatch_cycle(cycle_index=1)
    await settle_dispatches(scheduler)

    assert result == DispatchCycleResult(scheduled=True)
    scheduler._lease_jobs_db.assert_awaited_once_with(
        "extract", [leased.id, missing.id]
    )
    scheduler.lease_reconciler.reconcile_shortfall.assert_awaited_once_with(
        selected, {leased.id}
    )
    scheduler._reserve_semaphore_slots.assert_awaited_once_with(
        "extract", [leased], {leased.id: "attempt-1"}
    )
    scheduler._activate_from_lease_db.assert_awaited_once_with(
        [leased.id], {leased.id: "attempt-1"}
    )
    scheduler._activate_and_enqueue_job.assert_awaited_once_with(
        leased,
        run_owner="scheduler-1",
        run_attempt_id="attempt-1",
    )


@pytest.mark.asyncio
async def test_dispatch_cycle_releases_resources_when_database_activation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [work_item], slots={"extract": 1}
    )
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.RESERVED
    }
    scheduler._activate_from_lease_db.side_effect = RuntimeError("activation failed")
    monkeypatch.setattr(group_dispatch, "uuid4", lambda: "attempt-1")
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(scheduled=False)
    scheduler._release_lease_db.assert_awaited_once_with([work_item.id])
    scheduler.frontier.release_lease_local.assert_awaited_once_with(work_item.id)
    scheduler._semaphore_store.release.assert_called_once_with(
        "extract",
        work_item.id,
        owner=work_item.id,
        run_attempt_id="attempt-1",
    )
    scheduler._activate_and_enqueue_job.assert_not_awaited()
    scheduler._handle_dispatch_failure.assert_not_awaited()
    scheduler.notify_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_cycle_preserves_control_flow_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    regular = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    control_flow = SimpleNamespace(
        id="noop-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "noop://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[regular.dag_id] = object()
    scheduler.frontier.peek_ready.side_effect = [
        [control_flow, regular],
        [regular],
    ]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [regular], slots={"extract": 2}
    )
    scheduler._process_control_flow_candidates = AsyncMock(
        return_value=ControlFlowBatchResult(
            outcomes=(ControlFlowExecutionOutcome.COMPLETED,)
        )
    )
    scheduler._lease_jobs_db.return_value = {regular.id}
    scheduler._reserve_semaphore_slots.return_value = {
        regular.id: SemaphoreReservationStatus.CAPACITY_FULL
    }
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 2},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(scheduled=True)
    scheduler._process_control_flow_candidates.assert_awaited_once_with(
        [control_flow], 5
    )
    control_filter = scheduler.frontier.peek_ready.await_args.kwargs["filter_fn"]
    assert control_filter(control_flow) is True
    assert control_filter(regular) is False
    scheduler._activate_and_enqueue_job.assert_not_awaited()
    scheduler.notify_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_cycle_preserves_control_progress_when_regular_plan_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    regular = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    control_flow = SimpleNamespace(
        id="noop-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "noop://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[regular.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [control_flow]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [regular],
        ranked=[],
        requested=[],
        selected=[],
        slots={"extract": 1},
    )
    scheduler._process_control_flow_candidates = AsyncMock(
        return_value=ControlFlowBatchResult(
            outcomes=(ControlFlowExecutionOutcome.COMPLETED,)
        )
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(scheduled=True, wait_interval=0.0)
    scheduler._lease_jobs_db.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_cycle_drains_control_flow_with_zero_executor_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    control_flow = SimpleNamespace(
        id="noop-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "noop://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[control_flow.dag_id] = object()
    scheduler.frontier.peek_ready.side_effect = [[control_flow], []]
    scheduler._process_control_flow_candidates = AsyncMock(
        return_value=ControlFlowBatchResult(
            outcomes=(ControlFlowExecutionOutcome.COMPLETED,)
        )
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 0},
    )

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(scheduled=True, wait_interval=0.0)
    scheduler._process_control_flow_candidates.assert_awaited_once_with(
        [control_flow], 5
    )
    first_peek = scheduler.frontier.peek_ready.await_args_list[0]
    assert first_peek.kwargs["filter_fn"](control_flow) is True
    scheduler.scheduling_engine.select_ready.assert_awaited_once_with(
        slots_by_executor={"extract": 0},
        batch_size=100,
        dispatch_capacity=256,
        lease_ttl=5,
        resident_dag_ids={control_flow.dag_id},
        max_resident_dags=16,
    )


@pytest.mark.asyncio
async def test_dispatch_cycle_does_not_repeat_failed_control_flow_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    control_flow = SimpleNamespace(
        id="noop-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "noop://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[control_flow.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [control_flow]
    scheduler._process_control_flow_candidates = AsyncMock(
        return_value=ControlFlowBatchResult(
            outcomes=(ControlFlowExecutionOutcome.FAILED,)
        )
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(
        scheduled=False,
        wait_interval=scheduler_psql.SHORT_POLL_INTERVAL,
    )
    scheduler._process_control_flow_candidates.assert_awaited_once_with(
        [control_flow], 5
    )
    scheduler.frontier.peek_ready.assert_awaited_once()


@pytest.mark.asyncio
async def test_dispatch_cycles_drain_one_hundred_chained_control_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    frontier = MemoryFrontier()
    jobs = [
        SimpleNamespace(
            id=f"noop-{index}",
            dag_id="dag-chain",
            name="chain",
            priority=0,
            data={"metadata": {"on": "noop://default"}},
            state=WorkState.CREATED,
            start_after=None,
            dependencies=[] if index == 0 else [f"noop-{index - 1}"],
            job_level=100 - index,
            soft_sla=None,
            hard_sla=None,
        )
        for index in range(100)
    ]
    await frontier.add_dag(None, jobs)
    scheduler.frontier = frontier
    scheduler.active_dags["dag-chain"] = object()
    processed: list[str] = []

    async def complete_control_flow_wave(
        candidates: list[SimpleNamespace], lease_ttl: float
    ) -> ControlFlowBatchResult:
        taken = await frontier.take(
            [candidate.id for candidate in candidates],
            lease_ttl=lease_ttl,
        )
        for work_item in taken:
            processed.append(work_item.id)
            await frontier.on_job_completed(work_item.id)
        return ControlFlowBatchResult(
            outcomes=tuple(ControlFlowExecutionOutcome.COMPLETED for _ in taken)
        )

    scheduler._process_control_flow_candidates = AsyncMock(
        side_effect=complete_control_flow_wave
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 0},
    )

    for cycle_index in range(100):
        result = await scheduler.run_dispatch_cycle(cycle_index=cycle_index + 1)
        assert result == DispatchCycleResult(scheduled=True, wait_interval=0.0)

    idle = await scheduler.run_dispatch_cycle(cycle_index=101)

    assert idle == DispatchCycleResult(
        scheduled=False,
        wait_interval=scheduler_psql.SLOT_POLL_INTERVAL,
    )
    assert processed == [f"noop-{index}" for index in range(100)]
    assert scheduler._process_control_flow_candidates.await_count == 100
    assert all(job.state == WorkState.COMPLETED for job in jobs)


@pytest.mark.asyncio
async def test_dispatch_cycle_defers_existing_ticket_without_hot_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.RETRY,
        start_after=None,
    )
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [work_item], slots={"extract": 1}
    )
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.TICKET_EXISTS
    }
    scheduler.repository.defer_leased_job.return_value = True
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(scheduled=False)
    scheduler.repository.defer_leased_job.assert_awaited_once()
    assert work_item.start_after is not None
    assert scheduler._ticket_collision_counts == {work_item.id: 1}
    scheduler._release_lease_db.assert_not_awaited()
    scheduler.frontier.release_lease_local.assert_awaited_once_with(work_item.id)
    scheduler._activate_from_lease_db.assert_not_awaited()


@pytest.mark.asyncio
async def test_ticket_collision_delay_backs_off_and_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.RETRY,
        start_after=None,
    )
    scheduler.active_dags[work_item.dag_id] = object()
    scheduler.frontier.peek_ready.return_value = [work_item]
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        [work_item], slots={"extract": 1}
    )
    scheduler._lease_jobs_db.return_value = {work_item.id}
    scheduler._reserve_semaphore_slots.return_value = {
        work_item.id: SemaphoreReservationStatus.TICKET_EXISTS
    }
    scheduler.repository.defer_leased_job.return_value = True
    scheduler._ticket_collision_counts[work_item.id] = 20
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())
    monkeypatch.setattr(group_dispatch.random, "uniform", lambda _low, _high: 1.2)

    await scheduler.run_dispatch_cycle(cycle_index=1)

    assert scheduler._ticket_collision_counts[work_item.id] == 21
    deferred_call = scheduler.repository.defer_leased_job.await_args
    assert deferred_call.kwargs["delay_seconds"] == 30.0


@pytest.mark.asyncio
async def test_dispatch_cycle_does_not_count_control_flow_failure_as_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    control_flow = SimpleNamespace(
        id="noop-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "noop://default"}},
        state=WorkState.CREATED,
    )
    scheduler.active_dags[control_flow.dag_id] = object()
    scheduler.frontier.peek_ready.side_effect = [
        [control_flow],
        [],
    ]
    scheduler._process_control_flow_candidates = AsyncMock(
        return_value=ControlFlowBatchResult(
            outcomes=(ControlFlowExecutionOutcome.FAILED,)
        )
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )

    result = await scheduler.run_dispatch_cycle(cycle_index=1)

    assert result == DispatchCycleResult(
        scheduled=False,
        wait_interval=scheduler_psql.SHORT_POLL_INTERVAL,
    )
    scheduler.notify_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_control_flow_batch_separates_outcomes_from_reconciliation() -> None:
    scheduler = build_scheduler()
    jobs = [
        SimpleNamespace(
            id=job_id,
            dag_id="dag-1",
            name="extract",
            state=WorkState.CREATED,
        )
        for job_id in ("completed", "refused", "failed", "reconciled")
    ]
    scheduler.frontier.take.return_value = jobs
    scheduler._lease_jobs_db.return_value = {"completed", "refused", "failed"}
    scheduler.control_flow_service = SimpleNamespace(
        process_nodes=AsyncMock(
            return_value=[
                ControlFlowExecutionOutcome.COMPLETED,
                ControlFlowExecutionOutcome.ACTIVATION_REFUSED,
                ControlFlowExecutionOutcome.FAILED,
            ]
        )
    )
    scheduler.repository.get_jobs_by_ids = AsyncMock(
        return_value={"reconciled": SimpleNamespace(state=WorkState.COMPLETED)}
    )
    scheduler.frontier.on_job_completed = AsyncMock()

    result = await scheduler._process_control_flow_candidates(jobs, lease_ttl=5)

    assert result == ControlFlowBatchResult(
        outcomes=(
            ControlFlowExecutionOutcome.COMPLETED,
            ControlFlowExecutionOutcome.ACTIVATION_REFUSED,
            ControlFlowExecutionOutcome.FAILED,
        ),
        reconciled=1,
    )
    assert result.completed == 1
    assert result.made_progress is True
    scheduler.frontier.take.assert_awaited_once_with(
        ["completed", "refused", "failed", "reconciled"], lease_ttl=5
    )
    scheduler._lease_jobs_db.assert_awaited_once_with(
        "extract", ["completed", "refused", "failed", "reconciled"]
    )


@pytest.mark.asyncio
async def test_control_flow_partial_lease_lookup_failure_runs_granted_job() -> None:
    scheduler = build_scheduler()
    missed, granted = [
        SimpleNamespace(id=job_id, dag_id="dag", name="extract", state=WorkState.CREATED)
        for job_id in ("missed", "granted")
    ]
    scheduler.frontier.take.return_value = [missed, granted]
    scheduler._lease_jobs_db.return_value = {granted.id}
    scheduler.repository.get_jobs_by_ids = AsyncMock(side_effect=OSError("read failed"))
    scheduler.dag_service.evict_dag = AsyncMock()
    scheduler.control_flow_service = SimpleNamespace(
        process_nodes=AsyncMock(return_value=[ControlFlowExecutionOutcome.COMPLETED])
    )

    result = await scheduler._process_control_flow_candidates([missed, granted], 5)

    assert result.completed == 1 and result.reconciled == 0
    scheduler.repository.get_jobs_by_ids.assert_awaited_once_with([missed.id])
    scheduler.frontier.release_lease_local.assert_awaited_once_with(missed.id)
    scheduler.dag_service.evict_dag.assert_not_awaited()
    scheduler.control_flow_service.process_nodes.assert_awaited_once_with([granted])


@pytest.mark.asyncio
async def test_control_flow_partial_lease_resumes_only_the_local_active_attempt() -> None:
    scheduler = build_scheduler()
    jobs = [
        SimpleNamespace(id=job_id, dag_id="dag", name="extract", state=WorkState.CREATED)
        for job_id in ("owned", "foreign")
    ]
    local, peer = jobs
    observed = {
        wi.id: SimpleNamespace(
            id=wi.id,
            state=WorkState.ACTIVE,
            run_owner=owner,
            run_attempt_id=f"attempt-{wi.id}",
        )
        for wi, owner in ((local, scheduler.lease_owner), (peer, "peer"))
    }
    scheduler.frontier.take.return_value = jobs
    scheduler.frontier.update_job_state = AsyncMock(return_value=True)
    scheduler.repository.get_jobs_by_ids = AsyncMock(return_value=observed)
    scheduler.control_flow_service = SimpleNamespace(
        process_nodes=AsyncMock(return_value=[ControlFlowExecutionOutcome.COMPLETED])
    )

    result = await scheduler._process_control_flow_candidates(jobs, lease_ttl=5)

    assert result.completed == result.reconciled == 1
    scheduler.repository.get_jobs_by_ids.assert_awaited_once_with([local.id, peer.id])
    scheduler.control_flow_service.process_nodes.assert_awaited_once_with(
        [observed[local.id]]
    )
    scheduler.frontier.release_lease_local.assert_awaited_once_with(peer.id)


@pytest.mark.asyncio
async def test_control_flow_batch_releases_group_after_lease_error() -> None:
    scheduler = build_scheduler()
    extract_jobs = [
        SimpleNamespace(
            id=job_id,
            dag_id="dag-1",
            name="extract",
            state=WorkState.CREATED,
        )
        for job_id in ("extract-1", "extract-2")
    ]
    classify_job = SimpleNamespace(
        id="classify-1",
        dag_id="dag-1",
        name="classify",
        state=WorkState.CREATED,
    )
    scheduler.frontier.take.return_value = [*extract_jobs, classify_job]
    scheduler._lease_jobs_db.side_effect = [
        RuntimeError("database unavailable"),
        {classify_job.id},
    ]
    scheduler.control_flow_service = SimpleNamespace(
        process_nodes=AsyncMock(return_value=[ControlFlowExecutionOutcome.COMPLETED])
    )

    result = await scheduler._process_control_flow_candidates(
        [*extract_jobs, classify_job], lease_ttl=5
    )

    assert result.completed == 1
    assert scheduler._lease_jobs_db.await_args_list[0].args == (
        "extract",
        ["extract-1", "extract-2"],
    )
    assert scheduler._lease_jobs_db.await_args_list[1].args == (
        "classify",
        ["classify-1"],
    )
    assert [
        call.args for call in scheduler.frontier.release_lease_local.await_args_list
    ] == [
        ("extract-1",),
        ("extract-2",),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exit_path",
    [
        "gateway_not_ready",
        "paused",
        "no_candidates",
        "no_planner_picks",
        "no_database_leases",
    ],
)
async def test_dispatch_cycle_compacts_on_cadence_before_early_return(
    exit_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    work_item = SimpleNamespace(
        id="job-1",
        dag_id="dag-1",
        name="extract",
        data={"metadata": {"on": "extract://default"}},
        state=WorkState.CREATED,
    )
    monkeypatch.setattr(
        scheduler_psql,
        "available_slots_by_executor",
        lambda _sem: {"extract": 1},
    )
    monkeypatch.setattr(scheduler_psql, "debug_candidates_and_plan", AsyncMock())

    if exit_path == "gateway_not_ready":
        scheduler._gateway_ready_event = asyncio.Event()
    elif exit_path == "paused":
        scheduler._paused = True
    elif exit_path in {"no_planner_picks", "no_database_leases"}:
        scheduler.frontier.peek_ready.return_value = [work_item]
        scheduler.scheduling_engine.select_ready.return_value = selection_result(
            [work_item],
            ranked=[],
            requested=[],
            selected=[],
            slots={"extract": 1},
        )
        if exit_path == "no_database_leases":
            scheduler.scheduling_engine.select_ready.return_value = selection_result(
                [work_item], slots={"extract": 1}
            )

    await scheduler.run_dispatch_cycle(cycle_index=20)

    scheduler.frontier.compact_ready_heap.assert_awaited_once_with(max_scan=10000)


@pytest.mark.asyncio
async def test_dispatch_cycle_skips_compaction_off_cadence() -> None:
    scheduler = build_scheduler()
    scheduler._gateway_ready_event = asyncio.Event()

    await scheduler.run_dispatch_cycle(cycle_index=19)

    scheduler.frontier.compact_ready_heap.assert_not_awaited()


@pytest.mark.asyncio
async def test_poll_uses_cycle_wait_interval_for_the_next_wake() -> None:
    scheduler = build_scheduler()
    results = [
        DispatchCycleResult(scheduled=False, wait_interval=0.1),
        DispatchCycleResult(scheduled=True),
    ]

    async def run_dispatch_cycle(_cycle_index: int) -> DispatchCycleResult:
        result = results.pop(0)
        if not results:
            scheduler.running = False
        return result

    scheduler.run_dispatch_cycle = AsyncMock(side_effect=run_dispatch_cycle)

    await scheduler._poll()

    assert scheduler._wait_for_dispatch_wake.await_args_list[1].args == (0.1,)
    assert scheduler.run_dispatch_cycle.await_count == 2
    assert [call.args[0] for call in scheduler.run_dispatch_cycle.await_args_list] == [
        0,
        1,
    ]
    assert scheduler._fetch_counter == 2


@pytest.mark.asyncio
async def test_poll_drains_scheduled_cycles_before_waiting_again() -> None:
    scheduler = build_scheduler()
    results = [
        DispatchCycleResult(scheduled=True),
        DispatchCycleResult(scheduled=False, wait_interval=0.1),
        DispatchCycleResult(scheduled=False),
    ]

    async def run_dispatch_cycle(_cycle_index: int) -> DispatchCycleResult:
        result = results.pop(0)
        if not results:
            scheduler.running = False
        return result

    scheduler.run_dispatch_cycle = AsyncMock(side_effect=run_dispatch_cycle)

    await scheduler._poll()

    assert scheduler._wait_for_dispatch_wake.await_count == 2
    assert [
        call.args[0] for call in scheduler._wait_for_dispatch_wake.await_args_list
    ] == [
        scheduler_psql.INIT_POLL_PERIOD,
        0.1,
    ]
    assert [call.args[0] for call in scheduler.run_dispatch_cycle.await_args_list] == [
        0,
        1,
        2,
    ]
    assert scheduler._fetch_counter == 3


@pytest.mark.asyncio
async def test_poll_traces_wait_and_cycle_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_scheduler()
    scheduler._wait_for_dispatch_wake = AsyncMock(return_value=True)
    scheduler.run_dispatch_cycle = AsyncMock()
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(scheduler_psql, "scheduler_trace_enabled", lambda: True)
    monkeypatch.setattr(
        scheduler_psql,
        "scheduler_trace",
        lambda event, **fields: events.append((event, fields)),
    )

    async def stop_after_cycle(_cycle_index: int) -> DispatchCycleResult:
        scheduler.running = False
        return DispatchCycleResult(scheduled=False)

    scheduler.run_dispatch_cycle.side_effect = stop_after_cycle

    await scheduler._poll()

    wait_event = next(
        fields
        for event, fields in events
        if event == "scheduler_dispatch_wait_completed"
    )
    cycle_event = next(
        fields
        for event, fields in events
        if event == "scheduler_dispatch_cycle_started"
    )
    assert wait_event["outcome"] == "wake"
    assert wait_event["elapsed_ms"] >= 0.0
    assert cycle_event["trigger"] == "wake"
    assert cycle_event["wait_to_cycle_ms"] >= 0.0


@pytest.mark.asyncio
async def test_poll_logs_cycle_percentiles_on_elapsed_cadence(monkeypatch) -> None:
    scheduler = build_scheduler()
    scheduler.cycle_log_interval_seconds = 1.0
    results = [
        DispatchCycleResult(scheduled=False),
        DispatchCycleResult(scheduled=False),
    ]

    async def run_dispatch_cycle(_cycle_index: int) -> DispatchCycleResult:
        result = results.pop(0)
        if not results:
            scheduler.running = False
        return result

    scheduler.run_dispatch_cycle = AsyncMock(side_effect=run_dispatch_cycle)
    perf_counter_values = iter((0.0, 0.0, 0.1, 0.5, 0.5, 0.6, 1.1))
    monkeypatch.setattr(
        scheduler_psql.time,
        "perf_counter",
        lambda: next(perf_counter_values),
    )

    await scheduler._poll()

    message, *values = scheduler.logger.info.call_args_list[-1].args
    assert message == (
        "[poll] Cycle stats (%.1fs, %d cycles): "
        "total_ms(avg/p95/max)=%.1f/%.1f/%.1f | "
        "active_ms(avg/p95/max)=%.1f/%.1f/%.1f | "
        "wait=%.1fs | idle_streak=%d"
    )
    assert values[:8] == pytest.approx(
        [1.1, 2, 550.0, 600.0, 600.0, 450.0, 500.0, 500.0]
    )


async def test_release_db_leases_once_per_rejected_reservation_batch() -> None:
    scheduler = build_scheduler()
    outcomes = {
        'one': SemaphoreReservationStatus.CONTENTION,
        'two': SemaphoreReservationStatus.CAPACITY_FULL,
        'held': SemaphoreReservationStatus.TICKET_EXISTS,
    }
    jobs = [
        SimpleNamespace(
            id=key,
            dag_id='dag',
            name='queue',
            data={'metadata': {'on': 'executor://work'}},
            state=WorkState.CREATED,
        )
        for key in outcomes
    ]
    slots = {'executor': len(jobs)}
    scheduler.active_dags['dag'] = object()
    scheduler._semaphore_store.available_count_all.return_value = slots
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        jobs, slots=slots
    )
    scheduler._lease_jobs_db.return_value = set(outcomes)
    scheduler._reserve_semaphore_slots.return_value = outcomes
    scheduler.repository.defer_leased_job.return_value = True

    await scheduler.run_dispatch_cycle(1)

    scheduler._release_lease_db.assert_awaited_once_with(['one', 'two'])
    scheduler.repository.defer_leased_job.assert_awaited_once()
    assert {
        c.args[0] for c in scheduler.frontier.release_lease_local.await_args_list
    } == set(outcomes)
    scheduler._activate_from_lease_db.assert_not_awaited()


@pytest.mark.parametrize("fault", [RuntimeError, asyncio.CancelledError])
async def test_activated_attempt_is_registered_before_next_group_cleanup(fault) -> None:
    scheduler = build_scheduler()
    slots = {"first": 1, "second": 1}
    jobs = [
        SimpleNamespace(
            id=executor,
            dag_id="dag",
            name="extract",
            data={"metadata": {"on": executor + "://default"}},
            state=WorkState.CREATED,
        )
        for executor in slots
    ]
    scheduler.active_dags["dag"] = object()
    scheduler._semaphore_store.available_count_all.return_value = slots
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        jobs, slots=slots
    )
    scheduler._lease_jobs_db.return_value = set(slots)
    scheduler._reserve_semaphore_slots.side_effect = [
        {"first": SemaphoreReservationStatus.RESERVED},
        {"second": SemaphoreReservationStatus.CONTENTION},
    ]
    scheduler._activate_from_lease_db.return_value = {"first": "attempt-first"}
    scheduler._release_lease_db.side_effect = fault()

    with pytest.raises(fault):
        await scheduler.run_dispatch_cycle(1)
    await settle_dispatches(scheduler)
    scheduler._activate_and_enqueue_job.assert_awaited_once_with(
        jobs[0], run_owner=scheduler.lease_owner, run_attempt_id="attempt-first"
    )


@pytest.mark.parametrize("fault", [RuntimeError, asyncio.CancelledError])
async def test_partial_activation_registers_whole_group_before_cleanup(fault) -> None:
    scheduler = build_scheduler()
    jobs = [
        SimpleNamespace(
            id=job_id,
            dag_id="dag",
            name="extract",
            data={"metadata": {"on": "extract://default"}},
            state=WorkState.CREATED,
        )
        for job_id in ("miss", "first", "second")
    ]
    scheduler.active_dags["dag"] = object()
    scheduler._semaphore_store.available_count_all.return_value = {"extract": 3}
    scheduler.scheduling_engine.select_ready.return_value = selection_result(
        jobs, slots={"extract": 3}
    )
    scheduler._lease_jobs_db.return_value = {job.id for job in jobs}
    scheduler._reserve_semaphore_slots.return_value = {
        job.id: SemaphoreReservationStatus.RESERVED for job in jobs
    }
    attempts = {"first": "attempt-first", "second": "attempt-second"}
    scheduler._activate_from_lease_db.return_value = attempts

    async def interrupt_cleanup(job_id: str) -> None:
        assert job_id == "miss"
        assert set(scheduler._pending_dispatches) == set(attempts.values())
        raise fault()

    scheduler.frontier.release_lease_local.side_effect = interrupt_cleanup
    with pytest.raises(fault):
        await scheduler.run_dispatch_cycle(1)
    await settle_dispatches(scheduler)

    scheduler._release_lease_db.assert_awaited_once_with(["miss"])
    assert [
        (call.args[0].id, call.kwargs["run_attempt_id"])
        for call in scheduler._activate_and_enqueue_job.await_args_list
    ] == list(attempts.items())


async def test_slow_capacity_read_allows_gateway_loop_to_run() -> None:
    import threading

    scheduler = build_scheduler()
    loop = asyncio.get_running_loop()
    progress = threading.Event()

    def read_capacity() -> dict[str, int]:
        loop.call_soon_threadsafe(progress.set)
        assert progress.wait(timeout=1), "capacity snapshot blocked the gateway loop"
        return {}

    scheduler._semaphore_store.available_count_all.side_effect = read_capacity
    await scheduler.run_dispatch_cycle(1)


async def test_shortfall_refreshes_deferred_candidates_in_one_read() -> None:
    from datetime import datetime, timedelta, timezone

    from tests.unit.scheduler.test_memory_frontier_deferred import job

    scheduler = build_scheduler()
    scheduler.frontier = MemoryFrontier()
    scheduler._job_cache = {}
    now = datetime.now(timezone.utc)
    jobs = [job(str(index), now) for index in range(32)]
    await scheduler.frontier.add_dag(None, jobs)
    await scheduler.frontier.take([wi.id for wi in jobs])
    later = now + timedelta(minutes=1)
    scheduler.repository.get_jobs_by_ids = AsyncMock(
        return_value={
            wi.id: wi.model_copy(update={"start_after": later}) for wi in jobs
        }
    )
    await scheduler._build_lease_reconciler().reconcile_shortfall(jobs, set())
    scheduler.repository.get_jobs_by_ids.assert_awaited_once_with(
        [wi.id for wi in jobs]
    )
    assert await scheduler.frontier.peek_ready(32) == []


@pytest.mark.parametrize("notice", ["retry", "completed", "cancelled"])
@pytest.mark.parametrize("notice_first", [False, True])
async def test_peer_acquisition_observation_yields_to_job_notice(
    notice: str, notice_first: bool
) -> None:
    import time
    from datetime import datetime, timezone

    from tests.unit.scheduler.test_memory_frontier_deferred import job

    scheduler = build_scheduler()
    scheduler.frontier = MemoryFrontier()
    scheduler._job_cache = {}
    scheduler.lease_owner = "self"
    now = datetime.now(timezone.utc)
    wi = job("contested", now)
    await scheduler.frontier.add_dag(None, [wi])
    await scheduler.frontier.take([wi.id])
    observed = wi.model_copy()
    observed._observed_acquisition_lease = ("peer", time.monotonic() + 60)

    async def notify() -> None:
        if notice == "retry":
            await scheduler.frontier.on_job_retry(wi.id, wi, start_after=now)
        elif notice == "completed":
            await scheduler.frontier.on_job_completed(wi.id)
        else:
            await scheduler.frontier.on_job_cancelled(wi.id)
        scheduler._job_cache[wi.id] = wi

    if notice_first:
        await notify()
    await scheduler._build_lease_reconciler().reconcile_observed(
        wi, observed, context="test"
    )
    if not notice_first:
        await notify()
    assert scheduler._job_cache[wi.id] is wi
    assert wi.id not in scheduler.frontier.leased_until
    assert await scheduler.frontier.peek_ready(1) == ([wi] if notice == "retry" else [])


async def test_shortfall_read_failure_preserves_dag_and_releases_local_claims() -> None:
    scheduler = build_scheduler()
    missed = [SimpleNamespace(id=i, dag_id="dag") for i in ("miss-1", "miss-2")]
    leased = SimpleNamespace(id="leased", dag_id="dag")
    scheduler.repository.get_jobs_by_ids = AsyncMock(side_effect=OSError("read failed"))
    scheduler.repository.release_lease = AsyncMock()
    scheduler.dag_service.evict_dag = AsyncMock()
    claimed = {leased.id}

    reconciled = await scheduler.lease_reconciler.reconcile_shortfall(
        [leased, *missed], claimed
    )
    assert reconciled == 0
    assert claimed == {leased.id}
    assert [
        c.args[0] for c in scheduler.frontier.release_lease_local.await_args_list
    ] == [w.id for w in missed]
    scheduler.dag_service.evict_dag.assert_not_awaited()
    scheduler.repository.release_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_idle_frontier_skips_distributed_capacity_read() -> None:
    from datetime import datetime, timezone

    from tests.unit.scheduler.test_memory_frontier_deferred import job

    scheduler = build_scheduler()
    scheduler.frontier = MemoryFrontier()
    scheduler._semaphore_store.available_count_all.return_value = {"extract": 1}
    result = await scheduler.run_dispatch_cycle(1)
    assert result == DispatchCycleResult(
        scheduled=False, wait_interval=SLOT_POLL_INTERVAL
    )
    scheduler._semaphore_store.available_count_all.assert_not_called()
    scheduler.scheduling_engine.select_ready.assert_not_awaited()

    await scheduler.frontier.add_dag(None, [job("wake", datetime.now(timezone.utc))])
    await scheduler.run_dispatch_cycle(2)
    scheduler._semaphore_store.available_count_all.assert_called_once()
    scheduler.scheduling_engine.select_ready.assert_awaited_once()
