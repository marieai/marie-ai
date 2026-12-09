from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from marie.job.common import JobInfo, JobStatus
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.state import WorkState
from tests.unit.scheduler.services.test_attempt_lifecycle_service import build_service
from tests.unit.scheduler.test_stopped_attempt_fencing import (
    ATTEMPT_A,
    ATTEMPT_B,
    JOB_ID,
    build_scheduler,
    build_work_item,
)


async def test_event_and_storage_repair_deliver_suspension_receipt() -> None:
    work_item = build_work_item()
    scheduler = build_scheduler(work_item, set())
    transition = AsyncMock(return_value=True)
    scheduler.attempt_lifecycle_service = SimpleNamespace(
        transition_terminal=transition
    )
    runtime_env = {"job_suspension": {"id": JOB_ID, "generation": 1}}
    await scheduler.handle_job_event(
        JobStatus.SUSPENDED.value,
        {
            "job_id": JOB_ID,
            "run_owner": "owner-a",
            "run_attempt_id": ATTEMPT_A,
            "jobinfo_replace_kwargs": {"runtime_env": runtime_env},
        },
    )
    assert transition.await_count == 1
    assert transition.await_args.kwargs["runtime_env"] == runtime_env
    assert transition.await_args.kwargs["run_attempt_id"] == ATTEMPT_A
    work_item.state = WorkState.SUSPENDED
    repaired = await scheduler._sync_terminal_job_state(
        JOB_ID,
        work_item,
        JobInfo(
            status=JobStatus.SUSPENDED,
            entrypoint="extract://default",
            run_owner="owner-a",
            run_attempt_id=ATTEMPT_A,
            runtime_env=runtime_env,
        ),
        min_sync_interval_seconds=300,
    )
    assert repaired
    assert transition.await_count == 2
    assert transition.await_args.kwargs["source"] == "storage_sync"


async def test_lease_miss_removes_suspended_job_from_dispatch() -> None:
    item = build_work_item()
    scheduler = build_scheduler(item, set())
    frontier = MemoryFrontier()
    scheduler.frontier = frontier
    frontier.jobs_by_id[JOB_ID] = item
    frontier.leased_until[JOB_ID] = float("inf")
    db_item = SimpleNamespace(state=WorkState.SUSPENDED)
    assert await scheduler._reconcile_db_lease_miss(item, db_item, context="test")
    assert item.state == WorkState.SUSPENDED
    assert JOB_ID not in frontier.leased_until


async def test_old_suspension_does_not_drop_new_attempt_local_lease() -> None:
    item = build_work_item()
    frontier = MemoryFrontier()
    frontier.jobs_by_id[JOB_ID] = item
    frontier.leased_until[JOB_ID] = float("inf")
    assert not await frontier.on_job_suspended(JOB_ID, ATTEMPT_A)
    assert item.run_attempt_id == ATTEMPT_B
    assert item.state == WorkState.ACTIVE
    assert JOB_ID in frontier.leased_until


async def test_stale_active_observation_cannot_replace_new_local_attempt() -> None:
    item = build_work_item()
    frontier = MemoryFrontier()
    frontier.jobs_by_id[JOB_ID] = item
    frontier.leased_until[JOB_ID] = float("inf")
    assert not await frontier.update_job_state(
        JOB_ID, WorkState.ACTIVE, run_owner="old-owner", run_attempt_id=ATTEMPT_A
    )
    assert item.run_attempt_id == ATTEMPT_B
    assert JOB_ID in frontier.leased_until


@pytest.mark.parametrize(
    "state", [WorkState.CANCELLED, WorkState.CREATED, WorkState.COMPLETED]
)
async def test_old_suspension_does_not_overwrite_newer_local_transition(
    state: WorkState,
) -> None:
    item = build_work_item()
    item.state = state
    item.run_attempt_id = None
    frontier = MemoryFrontier()
    frontier.jobs_by_id[JOB_ID] = item
    assert not await frontier.on_job_suspended(JOB_ID, ATTEMPT_A)
    assert item.state == state


@pytest.mark.parametrize(
    "runtime_env",
    [
        None,
        {},
        {"job_suspension": {}},
        {"job_suspension": {"id": "bad-id", "generation": 1}},
        {"job_suspension": {"id": JOB_ID, "generation": True}},
        {"job_suspension": {"id": JOB_ID, "generation": 0}},
        {"job_suspension": {"id": JOB_ID, "generation": 1, "checkpoint": "private"}},
        {"job_suspension": {"id": JOB_ID, "generation": 1}, "job_output": {}},
        {"job_suspension": {"id": JOB_ID, "generation": 1}, "job_output": None},
    ],
)
async def test_invalid_suspension_receipt_cannot_release_capacity(
    runtime_env: object,
) -> None:
    context = build_service()
    store = SimpleNamespace(acknowledge=AsyncMock())
    released = AsyncMock()
    context.service._suspension_store = store
    context.service._release_attempt_callback = released
    assert not await context.service.transition_terminal(
        JOB_ID,
        context.work_item,
        JobStatus.SUSPENDED,
        run_owner="owner-a",
        run_attempt_id=ATTEMPT_A,
        source="job_event",
        runtime_env=runtime_env,
    )
    assert context.work_item.state == WorkState.ACTIVE
    store.acknowledge.assert_not_awaited()
    released.assert_not_awaited()


async def test_suspension_release_uses_origin_attempt_identity() -> None:
    scheduler = build_scheduler(build_work_item(), set())
    await scheduler._release_attempt_capacity(build_work_item(), ATTEMPT_A)
    scheduler._semaphore_store.release.assert_called_once_with(
        "extract",
        JOB_ID,
        owner=JOB_ID,
        run_attempt_id=ATTEMPT_A,
    )
