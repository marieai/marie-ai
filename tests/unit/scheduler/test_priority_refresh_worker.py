import asyncio
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import marie.scheduler.memory_frontier as frontier_module
import marie.scheduler.services.priority_refresh_worker as priority_module
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.services.priority_refresh_worker import (
    PriorityRefreshResult,
    PriorityRefreshWorker,
)
from marie.scheduler.services.scheduler_runtime import SchedulerRuntime
from marie.scheduler.state import WorkState


def build_worker(*, timeout: float = 1.0) -> PriorityRefreshWorker:
    settings = SimpleNamespace(
        priority_refresh_enabled=True,
        priority_refresh_interval=10,
        priority_refresh_interval_seconds=5.0,
        priority_refresh_timeout_seconds=timeout,
        priority_refresh_hydrate_limit=100,
        sla_warning_top_n=5,
    )
    return PriorityRefreshWorker(settings, MagicMock(spec=MemoryFrontier), MagicMock())


def build_frontier(job_count: int = 600) -> MemoryFrontier:
    frontier = MemoryFrontier()
    start_after = datetime.now(timezone.utc) - timedelta(seconds=1)
    for index in range(job_count):
        work_item = WorkInfo.model_construct(
            id=f"job-{index}",
            dag_id=f"dag-{index // 10}",
            name="extract",
            priority=0,
            data={"metadata": {"on": "extract://default"}},
            state=WorkState.CREATED,
            retry_limit=0,
            retry_delay=0,
            retry_backoff=False,
            start_after=start_after,
            expire_in_seconds=0,
            keep_until=start_after,
            job_level=0,
            soft_sla=None,
            hard_sla=None,
        )
        frontier.jobs_by_id[work_item.id] = work_item
        frontier.dag_nodes[work_item.dag_id].add(work_item.id)
        frontier.unmet_count[work_item.id] = 0
        frontier._push_ready(work_item)
    return frontier


async def wait_until(predicate, timeout: float = 1.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_priority_refresh_worker_coalesces_pending_requests() -> None:
    refresher = build_worker()
    first_refresh_release = asyncio.Event()
    sources: list[str] = []

    async def refresh(_dags, _submissions, *, source: str) -> PriorityRefreshResult:
        sources.append(source)
        if len(sources) == 1:
            await first_refresh_release.wait()
        return PriorityRefreshResult(refresh_id=len(sources))

    refresher.refresh = refresh
    worker = asyncio.create_task(
        refresher.run(MagicMock(), SimpleNamespace(submission_count=0), lambda: True)
    )

    refresher.request("first", submission_count=0)
    await wait_until(lambda: sources == ["first"])
    refresher.request("second", submission_count=0)
    refresher.request("latest", submission_count=0)
    first_refresh_release.set()
    await wait_until(lambda: len(sources) == 2)

    assert sources == ["first", "latest"]

    worker.cancel()
    await worker


@pytest.mark.asyncio
async def test_priority_refresh_worker_enforces_timeout() -> None:
    refresher = build_worker(timeout=0.01)

    async def refresh(_dags, _submissions, *, source: str) -> PriorityRefreshResult:
        await asyncio.Event().wait()
        return PriorityRefreshResult(refresh_id=1)

    refresher.refresh = refresh
    worker = asyncio.create_task(
        refresher.run(MagicMock(), SimpleNamespace(submission_count=0), lambda: True)
    )

    refresher.request("timeout-test", submission_count=0)
    await wait_until(lambda: refresher.logger.warning.called)

    refresher.logger.warning.assert_called_once()
    assert refresher._refreshing is False

    worker.cancel()
    await worker


@pytest.mark.asyncio
async def test_priority_refresh_worker_emits_only_failure_for_failed_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresher = build_worker()
    trace_events: list[str] = []
    monkeypatch.setattr(
        priority_module,
        "scheduler_trace",
        lambda event, **_fields: trace_events.append(event),
    )
    refresher.refresh = AsyncMock(
        return_value=PriorityRefreshResult(refresh_id=7, error="database failed")
    )
    worker = asyncio.create_task(
        refresher.run(MagicMock(), SimpleNamespace(submission_count=0), lambda: True)
    )

    refresher.request("failure-test", submission_count=0)
    await wait_until(lambda: "scheduler_priority_refresh_failed" in trace_events)

    assert trace_events.count("scheduler_priority_refresh_failed") == 1
    assert "scheduler_priority_refresh_completed" not in trace_events
    assert "scheduler_priority_refresh_done" not in trace_events
    assert "scheduler_priority_refresh_returned" not in trace_events

    worker.cancel()
    await worker


@pytest.mark.asyncio
async def test_priority_refresh_worker_emits_only_completed_for_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresher = build_worker()
    trace_events: list[str] = []
    monkeypatch.setattr(
        priority_module,
        "scheduler_trace",
        lambda event, **_fields: trace_events.append(event),
    )
    refresher.refresh = AsyncMock(return_value=PriorityRefreshResult(refresh_id=8))
    worker = asyncio.create_task(
        refresher.run(MagicMock(), SimpleNamespace(submission_count=0), lambda: True)
    )

    refresher.request("success-test", submission_count=0)
    await wait_until(lambda: "scheduler_priority_refresh_completed" in trace_events)

    assert trace_events.count("scheduler_priority_refresh_completed") == 1
    assert "scheduler_priority_refresh_failed" not in trace_events
    assert "scheduler_priority_refresh_done" not in trace_events
    assert "scheduler_priority_refresh_returned" not in trace_events

    worker.cancel()
    await worker


@pytest.mark.asyncio
async def test_refresh_job_priorities_returns_typed_failure() -> None:
    refresher = build_worker()
    dags = SimpleNamespace(
        refresh_frontier_priorities=AsyncMock(
            side_effect=RuntimeError("database failed")
        )
    )

    result = await refresher.refresh(
        dags, SimpleNamespace(submission_count=0), source="test"
    )

    assert result == PriorityRefreshResult(refresh_id=1, error="database failed")


@pytest.mark.asyncio
async def test_priority_refresh_reports_hard_sla_misses() -> None:
    refresher = build_worker()
    dags = SimpleNamespace(
        refresh_frontier_priorities=AsyncMock(
            return_value={"tracked": 1, "fetched": 1, "changed": 0}
        )
    )
    refresher.frontier = SimpleNamespace(
        refresh_ready_ordering=AsyncMock(),
        priority_refresh_summary=AsyncMock(
            return_value={
                "totals": {"jobs": 1, "dags": 1, "ready": 1, "blocked": 0},
                "sla": {"tracked": 1, "hard_missed": 1},
            }
        ),
    )

    result = await refresher.refresh(
        dags, SimpleNamespace(submission_count=0), source="test"
    )

    assert result == PriorityRefreshResult(refresh_id=1)
    refresher.logger.warning.assert_called_once_with(
        "[SLA] 1 jobs have missed hard SLA; planner ranking continues to prefer them"
    )


@pytest.mark.asyncio
async def test_restart_refreshes_the_reopened_dag_service() -> None:
    refresher = build_worker()
    runtime = SchedulerRuntime(refresher.logger)
    refresher.frontier.priority_refresh_summary.return_value = {"totals": {}}
    for generation in (1, 2):
        dags = SimpleNamespace(refresh_frontier_priorities=AsyncMock(return_value={}))
        submissions = SimpleNamespace(submission_count=generation * 10)
        refresher.request("before_start", submission_count=0)
        refresher.start(runtime, dags, submissions, lambda: True)
        try:
            await asyncio.sleep(0)
            dags.refresh_frontier_priorities.assert_not_awaited()
            refresher._next_refresh_at = 0
            refresher.request_if_due(submissions.submission_count)
            await wait_until(
                lambda: (
                    not refresher._refreshing
                    and dags.refresh_frontier_priorities.await_count == 1
                )
            )
            dags.refresh_frontier_priorities.assert_awaited_once_with(
                hydrate_missing_limit=100,
                refresh_id=generation,
                source="scheduler_loop",
            )
        finally:
            await runtime.stop({}, timeout=1)


@pytest.mark.asyncio
async def test_ready_order_refresh_cancellation_preserves_heap() -> None:
    frontier = build_frontier()
    original_heap = list(frontier._ready_heap)
    original_versions = dict(frontier._ver)
    original_sequence = frontier._seq
    task = asyncio.create_task(frontier.refresh_ready_ordering())

    await asyncio.sleep(0)

    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert frontier._ready_heap == original_heap
    assert dict(frontier._ver) == original_versions
    assert frontier._seq == original_sequence


@pytest.mark.asyncio
async def test_priority_update_cancellation_preserves_priorities_and_heap() -> None:
    frontier = build_frontier()
    original_heap = list(frontier._ready_heap)
    original_versions = dict(frontier._ver)
    priorities = {job_id: 10 for job_id in frontier.jobs_by_id}
    task = asyncio.create_task(frontier.refresh_priorities(priorities))

    await asyncio.sleep(0)

    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(work_item.priority == 0 for work_item in frontier.jobs_by_id.values())
    assert frontier._ready_heap == original_heap
    assert dict(frontier._ver) == original_versions


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['summary', 'priority_refresh_summary'])
async def test_frontier_summary_is_cancellable(method: str) -> None:
    frontier = build_frontier()
    task = asyncio.create_task(getattr(frontier, method)(top_n=5))

    await asyncio.sleep(0)

    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_priority_refresh_summary_matches_frontier_summary() -> None:
    frontier = build_frontier(job_count=10)

    refresh_summary = await frontier.priority_refresh_summary(top_n=5)
    full_summary = await frontier.summary(detail=True, top_n=5)

    assert refresh_summary["totals"] == full_summary["totals"]
    assert refresh_summary["sla"] == full_summary["sla"]


async def test_frontier_summary_keeps_loop_responsive_and_snapshots_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier = build_frontier(job_count=1)
    frontier.jobs_by_id['job-0'].soft_sla = datetime.now(timezone.utc) - timedelta(
        hours=1
    )
    main_thread = threading.get_ident()
    started = threading.Event()
    release = threading.Event()
    summarize = frontier_module.summarize_sla_work_items

    def blocking_summary(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assert threading.get_ident() != main_thread, (
            'SLA computation blocks the event loop'
        )
        started.set()
        assert release.wait(2), 'Frontier mutations blocked behind summary computation'
        return summarize(*args, **kwargs)

    monkeypatch.setattr(frontier_module, 'summarize_sla_work_items', blocking_summary)

    task = asyncio.create_task(frontier.summary(detail=True))
    try:
        async with asyncio.timeout(2):
            while not started.is_set():
                if task.done():
                    await task
                await asyncio.sleep(0)
            await frontier.update_job_state('job-0', WorkState.COMPLETED)
            await frontier.refresh_priorities({'job-0': 42})
            assert not task.done()
            release.set()
            result = await task
        assert result["totals"]["ready"] == 1
        assert result["sla"]["tracked"] == 1
        assert result["sla"]['soft_missed'] == 1
        assert result["sla"]['top_urgent'][0]['priority'] == 0
        assert frontier.jobs_by_id['job-0'].state is WorkState.COMPLETED
        assert frontier.jobs_by_id['job-0'].priority == 42
    finally:
        release.set()
        if not task.done():
            await task
