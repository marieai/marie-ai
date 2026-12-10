import asyncio
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from marie.query_planner.base import QueryPlan
from marie.scheduler.memory_frontier import MemoryFrontier
from marie.scheduler.models import WorkInfo
from marie.scheduler.services.dag_management_service import DAGManagementService
from marie.scheduler.state import WorkState


class FakeRepository:
    def __init__(
        self,
        priorities,
        hydratable_dags,
        hydratable_jobs=None,
        mark_dag_active_result=True,
    ):
        self._priorities = priorities
        self._hydratable_dags = hydratable_dags
        self._hydratable_jobs = hydratable_jobs or {}
        self._mark_dag_active_result = mark_dag_active_result
        self.marked_active_dags = []
        self.admission_candidate_calls = []
        self.hydratable_job_calls = []
        self._closed = []
        self._rows = []

    async def get_job_priorities(self, job_ids):
        return {
            jid: self._priorities[jid] for jid in job_ids if jid in self._priorities
        }

    async def mark_dag_as_active(self, dag_id, *, subscribed_queues):
        self.marked_active_dags.append(dag_id)
        return self._mark_dag_active_result

    async def load_dag_and_jobs(self, dag_id, *, subscribed_queues):
        for candidate_dag_id, serialized_dag in self._hydratable_dags:
            if str(candidate_dag_id) == str(dag_id):
                rows = [
                    (dag_id, job) for job in self._hydratable_jobs.get(str(dag_id), [])
                ]
                return serialized_dag, rows
        return None, []

    async def load_admission_batch(
        self,
        *,
        limit,
        sla_interval_seconds,
        excluded_dag_ids=(),
        subscribed_queues,
    ):
        self.admission_candidate_calls.append(
            (limit, sla_interval_seconds, tuple(excluded_dag_ids))
        )
        rows = [
            row for row in self._hydratable_dags if str(row[0]) not in excluded_dag_ids
        ]
        candidates = rows[:limit]
        self.hydratable_job_calls.append(tuple(dag_id for dag_id, _ in candidates))
        return [
            (dag_id, plan, self._hydratable_jobs.get(dag_id, []))
            for dag_id, plan in candidates
        ]

    async def get_active_dag_ids(self, dag_ids):
        return set(map(str, dag_ids))


def make_wi(
    job_id: str,
    dag_id: str,
    entrypoint: str,
    *,
    deps=None,
    state=WorkState.CREATED,
    level: int = 0,
    soft_sla=None,
    hard_sla=None,
):
    now = datetime.now(timezone.utc)
    wi = WorkInfo(
        id=job_id,
        dag_id=dag_id,
        name=job_id,
        priority=1,
        data={"metadata": {"on": entrypoint}},
        state=state,
        retry_limit=0,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=3600,
        keep_until=now + timedelta(days=1),
        job_level=level,
        soft_sla=soft_sla,
        hard_sla=hard_sla,
    )
    wi.dependencies = list(deps or [])
    return wi


def serialize_wi(wi: WorkInfo) -> dict:
    return {
        "id": wi.id,
        "name": wi.name,
        "priority": wi.priority,
        "state": wi.state.value if isinstance(wi.state, WorkState) else wi.state,
        "retry_limit": wi.retry_limit,
        "start_after": wi.start_after,
        "data": wi.data,
        "retry_delay": wi.retry_delay,
        "retry_backoff": wi.retry_backoff,
        "keep_until": wi.keep_until,
        "job_level": wi.job_level,
        "soft_sla": wi.soft_sla,
        "hard_sla": wi.hard_sla,
        "dependencies": list(wi.dependencies or []),
    }


def make_service(slots, *, max_active_dags=32, repo=None):
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    repository = repo or FakeRepository(priorities={}, hydratable_dags=[])
    active_dags = {}
    service = DAGManagementService(
        repository=repository,
        frontier=frontier,
        active_dags=active_dags,
        max_active_dags=max_active_dags,
        slot_snapshot_provider=lambda: slots,
        subscribed_queues=None,
    )
    return service, frontier, active_dags


@pytest.mark.asyncio
async def test_hydrate_single_dag_preserves_sla_fields():
    now = datetime.now(timezone.utc)
    soft_sla = now + timedelta(seconds=15)
    hard_sla = now + timedelta(seconds=45)
    dag_id = "dag-sla-single"
    job = make_wi(
        "job-sla-single",
        dag_id,
        "annotator_llm://default",
        soft_sla=soft_sla,
        hard_sla=hard_sla,
    )
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []})],
        hydratable_jobs={dag_id: [serialize_wi(job)]},
    )
    service, frontier, active_dags = make_service({"annotator_llm": 1}, repo=repo)

    hydrated = await service.hydrate_single_dag(dag_id)

    assert hydrated is True
    assert dag_id in active_dags
    assert frontier.jobs_by_id["job-sla-single"].soft_sla == soft_sla
    assert frontier.jobs_by_id["job-sla-single"].hard_sla == hard_sla


@pytest.mark.asyncio
async def test_refresh_frontier_priorities_updates_memory_and_requests_admission():
    now = datetime.now(timezone.utc)
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    existing = WorkInfo(
        id="job-1",
        dag_id="dag-1",
        name="test",
        priority=1,
        data={"metadata": {"on": "exe://default"}},
        state=WorkState.CREATED,
        retry_limit=0,
        retry_delay=0,
        retry_backoff=False,
        start_after=now,
        expire_in_seconds=3600,
        keep_until=now + timedelta(days=1),
        job_level=1,
    )
    await frontier.add_dag(None, [existing])

    repo = FakeRepository(
        priorities={"job-1": 99},
        hydratable_dags=[("dag-1", {}), ("dag-2", {"nodes": []})],
    )
    active_dags = {"dag-1": object()}
    service = DAGManagementService(
        repository=repo,
        frontier=frontier,
        active_dags=active_dags,
        subscribed_queues=None,
    )

    stats = await service.refresh_frontier_priorities(hydrate_missing_limit=10)

    assert stats == {
        "tracked": 1,
        "fetched": 1,
        "changed": 1,
        "hydrated_missing": 0,
    }
    assert frontier.jobs_by_id["job-1"].priority == 99
    assert service._admission_event.is_set()
    assert repo.admission_candidate_calls == []


@pytest.mark.asyncio
async def test_refresh_frontier_priorities_defers_discovery_to_admission_worker():
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    await frontier.add_dag(
        None,
        [make_wi("job-frontier", "dag-frontier", "exe://default")],
    )
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[
            ("dag-frontier", {"nodes": []}),
            ("dag-missing", {"nodes": []}),
        ],
    )
    service = DAGManagementService(
        repository=repo, frontier=frontier, active_dags={}, subscribed_queues=None
    )

    stats = await service.refresh_frontier_priorities(hydrate_missing_limit=10)

    assert stats["hydrated_missing"] == 0
    assert service._admission_event.is_set()
    assert repo.admission_candidate_calls == []


@pytest.mark.asyncio
async def test_refresh_frontier_priorities_updates_frontier_tracked_job_priority(
    monkeypatch,
):
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    await frontier.add_dag(
        None,
        [make_wi("job-frontier", "dag-frontier", "exe://default")],
    )
    repo = FakeRepository(
        priorities={"job-frontier": 42},
        hydratable_dags=[("dag-frontier", {"nodes": []})],
    )
    service = DAGManagementService(
        repository=repo, frontier=frontier, active_dags={}, subscribed_queues=None
    )

    hydrated = []

    async def fake_hydrate_single_dag(dag_id: str) -> bool:
        hydrated.append(dag_id)
        return True

    monkeypatch.setattr(service, "hydrate_single_dag", fake_hydrate_single_dag)

    stats = await service.refresh_frontier_priorities(hydrate_missing_limit=10)

    assert stats == {
        "tracked": 1,
        "fetched": 1,
        "changed": 1,
        "hydrated_missing": 0,
    }
    assert frontier.jobs_by_id["job-frontier"].priority == 42
    assert hydrated == []


@pytest.mark.asyncio
async def test_refresh_frontier_priorities_skips_hydration_when_active_dag_limit_is_full(
    monkeypatch,
):
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[("dag-2", {"nodes": []}), ("dag-3", {"nodes": []})],
    )
    service = DAGManagementService(
        repository=repo,
        frontier=frontier,
        active_dags={"dag-1": object()},
        max_active_dags=1,
        subscribed_queues=None,
    )

    hydrated = []

    async def fake_hydrate_single_dag(dag_id: str) -> bool:
        hydrated.append(dag_id)
        return True

    monkeypatch.setattr(service, "hydrate_single_dag", fake_hydrate_single_dag)

    stats = await service.refresh_frontier_priorities(hydrate_missing_limit=10)

    assert stats == {
        "tracked": 0,
        "fetched": 0,
        "changed": 0,
        "hydrated_missing": 0,
    }
    assert hydrated == []


@pytest.mark.asyncio
async def test_handle_state_change_treats_active_as_live_state():
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service = DAGManagementService(
        repository=repo, frontier=frontier, active_dags={}, subscribed_queues=None
    )
    service.logger.debug = MagicMock()
    service.logger.warning = MagicMock()

    await service.handle_state_change(
        {"op": "UPDATE", "dag_id": "dag-active", "state": "active"}
    )

    service.logger.debug.assert_called_once_with(
        "DAG dag-active is 'active' in DB but is not local to this scheduler yet; "
        "it may be admitted by the current cycle, owned by another scheduler, "
        "or hydrated later."
    )
    service.logger.warning.assert_not_called()


@pytest.mark.asyncio
async def test_handle_failed_state_evicts_without_rehydrating() -> None:
    dag_id = "dag-failed"
    frontier = MemoryFrontier(higher_priority_wins=True, default_lease_ttl=0.25)
    await frontier.add_dag(
        None,
        [make_wi("job-failed", dag_id, "exe://default")],
    )
    service = DAGManagementService(
        repository=FakeRepository(priorities={}, hydratable_dags=[]),
        frontier=frontier,
        active_dags={dag_id: object()},
        max_active_dags=1,
        subscribed_queues=None,
    )
    service.hydrate_single_dag = AsyncMock()

    await service.handle_state_change(
        {"op": "UPDATE", "dag_id": dag_id, "state": "failed"}
    )

    service.hydrate_single_dag.assert_not_awaited()
    assert dag_id not in service.active_dags
    assert dag_id not in frontier.dag_nodes
    assert service._admission_event.is_set()


@pytest.mark.asyncio
async def test_reset_all_dags_preserves_shared_active_dag_mapping() -> None:
    service, frontier, active_dags = make_service({"exe": 1})
    dag_id = "dag-reset"
    active_dags[dag_id] = QueryPlan(nodes=[])
    await frontier.add_dag(
        active_dags[dag_id],
        [make_wi("job-reset", dag_id, "exe://default")],
    )

    result = await service.reset_all_dags()

    assert result["success"] is True
    assert result["cleared_dags"] == [dag_id]
    assert service.active_dags is active_dags
    assert active_dags == {}
    assert dag_id not in frontier.dag_nodes


@pytest.mark.asyncio
async def test_suspended_state_releases_active_dag_capacity() -> None:
    service, frontier, active_dags = make_service({"exe": 1})
    dag_id = "dag-suspended"
    active_dags[dag_id] = QueryPlan(nodes=[])
    await frontier.add_dag(
        active_dags[dag_id],
        [make_wi("job-suspended", dag_id, "exe://default")],
    )

    await service.handle_state_change(
        {"op": "UPDATE", "dag_id": dag_id, "state": "suspended"}
    )

    assert dag_id not in active_dags
    assert dag_id not in frontier.dag_nodes
    assert not service._admission_event.is_set()


@pytest.mark.asyncio
async def test_sync_task_is_owned_and_stopped_by_service() -> None:
    service, _, _ = make_service({})

    await service.start_sync(sync_interval=60)
    sync_task = service._sync_task
    await asyncio.sleep(0)
    await service.stop_sync()

    assert sync_task is not None
    assert sync_task.cancelled()
    assert service._sync_task is None


@pytest.mark.asyncio
async def test_admission_worker_uses_durable_candidate_function_and_stops() -> None:
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service, _, _ = make_service({"mock_executor_a": 1}, repo=repo)
    service._slot_snapshot_provider = MagicMock(wraps=service._slot_snapshot_provider)

    await service.start_admission()
    task = service._admission_task
    async with asyncio.timeout(1):
        while not repo.admission_candidate_calls:
            await asyncio.sleep(0)
    await service.stop_admission()

    assert repo.admission_candidate_calls == [(100, 900, ())]
    service._slot_snapshot_provider.assert_not_called()
    assert task is not None
    assert task.done()
    assert service._admission_task is None


@pytest.mark.asyncio
async def test_admission_worker_retries_capacity_deferred_candidates(
    monkeypatch,
) -> None:
    service, _, _ = make_service({"mock_executor_a": 0})
    monkeypatch.setattr(
        "marie.scheduler.services.dag_management_service.ADMISSION_RETRY_MIN_SECONDS",
        0.01,
    )
    service.admit_durable_candidates = AsyncMock(
        side_effect=[
            {"candidates": 1, "admitted": 0, "deferred": 1, "skipped": 0},
            {"candidates": 0, "admitted": 0, "deferred": 0, "skipped": 0},
        ]
    )

    await service.start_admission()
    async with asyncio.timeout(1):
        while service.admit_durable_candidates.await_count < 2:
            await asyncio.sleep(0)
    await service.stop_admission()

    assert service.admit_durable_candidates.await_args_list[0].kwargs == {
        "source": "startup"
    }
    assert service.admit_durable_candidates.await_args_list[1].kwargs == {
        "source": "deferred_retry"
    }


@pytest.mark.asyncio
async def test_admission_worker_scans_past_new_capacity_deferrals_without_sleeping(
    monkeypatch,
) -> None:
    blocked_dag_ids = [f"dag-blocked-{index}" for index in range(4)]
    runnable_dag_id = "dag-runnable"
    dag_ids = [*blocked_dag_ids, runnable_dag_id]
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []}) for dag_id in dag_ids],
        hydratable_jobs={
            dag_id: [
                serialize_wi(
                    make_wi(
                        f"job-{dag_id}",
                        dag_id,
                        (
                            "annotator_llm://default"
                            if dag_id == runnable_dag_id
                            else "mock_executor_a://document/process"
                        ),
                    )
                )
            ]
            for dag_id in dag_ids
        },
    )
    service, _, active_dags = make_service(
        {"annotator_llm": 1, "mock_executor_a": 0},
        max_active_dags=1,
        repo=repo,
    )
    monkeypatch.setattr(
        "marie.scheduler.services.dag_management_service.ADMISSION_RETRY_MIN_SECONDS",
        60.0,
    )

    await service.start_admission()
    try:
        async with asyncio.timeout(1):
            while runnable_dag_id not in active_dags:
                await asyncio.sleep(0)
    finally:
        await service.stop_admission()

    assert repo.admission_candidate_calls == [
        (4, 900, ()),
        (4, 900, tuple(blocked_dag_ids)),
    ]


@pytest.mark.asyncio
async def test_hydrated_dag_with_only_unavailable_mock_ready_work_is_not_admitted():
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service, frontier, active_dags = make_service(
        {"annotator_llm": 1, "annotator_parser": 1}, repo=repo
    )

    dag_id = "dag-mock"
    nodes = [
        make_wi("job-1", dag_id, "mock_executor_a://document/process", deps=[]),
        make_wi("job-2", dag_id, "mock_executor_b://document/process", deps=["job-1"]),
    ]

    admitted, reason = await service._admit_hydrated_dag(
        dag_id, QueryPlan(nodes=[]), nodes, source="test"
    )

    assert admitted is False
    assert reason == "executor_capacity"
    assert repo.marked_active_dags == []
    assert dag_id not in active_dags
    assert dag_id not in frontier.dag_nodes


@pytest.mark.asyncio
async def test_durable_admission_preserves_database_candidate_order():
    dag_ids = ["dag-priority", "dag-sla", "dag-fifo"]
    hydratable_dags = [(dag_id, {"nodes": []}) for dag_id in dag_ids]
    hydratable_jobs = {
        dag_id: [
            serialize_wi(
                make_wi(
                    f"job-{dag_id}",
                    dag_id,
                    "mock_executor_a://document/process",
                )
            )
        ]
        for dag_id in dag_ids
    }
    repo = FakeRepository(
        priorities={},
        hydratable_dags=hydratable_dags,
        hydratable_jobs=hydratable_jobs,
    )
    service, frontier, active_dags = make_service(
        {"mock_executor_a": 2}, max_active_dags=2, repo=repo
    )
    result = await service.admit_durable_candidates(source="test")

    assert result == {"candidates": 3, "admitted": 2, "deferred": 0, "skipped": 0}
    assert repo.marked_active_dags == dag_ids[:2]
    assert list(active_dags) == dag_ids[:2]
    assert set(frontier.dag_nodes) == set(dag_ids[:2])
    assert repo.admission_candidate_calls == [(8, 900, ())]
    assert repo.hydratable_job_calls == [tuple(dag_ids)]


@pytest.mark.asyncio
async def test_durable_admission_hydrates_only_the_overscan_window():
    dag_ids = [f"dag-{index}" for index in range(10)]
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []}) for dag_id in dag_ids],
        hydratable_jobs={
            dag_id: [
                serialize_wi(
                    make_wi(
                        f"job-{dag_id}",
                        dag_id,
                        "mock_executor_a://document/process",
                    )
                )
            ]
            for dag_id in dag_ids
        },
    )
    service, _, _ = make_service({"mock_executor_a": 1}, max_active_dags=1, repo=repo)

    parse_job = MagicMock(wraps=service._work_info_from_hydrated_job)
    service._work_info_from_hydrated_job = parse_job

    result = await service.admit_durable_candidates(source="test")

    assert result == {"candidates": 4, "admitted": 1, "deferred": 0, "skipped": 0}
    assert repo.admission_candidate_calls == [(4, 900, ())]
    assert repo.hydratable_job_calls == [tuple(dag_ids[:4])]
    assert [call.args[0] for call in parse_job.call_args_list] == dag_ids[:1]


@pytest.mark.asyncio
async def test_durable_admission_advances_past_capacity_deferred_window():
    blocked_dag_ids = [f"dag-blocked-{index}" for index in range(4)]
    runnable_dag_id = "dag-runnable"
    dag_ids = [*blocked_dag_ids, runnable_dag_id]
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []}) for dag_id in dag_ids],
        hydratable_jobs={
            dag_id: [
                serialize_wi(
                    make_wi(
                        f"job-{dag_id}",
                        dag_id,
                        (
                            "annotator_llm://default"
                            if dag_id == runnable_dag_id
                            else "mock_executor_a://document/process"
                        ),
                    )
                )
            ]
            for dag_id in dag_ids
        },
    )
    service, _, active_dags = make_service(
        {"annotator_llm": 1, "mock_executor_a": 0},
        max_active_dags=1,
        repo=repo,
    )
    snapshot = MagicMock(wraps=service._slot_snapshot_provider)
    service._slot_snapshot_provider = snapshot

    first = await service.admit_durable_candidates(source="test")
    second = await service.admit_durable_candidates(source="deferred_retry")

    assert first == {"candidates": 4, "admitted": 0, "deferred": 4, "skipped": 0}
    assert second == {"candidates": 1, "admitted": 1, "deferred": 0, "skipped": 0}
    assert list(active_dags) == [runnable_dag_id]
    assert snapshot.call_count == 2
    assert repo.admission_candidate_calls == [
        (4, 900, ()),
        (4, 900, tuple(blocked_dag_ids)),
    ]


@pytest.mark.asyncio
async def test_deployment_update_reconsiders_capacity_deferred_dags():
    dag_id = "dag-capacity-restored"
    slots = {"annotator_llm": 0}
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []})],
        hydratable_jobs={
            dag_id: [
                serialize_wi(
                    make_wi("job-capacity-restored", dag_id, "annotator_llm://default")
                )
            ]
        },
    )
    service, _, active_dags = make_service(slots, max_active_dags=1, repo=repo)

    first = await service.admit_durable_candidates(source="test")
    slots["annotator_llm"] = 1
    await service.request_admission("deployment_update")
    second = await service.admit_durable_candidates(source="deployment_update")

    assert first == {"candidates": 1, "admitted": 0, "deferred": 1, "skipped": 0}
    assert second == {"candidates": 1, "admitted": 1, "deferred": 0, "skipped": 0}
    assert list(active_dags) == [dag_id]


@pytest.mark.asyncio
async def test_capacity_release_during_snapshot_wakes_admission() -> None:
    dag_id = "dag-release-during-read"
    job = make_wi("job", dag_id, "executor://default")
    repo = FakeRepository({}, [(dag_id, {"nodes": []})], {dag_id: [serialize_wi(job)]})
    service, _, active_dags = make_service({}, max_active_dags=1, repo=repo)
    loop = asyncio.get_running_loop()
    snapshot_taken = asyncio.Event()
    release_snapshot = threading.Event()
    admitted = asyncio.Event()
    slots = {"executor": 0}

    def read_slots() -> dict[str, int]:
        snapshot = slots.copy()
        if not snapshot["executor"]:
            loop.call_soon_threadsafe(snapshot_taken.set)
            assert release_snapshot.wait(timeout=5)
        return snapshot

    async def notify() -> None:
        admitted.set()

    service._slot_snapshot_provider = read_slots
    service._notify_callback = notify
    await service.start_admission()
    try:
        await asyncio.wait_for(snapshot_taken.wait(), timeout=5)
        slots["executor"] = 1
        await service.request_admission("executor_capacity_released")
        release_snapshot.set()
        await asyncio.wait_for(admitted.wait(), timeout=2)
        assert list(active_dags) == [dag_id]
    finally:
        release_snapshot.set()
        await service.stop_admission()


@pytest.mark.asyncio
async def test_executor_capacity_release_reconsiders_capacity_deferred_dags():
    dag_id = "dag-capacity-released"
    slots = {"annotator_llm": 0}
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[(dag_id, {"nodes": []})],
        hydratable_jobs={
            dag_id: [
                serialize_wi(
                    make_wi("job-capacity-released", dag_id, "annotator_llm://default")
                )
            ]
        },
    )
    service, _, active_dags = make_service(slots, max_active_dags=1, repo=repo)

    first = await service.admit_durable_candidates(source="test")
    slots["annotator_llm"] = 1
    await service.request_admission("executor_capacity_released")
    second = await service.admit_durable_candidates(source="executor_capacity_released")

    assert first == {"candidates": 1, "admitted": 0, "deferred": 1, "skipped": 0}
    assert second == {"candidates": 1, "admitted": 1, "deferred": 0, "skipped": 0}
    assert list(active_dags) == [dag_id]


@pytest.mark.asyncio
async def test_hydrated_dag_with_ready_annotator_llm_work_is_admitted():
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service, frontier, active_dags = make_service(
        {"annotator_llm": 1, "annotator_parser": 1}, repo=repo
    )

    dag_id = "dag-llm"
    nodes = [
        make_wi("job-1", dag_id, "annotator_llm://default", deps=[]),
        make_wi("job-2", dag_id, "annotator_parser://default", deps=["job-1"]),
    ]

    admitted, reason = await service._admit_hydrated_dag(
        dag_id, QueryPlan(nodes=[]), nodes, source="test"
    )

    assert admitted is True
    assert reason == "admitted"
    assert repo.marked_active_dags == [dag_id]
    assert dag_id in active_dags
    assert dag_id in frontier.dag_nodes


@pytest.mark.asyncio
async def test_hydrated_dag_with_control_flow_path_to_runnable_work_is_admitted():
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service, _, active_dags = make_service(
        {"annotator_llm": 1, "annotator_parser": 0}, repo=repo
    )

    dag_id = "dag-control"
    nodes = [
        make_wi("root", dag_id, "noop://noop", deps=[]),
        make_wi("real", dag_id, "annotator_llm://default", deps=["root"]),
    ]

    admitted, reason = await service._admit_hydrated_dag(
        dag_id, QueryPlan(nodes=[]), nodes, source="test"
    )

    assert admitted is True
    assert reason == "admitted"
    assert repo.marked_active_dags == [dag_id]
    assert dag_id in active_dags


@pytest.mark.asyncio
async def test_hydrated_dag_with_only_control_flow_work_is_admitted():
    repo = FakeRepository(priorities={}, hydratable_dags=[])
    service, _, active_dags = make_service(
        {"annotator_llm": 0, "annotator_parser": 0}, repo=repo
    )
    service._slot_snapshot_provider = MagicMock(wraps=service._slot_snapshot_provider)

    dag_id = "dag-noop"
    nodes = [
        make_wi("root", dag_id, "noop://noop", deps=[]),
        make_wi("end", dag_id, "merger://noop", deps=["root"]),
    ]

    admitted, reason = await service._admit_hydrated_dag(
        dag_id, QueryPlan(nodes=[]), nodes, source="test"
    )

    assert admitted is True
    assert reason == "admitted"
    assert repo.marked_active_dags == [dag_id]
    assert dag_id in active_dags
    service._slot_snapshot_provider.assert_not_called()


@pytest.mark.asyncio
async def test_hydrated_dag_is_not_admitted_when_database_activation_fails():
    repo = FakeRepository(
        priorities={},
        hydratable_dags=[],
        mark_dag_active_result=False,
    )
    service, frontier, active_dags = make_service(
        {"annotator_llm": 1, "annotator_parser": 1}, repo=repo
    )

    dag_id = "dag-db-fail"
    nodes = [make_wi("job-1", dag_id, "annotator_llm://default", deps=[])]

    admitted, reason = await service._admit_hydrated_dag(
        dag_id, QueryPlan(nodes=[]), nodes, source="test"
    )

    assert admitted is False
    assert reason == "db_activation_failed"
    assert repo.marked_active_dags == [dag_id]
    assert dag_id not in active_dags
    assert dag_id not in frontier.dag_nodes
