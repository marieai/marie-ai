"""Run-lease recovery releases only its predecessor's real etcd capacity."""

import asyncio
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from marie.scheduler.models import RecoveredRunLease
from marie.scheduler.state import WorkState
from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.semaphore_store import SemaphoreStore
from tests.integration.scheduler.test_scheduler_dag_failure_handling import (
    RecordingFrontier,
    RecordingRepository,
    build_scheduler,
    build_work_item,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovered_state", ["retry", "failed"])
@pytest.mark.parametrize("holder_state", ["expired", "live", "newer"])
async def test_recovered_run_releases_only_previous_attempt_capacity(
    recovered_state: str, holder_state: str
) -> None:
    port = os.environ.get("MARIE_SUSPENSION_HA_ETCD_PORT")
    if not port:
        pytest.skip("Set MARIE_SUSPENSION_HA_ETCD_PORT to the owned test etcd")
    client = EtcdClient(
        "127.0.0.1", int(port), namespace=f"recovery-capacity-{uuid4().hex}"
    )
    semaphores = SemaphoreStore(client)
    old_attempt, newer_attempt = str(uuid4()), str(uuid4())
    job = build_work_item(str(uuid4()), str(uuid4()))
    job.data = {"metadata": {"on": "agent_executor://agent/execute"}}
    job.state = WorkState(recovered_state)
    # The fresh DB snapshot must never supply the identity used for release.
    job.run_owner = "surviving-gateway"
    job.run_attempt_id = newer_attempt
    repository = RecordingRepository(dag_state="active")

    async def get_job(_job_id):
        return job

    repository.get_job_by_id = get_job
    frontier = RecordingFrontier()
    await frontier.add_dag(None, [job])
    scheduler = build_scheduler(repository, frontier)
    scheduler._semaphore_store = semaphores
    ticket_attempt = newer_attempt if holder_state == "newer" else old_attempt
    try:
        semaphores.set_capacity("agent_executor", 1)
        assert semaphores.reserve(
            "agent_executor",
            job.id,
            node="worker",
            owner=job.id,
            run_attempt_id=ticket_attempt,
            ttl=1 if holder_state == "expired" else 60,
        )
        if holder_state == "expired":
            async with asyncio.timeout(10):
                while semaphores.get_holder("agent_executor", job.id):
                    await asyncio.sleep(0.05)
            assert semaphores.read_count("agent_executor") == 1
            assert semaphores.available_count_all()["agent_executor"] == 0

        await scheduler._reconcile_recovered_run_leases(
            [
                RecoveredRunLease(
                    id=job.id,
                    name=job.name,
                    previous_state="active",
                    recovered_state=recovered_state,
                    dag_id=job.dag_id,
                    retry_count=1,
                    retry_limit=3,
                    start_after=job.start_after,
                    previous_run_owner="dead-gateway",
                    previous_run_attempt_id=old_attempt,
                )
            ]
        )

        holder = semaphores.get_holder("agent_executor", job.id)
        if holder_state == "newer":
            assert holder and holder.run_attempt_id == newer_attempt
            assert semaphores.read_count("agent_executor") == 1
        else:
            assert holder is None
            assert semaphores.read_count("agent_executor") == 0
            assert semaphores.available_count_all()["agent_executor"] == 1
    finally:
        client.delete_prefix("")
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("recovered_state", ["retry", "failed"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_recovery_reconciles_frontier_when_capacity_release_is_unavailable(
    recovered_state: str, cancelled: bool
) -> None:
    jobs = [build_work_item(str(uuid4()), str(uuid4())) for _ in range(2)]
    for job in jobs:
        job.data = {"metadata": {"on": "agent_executor://agent/execute"}}
        job.state = WorkState.ACTIVE
    repository = RecordingRepository(
        dag_state="failed" if recovered_state == "failed" else "active"
    )

    async def get_job(job_id):
        job = next(item for item in jobs if item.id == job_id)
        return job.model_copy(update={"state": WorkState(recovered_state)})

    def unavailable(*_args, **_kwargs):
        if cancelled:
            raise asyncio.CancelledError
        raise ConnectionError("etcd unavailable after committed lease recovery")

    repository.get_job_by_id = get_job
    frontier = RecordingFrontier()
    scheduler = build_scheduler(repository, frontier)
    for job in jobs:
        await frontier.add_dag(None, [job])
        scheduler.active_dags[job.dag_id] = object()
    scheduler._semaphore_store = SimpleNamespace(release=unavailable)
    recovered = [
        RecoveredRunLease(
            id=job.id,
            name=job.name,
            previous_state="active",
            recovered_state=recovered_state,
            dag_id=job.dag_id,
            retry_count=1,
            retry_limit=3,
            start_after=job.start_after,
            previous_run_owner="dead-gateway",
            previous_run_attempt_id=str(uuid4()),
        )
        for job in jobs
    ]

    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await scheduler._reconcile_recovered_run_leases(recovered)
        assert all(
            frontier.jobs_by_id[job.id].state == WorkState.ACTIVE for job in jobs
        )
        assert not repository.resolve_calls
        return

    await scheduler._reconcile_recovered_run_leases(recovered)
    if recovered_state == "retry":
        assert all(
            frontier.jobs_by_id[job.id].state == WorkState.RETRY for job in jobs
        )
        assert {item.id for item in await frontier.peek_ready(2)} == {
            job.id for job in jobs
        }
    else:
        assert all(job.id not in frontier.jobs_by_id for job in jobs)
        assert all(job.dag_id not in scheduler.active_dags for job in jobs)
        assert repository.resolve_calls == [job.dag_id for job in jobs]
        assert frontier.finalize_calls == [job.dag_id for job in jobs]
