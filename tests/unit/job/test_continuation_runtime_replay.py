import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from marie.job.common import DuplicateJobSubmissionError, JobInfo, JobStatus
from marie.job.job_manager import JobManager
from tests.unit.job.test_job_suspension import client_with_storage, running


@pytest.mark.parametrize("competing", [False, True, "same_origin"])
async def test_replacing_closed_runtime_is_compare_and_swap(competing, monkeypatch):
    client = client_with_storage()
    await running(client, "old")
    successor = JobInfo(
        status=JobStatus.PENDING,
        entrypoint="agent://run",
        run_owner="new-owner",
        run_attempt_id="new",
    )
    original = client.storage.internal_kv_put
    mutated = []

    async def competing_write(*args, **kwargs):
        if competing and not mutated and kwargs.get("expected_value"):
            mutated.append(True)
            changed = (
                JobInfo(
                    status=JobStatus.FAILED,
                    entrypoint="agent://run",
                    run_owner="owner",
                    run_attempt_id="old",
                )
                if competing == "same_origin"
                else JobInfo(
                    status=JobStatus.RUNNING,
                    entrypoint="agent://run",
                    run_owner="newer-owner",
                    run_attempt_id="newer",
                )
            )
            await original(
                args[0],
                json.dumps(changed.to_json()).encode(),
                True,
                namespace=kwargs["namespace"],
            )
        return await original(*args, **kwargs)

    monkeypatch.setattr(client.storage, "internal_kv_put", competing_write)
    assert await client.put_info(
        "job", successor, overwrite=True, expected_previous_attempt=("owner", "old")
    ) is (competing is not True)
    current = await client.get_info("job")
    assert current.run_attempt_id == ("newer" if competing is True else "new")


async def test_job_manager_rejects_changed_predecessor_before_starting_supervisor():
    client = client_with_storage()
    await running(client, "current")
    manager = object.__new__(JobManager)
    manager._job_info_client = client
    manager._recover_running_jobs_event = SimpleNamespace(wait=AsyncMock())
    manager.logger = Mock()
    with pytest.raises(DuplicateJobSubmissionError):
        await manager.submit_job(
            entrypoint="agent://run",
            submission_id="job",
            is_retry=True,
            run_owner="next-owner",
            run_attempt_id="next",
            expected_previous_attempt=("owner", "old"),
        )
    assert (await client.get_info("job")).run_attempt_id == "current"
