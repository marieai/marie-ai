import asyncio
import json
import time
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any, Dict, Optional, Protocol, Union
from uuid import UUID

from marie.constants import JOB_INFO_KEY_PREFIX, KV_NAMESPACE_JOB
from marie.job.dispatch_confirmation import WorkerAttemptAlreadyRunning
from marie.storage.kv.storage_client import StorageArea
from marie.utils.scheduler_trace import scheduler_trace

JOB_ID_METADATA_KEY = "job_submission_id"
JOB_NAME_METADATA_KEY = "job_name"

RUNTIME_PARAMETER_KEYS = frozenset(
    {
        "job_id",
        "payload",
        "dag_id",
        "node_task_id",
        "partition_key",
        "run_owner",
        "run_attempt_id",
        "run_lease_seconds",
        "submission_trace_context",
        "__results__",
    }
)

INTERNAL_NAMESPACE_PREFIX = "marie_internal"
JOB_STATUS_KEY = f"{INTERNAL_NAMESPACE_PREFIX}/job_status"

ActorHandle = Any


class DuplicateJobSubmissionError(ValueError):
    """Raised when a non-retry submission reuses an existing job ID."""

    def __init__(self, submission_id: str) -> None:
        self.submission_id = submission_id
        super().__init__(
            f"Job with submission_id {submission_id} already exists. "
            "Please use a different submission_id."
        )


class JobStatus(str, Enum):
    """An enumeration for describing the status of a job."""

    #: The job has not started yet, likely waiting for the runtime_env to be set up.
    PENDING = "PENDING"
    #: The job is currently running.
    RUNNING = "RUNNING"
    #: The job was intentionally stopped by the user.
    STOPPED = "STOPPED"
    #: The job finished successfully.
    SUCCEEDED = "SUCCEEDED"
    #: The job failed.
    FAILED = "FAILED"
    #: The attempt closed while the workflow waits for a durable continuation.
    SUSPENDED = "SUSPENDED"

    def __str__(self) -> str:
        return f"{self.value}"

    def is_terminal(self) -> bool:
        """Return whether or not this status is terminal.

        A terminal status is one that cannot transition to any other status.
        The terminal statuses are "STOPPED", "SUCCEEDED" and "FAILED"

        Returns:
            True if this status is terminal, otherwise False.
        """
        return self.value in {"STOPPED", "SUCCEEDED", "FAILED"}

    def is_attempt_terminal(self) -> bool:
        """Return whether this execution attempt can no longer update its status."""
        return self.is_terminal() or self == JobStatus.SUSPENDED


class TerminalEventCallback(Protocol):
    async def __call__(
        self,
        job_id: str,
        status: JobStatus,
        run_owner: str | None,
        run_attempt_id: str | None,
        source: str,
        *,
        has_job_output: bool = False,
    ) -> bool: ...


def get_job_attempt(
    run_owner: str | None, run_attempt_id: str | None
) -> tuple[str, str] | None:
    """Return a complete scheduler attempt identity for a job status write."""
    if run_owner is None and run_attempt_id is None:
        return None
    if (
        not isinstance(run_owner, str)
        or not run_owner
        or not isinstance(run_attempt_id, str)
        or not run_attempt_id
    ):
        raise ValueError("Incomplete durable run identity")
    return run_owner, run_attempt_id


def validate_job_suspension(value: Any) -> dict[str, Any]:
    """Validate the public reference to an already persisted suspension."""
    if not isinstance(value, dict) or set(value) != {"id"}:
        raise ValueError("job_suspension must contain a suspension UUID")
    if not isinstance(value["id"], str):
        raise ValueError("job_suspension id must be a UUID string")
    try:
        identifier = str(UUID(value["id"]))
    except ValueError as exc:
        raise ValueError("job_suspension id must be a UUID string") from exc
    return {"id": identifier}


def validate_job_output(value: Any) -> dict:
    """Validate the JSON object persisted with a scheduled job's completion."""
    if not isinstance(value, dict):
        raise ValueError("An executor's job_output must be a JSON object")
    if "on_complete" in value or "synced" in value:
        raise ValueError("job_output contains a scheduler-owned field")
    try:
        encoded = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("job_output must be JSON serializable") from exc
    if len(encoded) > 256 * 1024:
        raise ValueError("job_output exceeds 256 KiB")
    return value


@dataclass
class JobInfo:
    """A class for recording information associated with a job and its execution.

    Please keep this in sync with the JobsAPIInfo proto in src/ray/protobuf/gcs.proto.
    """

    #: The status of the job.
    status: JobStatus
    #: The entrypoint command for this job.
    entrypoint: str
    #: A message describing the status in more detail.
    message: Optional[str] = None
    # TODO(architkulkarni): Populate this field with e.g. Runtime env setup failure,
    # Internal error, user script error
    error_type: Optional[str] = None
    #: The time when the job was started.  A Unix timestamp in ms.
    start_time: Optional[int] = None
    #: The time when the job moved into a terminal state.  A Unix timestamp in ms.
    end_time: Optional[int] = None
    #: Arbitrary user-provided metadata for the job.
    metadata: Optional[Dict[str, str]] = None
    #: The runtime environment for the job.
    runtime_env: Optional[Dict[str, Any]] = None
    #: The quantity of CPU cores to reserve for the entrypoint command.
    entrypoint_num_cpus: Optional[Union[int, float]] = None
    #: The number of GPUs to reserve for the entrypoint command.
    entrypoint_num_gpus: Optional[Union[int, float]] = None
    #: The quantity of various custom resources to reserve for the entrypoint command.
    entrypoint_resources: Optional[Dict[str, float]] = None
    #: Driver agent http address
    driver_agent_http_address: Optional[str] = None
    #: The node id that driver running on. It will be None only when the job status
    # is PENDING, and this field will not be deleted or modified even if the driver dies
    driver_node_id: Optional[str] = None
    #: Scheduler owner that created the durable run attempt.
    run_owner: Optional[str] = None
    #: Durable execution attempt identifier. Terminal callbacks must carry this value.
    run_attempt_id: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.status, str):
            self.status = JobStatus(self.status)
        if self.message is None:
            if self.status == JobStatus.PENDING:
                self.message = "Job has not started yet."
                if any(
                    [
                        self.entrypoint_num_cpus is not None
                        and self.entrypoint_num_cpus > 0,
                        self.entrypoint_num_gpus is not None
                        and self.entrypoint_num_gpus > 0,
                        self.entrypoint_resources not in [None, {}],
                    ]
                ):
                    self.message += (
                        " It may be waiting for resources "
                        "(CPUs, GPUs, custom resources) to become available."
                    )
                if self.runtime_env not in [None, {}]:
                    self.message += (
                        " It may be waiting for the runtime environment to be set up."
                    )
            elif self.status == JobStatus.RUNNING:
                self.message = "Job is currently running."
            elif self.status == JobStatus.STOPPED:
                self.message = "Job was intentionally stopped."
            elif self.status == JobStatus.SUCCEEDED:
                self.message = "Job finished successfully."
            elif self.status == JobStatus.SUSPENDED:
                self.message = "Job is waiting for a durable continuation."
            elif self.status == JobStatus.FAILED:
                self.message = "Job failed."

    def to_json(self) -> Dict[str, Any]:
        """Convert this object to a JSON-serializable dictionary.

        Note that the runtime_env field is converted to a JSON-serialized string
        and the field is renamed to runtime_env_json.

        Returns:
            A JSON-serializable dictionary representing the JobInfo object.
        """

        json_dict = asdict(self)

        # Convert enum values to strings.
        json_dict["status"] = str(json_dict["status"])

        # Convert runtime_env to a JSON-serialized string.
        if "runtime_env" in json_dict:
            if json_dict["runtime_env"] is not None:
                json_dict["runtime_env_json"] = json.dumps(json_dict["runtime_env"])
            del json_dict["runtime_env"]

        # Assert that the dictionary is JSON-serializable.
        json.dumps(json_dict)

        return json_dict

    @classmethod
    def from_json(cls, json_dict: Dict[str, Any]) -> "JobInfo":
        """Initialize this object from a JSON dictionary.

        Note that the runtime_env_json field is converted to a dictionary and
        the field is renamed to runtime_env.

        Args:
            json_dict: A JSON dictionary to use to initialize the JobInfo object.
        """
        # Convert enum values to enum objects.
        json_dict["status"] = JobStatus(json_dict["status"])

        # Convert runtime_env from a JSON-serialized string to a dictionary.
        if "runtime_env_json" in json_dict:
            if json_dict["runtime_env_json"] is not None:
                json_dict["runtime_env"] = json.loads(json_dict["runtime_env_json"])
            del json_dict["runtime_env_json"]

        return cls(**json_dict)


class JobInfoStorageClient:
    """
    Interface to put and get job data from the Internal KV store.
    """

    # Please keep this format in sync with JobDataKey()
    # in src/ray/gcs/gcs_server/gcs_job_manager.h.
    JOB_DATA_KEY_PREFIX = JOB_INFO_KEY_PREFIX
    JOB_DATA_KEY = f"{JOB_DATA_KEY_PREFIX}{{job_id}}"

    def __init__(self, storage: StorageArea):
        self.storage = storage
        self.unconfirmed_attempts: set[str] = set()

    async def close(self) -> None:
        await self.storage.close()

    async def put_info(
        self,
        job_id: str,
        job_info: JobInfo,
        overwrite: bool = True,
        *,
        expected_previous_attempt: tuple[str, str] | None = None,
    ) -> bool:
        """Put job info to the internal kv store.

        Args:
            job_id: The job id.
            job_info: The job info.
            overwrite: Whether to overwrite the existing job info.
            expected_previous_attempt: Replace only this predecessor using atomic CAS.

        Returns:
            True if the write applied, False if the existing record prevented it.
        """
        if expected_previous_attempt is not None:
            if (
                not overwrite
                or len(expected_previous_attempt) != 2
                or get_job_attempt(*expected_previous_attempt) is None
            ):
                raise ValueError(
                    "Conditional replacement requires a complete predecessor identity"
                )
            if get_job_attempt(job_info.run_owner, job_info.run_attempt_id) in (
                None,
                expected_previous_attempt,
            ):
                raise ValueError(
                    "Conditional replacement requires a fresh attempt identity"
                )
            while True:
                snapshot, previous = await self._read_info(job_id)
                if (
                    previous is None
                    or (previous.run_owner, previous.run_attempt_id)
                    != expected_previous_attempt
                ):
                    return False
                if await self.storage.internal_kv_put(
                    self.JOB_DATA_KEY.format(job_id=job_id).encode(),
                    json.dumps(job_info.to_json()).encode(),
                    True,
                    namespace=KV_NAMESPACE_JOB,
                    expected_value=(
                        snapshot
                        if isinstance(snapshot, bytes)
                        else json.dumps(snapshot).encode()
                    ),
                ):
                    return True
        added_num = await self.storage.internal_kv_put(
            self.JOB_DATA_KEY.format(job_id=job_id).encode(),
            json.dumps(job_info.to_json()).encode(),
            overwrite,
            namespace=KV_NAMESPACE_JOB,
        )
        return added_num == 1

    async def _read_info(
        self, job_id: str, timeout: int = 30
    ) -> tuple[bytes | dict | None, JobInfo | None]:
        value = await self.storage.internal_kv_get(
            self.JOB_DATA_KEY.format(job_id=job_id).encode(),
            namespace=KV_NAMESPACE_JOB,
            timeout=timeout,
        )
        if value is None:
            return None, None
        fields = json.loads(value) if isinstance(value, bytes) else dict(value)
        return value, JobInfo.from_json(fields)

    async def get_info(self, job_id: str, timeout: int = 30) -> Optional[JobInfo]:
        _, info = await self._read_info(job_id, timeout)
        return info

    async def delete_info(self, job_id: str, timeout: int = 30):
        await self.storage.internal_kv_del(
            self.JOB_DATA_KEY.format(job_id=job_id).encode(),
            False,
            namespace=KV_NAMESPACE_JOB,
            timeout=timeout,
        )

    async def put_status(
        self,
        job_id: str,
        status: JobStatus,
        message: Optional[str] = None,
        jobinfo_replace_kwargs: Optional[Dict[str, Any]] = None,
        force: bool = False,
        *,
        expected_attempt: tuple[str, str] | None = None,
        worker_lease_seconds: int | None = None,
    ) -> JobInfo | None:
        """Update job status. Fenced updates return None for stale or terminal attempts."""
        fields = dict(jobinfo_replace_kwargs or {}, status=status, message=message)
        if status == JobStatus.SUSPENDED:
            runtime_env = fields.get("runtime_env")
            if not isinstance(runtime_env, dict) or "job_output" in runtime_env:
                raise ValueError(
                    "job_suspension requires an exclusive suspension outcome"
                )
            marker = validate_job_suspension(runtime_env.get("job_suspension"))
            fields["runtime_env"] = {**runtime_env, "job_suspension": marker}
        if worker_lease_seconds is not None and (
            status != JobStatus.RUNNING
            or expected_attempt is None
            or worker_lease_seconds <= 0
        ):
            raise ValueError(
                "Worker admission requires an identified RUNNING update and positive lease"
            )
        if expected_attempt is not None:
            if len(expected_attempt) != 2 or get_job_attempt(*expected_attempt) is None:
                raise ValueError("Incomplete durable run identity")
            if "run_attempt_id" in fields or "run_owner" in fields:
                raise ValueError(
                    "A status update cannot replace its expected attempt identity"
                )

        while True:
            snapshot, old_info = await self._read_info(job_id)
            if expected_attempt is not None and (
                old_info is None
                or (old_info.run_owner, old_info.run_attempt_id) != expected_attempt
                or old_info.status.is_attempt_terminal()
            ):
                return None
            if (
                worker_lease_seconds is not None
                and old_info.status == JobStatus.RUNNING
            ):
                raise WorkerAttemptAlreadyRunning(
                    f"Run attempt {expected_attempt[1]} already started"
                )
            if old_info is None:
                new_info = JobInfo(entrypoint="Entrypoint not found.", **fields)
            else:
                if (
                    status != old_info.status
                    and old_info.status.is_attempt_terminal()
                    and not force
                ):
                    raise AssertionError(
                        "Attempted to change job status from a terminal state."
                    )
                new_info = replace(old_info, **fields)

            if status.is_attempt_terminal():
                new_info.end_time = int(time.time() * 1000)
            if expected_attempt is None:
                await self.put_info(job_id, new_info)
                return new_info
            if await self.storage.internal_kv_put(
                self.JOB_DATA_KEY.format(job_id=job_id).encode(),
                json.dumps(new_info.to_json()).encode(),
                True,
                namespace=KV_NAMESPACE_JOB,
                **(
                    {"active_run": (*expected_attempt, worker_lease_seconds)}
                    if worker_lease_seconds is not None
                    else {}
                ),
                expected_value=(
                    snapshot
                    if isinstance(snapshot, bytes)
                    else json.dumps(snapshot).encode()
                ),
            ):
                return new_info

    async def mark_dispatch_unknown(
        self, job_id: str, expected_attempt: tuple[str, str]
    ) -> JobStatus | None:
        """Stop pending renewal unless this attempt has already reached a worker."""
        self.unconfirmed_attempts.add(expected_attempt[1])
        try:
            snapshot, info = await self._read_info(job_id)
            if (
                info is None
                or (info.run_owner, info.run_attempt_id) != expected_attempt
            ):
                self.unconfirmed_attempts.discard(expected_attempt[1])
                return None
            if info.status == JobStatus.PENDING and not (info.runtime_env or {}).get(
                "dispatch_unknown"
            ):
                marked = replace(
                    info,
                    runtime_env={**(info.runtime_env or {}), "dispatch_unknown": True},
                )
                applied = await self.storage.internal_kv_put(
                    self.JOB_DATA_KEY.format(job_id=job_id).encode(),
                    json.dumps(marked.to_json()).encode(),
                    True,
                    namespace=KV_NAMESPACE_JOB,
                    expected_value=snapshot
                    if isinstance(snapshot, bytes)
                    else json.dumps(snapshot).encode(),
                )
                if not applied:
                    return JobStatus.PENDING
            self.unconfirmed_attempts.discard(expected_attempt[1])
            return info.status
        except Exception as error:
            # The local owner retries persistence during renewal and prunes recovered attempts.
            scheduler_trace(
                "dispatch_unknown_write_deferred",
                job_id=job_id,
                run_attempt_id=expected_attempt[1],
                error_type=type(error).__name__,
            )
            return JobStatus.PENDING

    async def get_status(self, job_id: str) -> Optional[JobStatus]:
        job_info = await self.get_info(job_id)
        if job_info is None:
            return None
        else:
            return job_info.status

    async def get_all_jobs(self, timeout: int = 30) -> Dict[str, JobInfo]:
        raw_job_ids_with_prefixes = await self.storage.internal_kv_keys(
            self.JOB_DATA_KEY_PREFIX.encode(),
            namespace=KV_NAMESPACE_JOB,
            timeout=timeout,
        )
        job_ids_with_prefixes = [
            job_id.decode() if isinstance(job_id, bytes) else job_id
            for job_id in raw_job_ids_with_prefixes
        ]
        job_ids = []
        for job_id_with_prefix in job_ids_with_prefixes:
            assert job_id_with_prefix.startswith(self.JOB_DATA_KEY_PREFIX), (
                "Unexpected format for internal_kv key for Job submission"
            )
            job_ids.append(job_id_with_prefix[len(self.JOB_DATA_KEY_PREFIX) :])

        async def get_job_info(job_id: str):
            job_info = await self.get_info(job_id, timeout)
            return job_id, job_info

        return {
            job_id: job_info
            for job_id, job_info in await asyncio.gather(
                *[get_job_info(job_id) for job_id in job_ids]
            )
        }
