import asyncio
import os
import random
import time
from typing import Any, Dict, Iterator, Optional

from uuid_extensions import uuid7str

from marie._core.utils import run_background_task
from marie.job.common import (
    ActorHandle,
    DuplicateJobSubmissionError,
    JobInfo,
    JobInfoStorageClient,
    JobStatus,
    get_job_attempt,
    validate_job_suspension,
)
from marie.job.desired_state_executor import DesiredStateExecutor
from marie.job.dispatch_confirmation import DispatchConfirmation
from marie.job.event_publisher import EventPublisher
from marie.job.job_distributor import JobDistributor
from marie.job.job_log_storage_client import JobLogStorageClient
from marie.job.job_storage_client_proxy import JobInfoStorageClientProxy
from marie.job.job_supervisor import JobSupervisor
from marie.job.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    SchedulingStrategyT,
)
from marie.logging_core.logger import MarieLogger
from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.state_store import DesiredStore
from marie.storage.kv.storage_client import StorageArea
from marie.utils.scheduler_trace import scheduler_trace
from marie.utils.utils import get_exception_traceback

# The max time to wait for the JobSupervisor to start before failing the job.
DEFAULT_JOB_START_TIMEOUT_SECONDS = 60 * 15
JOB_START_TIMEOUT_SECONDS_ENV_VAR = "JOB_START_TIMEOUT_SECONDS"

ActorUnschedulableError = Exception


def generate_job_id() -> str:
    # A uuidv7 is a universally unique lexicographically sortable identifier
    # This will be in standard library in Python 3.11
    return uuid7str()


def increment_uuid7str(uuid_str: str, increment_value: int) -> str:
    # Remove dashes to get a continuous hex string
    hex_str = uuid_str.replace("-", "")
    int_val = int(hex_str, 16)
    int_val += increment_value

    # Enforce 128-bit (32 hex chars), strip possible sign if negative
    new_hex_str = format(int_val & ((1 << 128) - 1), "032x")
    # Re-insert the standard dash positions for a UUID
    return (
        new_hex_str[0:8]
        + "-"
        + new_hex_str[8:12]
        + "-"
        + new_hex_str[12:16]
        + "-"
        + new_hex_str[16:20]
        + "-"
        + new_hex_str[20:]
    )


def get_event_logger():
    # TODO: Implement this
    return None


class JobManager:
    """Provide APIs for job submission and management to the cluster.

    It does not provide persistence, all info will be lost if the cluster
    goes down.
    """

    JOB_MONITOR_LOOP_PERIOD_S = 1

    def __init__(
        self,
        storage: StorageArea,
        job_distributor: JobDistributor,
        etcd_client: EtcdClient,
        desired_state_worker_count: int = 16,
        desired_state_max_pending: int = 128,
        job_event_worker_count: int = 8,
        job_event_queue_size: int = 1024,
    ):
        if etcd_client is None:
            raise Exception("EtcdClient is not configured")

        self.logger = MarieLogger(self.__class__.__name__)
        self._job_distributor = job_distributor
        self.event_publisher = EventPublisher(
            max_queue_size=job_event_queue_size,
            publish_blocking=True,
            subscriber_timeout_s=0,
            worker_count=job_event_worker_count,
        )
        self._log_client = JobLogStorageClient()
        self._etcd_client = etcd_client
        self._desired_state_executor = DesiredStateExecutor(
            DesiredStore(etcd_client),
            max_workers=desired_state_worker_count,
            max_pending=desired_state_max_pending,
        )
        self._job_info_client = JobInfoStorageClientProxy(
            self.event_publisher,
            storage,
            terminal_event_callback=self._publish_terminal_event,
        )
        self.monitored_jobs = set()
        self._active_tasks = set()
        self._terminal_notifications: dict[str, JobStatus] = {}
        self._terminal_wake_events: dict[str, asyncio.Event] = {}
        self._published_terminal_events: dict[str, tuple[JobStatus, Optional[str]]] = {}
        self._committed_terminal_events: dict[str, tuple[JobStatus, Optional[str]]] = {}
        self._active_run_attempts: dict[str, Optional[str]] = {}

        try:
            self.event_logger = get_event_logger()
        except Exception:
            self.event_logger = None

        self._recover_running_jobs_event = asyncio.Event()
        run_background_task(self._recover_running_jobs())

    async def handle_job_status_notification(self, payload: Dict[str, Any]) -> None:
        """Publish a committed terminal job status received from PostgreSQL."""
        job_id = payload.get("job_id")
        raw_status = payload.get("status")
        if not isinstance(job_id, str) or not job_id or not isinstance(raw_status, str):
            self.logger.warning(
                "Ignoring invalid terminal job notification: %s", payload
            )
            return

        try:
            status = JobStatus(raw_status)
        except ValueError:
            self.logger.warning(
                "Ignoring terminal job notification status: %s", raw_status
            )
            return
        if not status.is_attempt_terminal():
            self.logger.warning("Ignoring non-terminal job notification: %s", status)
            return

        run_owner = payload.get("run_owner")
        run_attempt_id = payload.get("run_attempt_id")
        run_owner = run_owner if isinstance(run_owner, str) else None
        run_attempt_id = run_attempt_id if isinstance(run_attempt_id, str) else None
        expected_attempt = self._active_run_attempts.get(job_id)
        if job_id in self._active_run_attempts and expected_attempt != run_attempt_id:
            scheduler_trace(
                "job_terminal_event_publish_skipped",
                job_id=job_id,
                status=status.value,
                run_attempt_id=run_attempt_id,
                source="postgres_notify",
                reason="stale_run_attempt",
                expected_run_attempt_id=expected_attempt,
            )
            return
        scheduler_trace(
            "job_terminal_notification_received",
            job_id=job_id,
            status=status.value,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
        )

        await self._publish_terminal_event(
            job_id,
            status,
            run_owner,
            run_attempt_id,
            "postgres_notify",
            has_job_output=payload.get("has_job_output") is True,
        )
        if (
            job_id in self._active_run_attempts
            and self._active_run_attempts[job_id] != run_attempt_id
        ):
            return
        self._terminal_notifications[job_id] = status
        self._terminal_wake_events.setdefault(job_id, asyncio.Event()).set()

    async def _publish_terminal_event(
        self,
        job_id: str,
        status: JobStatus,
        run_owner: Optional[str],
        run_attempt_id: Optional[str],
        source: str,
        *,
        has_job_output: bool = False,
    ) -> bool:
        signature = (status, run_attempt_id)
        if self._published_terminal_events.get(job_id) == signature:
            scheduler_trace(
                "job_terminal_event_publish_skipped",
                job_id=job_id,
                status=status.value,
                run_attempt_id=run_attempt_id,
                source=source,
                reason="duplicate",
            )
            return False

        self._published_terminal_events[job_id] = signature
        published = False
        try:
            jobinfo_replace_kwargs: dict[str, Any] | bool = False
            if status == JobStatus.FAILED:
                current_info = await self._job_info_client.get_info(job_id)
                if current_info is not None and isinstance(
                    current_info.runtime_env, dict
                ):
                    error = current_info.runtime_env.get("error")
                    if isinstance(error, dict):
                        jobinfo_replace_kwargs = {"runtime_env": {"error": dict(error)}}
            elif status == JobStatus.SUSPENDED or (
                status == JobStatus.SUCCEEDED and has_job_output
            ):
                info = await self._job_info_client.get_info(job_id)
                result_key = (
                    "job_suspension" if status == JobStatus.SUSPENDED else "job_output"
                )
                if not (
                    info
                    and info.status == status
                    and info.run_owner == run_owner
                    and info.run_attempt_id == run_attempt_id
                    and isinstance(info.runtime_env, dict)
                    and isinstance(info.runtime_env.get(result_key), dict)
                ):
                    raise ValueError(
                        "Cannot publish output for a superseded or missing attempt"
                    )
                result = info.runtime_env[result_key]
                if status == JobStatus.SUSPENDED:
                    result = validate_job_suspension(result)
                    if "job_output" in info.runtime_env:
                        raise ValueError(
                            "A suspended attempt cannot publish job_output"
                        )
                jobinfo_replace_kwargs = {"runtime_env": {result_key: result}}
            await self.event_publisher.publish(
                status,
                {
                    "job_id": job_id,
                    "status": status,
                    "message": f"Job {job_id} completed with status {status}.",
                    "jobinfo_replace_kwargs": jobinfo_replace_kwargs,
                    "run_owner": run_owner,
                    "run_attempt_id": run_attempt_id,
                    "source": source,
                },
            )
            published = True
        finally:
            if (
                not published
                and self._published_terminal_events.get(job_id) == signature
            ):
                self._published_terminal_events.pop(job_id, None)

        scheduler_trace(
            "job_terminal_event_published",
            job_id=job_id,
            status=status.value,
            run_attempt_id=run_attempt_id,
            source=source,
        )
        self._committed_terminal_events[job_id] = signature
        asyncio.get_running_loop().call_later(
            60.0,
            self._forget_terminal_publication,
            job_id,
            signature,
        )
        return True

    def get_committed_terminal_status(
        self, job_id: str, run_attempt_id: Optional[str]
    ) -> Optional[JobStatus]:
        terminal = self._committed_terminal_events.get(job_id)
        if terminal is None or terminal[1] != run_attempt_id:
            return None
        return terminal[0]

    def _forget_terminal_publication(
        self, job_id: str, signature: tuple[JobStatus, Optional[str]]
    ) -> None:
        if self._published_terminal_events.get(job_id) == signature:
            self._published_terminal_events.pop(job_id, None)
        if self._committed_terminal_events.get(job_id) == signature:
            self._committed_terminal_events.pop(job_id, None)
        if self._active_run_attempts.get(job_id) == signature[1]:
            self._active_run_attempts.pop(job_id, None)

    async def _recover_running_jobs(self):
        """Recovers all running jobs from the status client.

        For each job, we will spawn a coroutine to monitor it.
        Each will be added to self._running_jobs and reconciled.
        """
        self.logger.info("Recovering running jobs.")
        #  FIXME: This is a temporary fix to avoid running this on startup.
        # THIS IS CAUSING SLOW STARTUP, DISABLED FOR NOW
        # SELECT key, value FROM kv_store_worker WHERE key = 'marie_internal/job_info_0685b232-8b4b-7ab6-8000-dfdc7df44311'  AND namespace = 'job' AND is_deleted = FALSE
        try:
            if False:
                self.logger.warning("Recovering running jobs. DISABLED")
                all_jobs = await self._job_info_client.get_all_jobs()
                for job_id, job_info in all_jobs.items():
                    if not job_info.status.is_attempt_terminal():
                        run_background_task(self._monitor_job(job_id))
        finally:
            # This event is awaited in `submit_job` to avoid race conditions between
            # recovery and new job submission, so it must always get set even if there
            # are exceptions.
            self._recover_running_jobs_event.set()

    async def _monitor_job(
        self,
        job_id: str,
        job_supervisor: Optional[ActorHandle] = None,
        initial_job_info: JobInfo | None = None,
    ) -> None:
        """Monitors the specified job until it enters a terminal state.

        This is necessary because we need to handle the case where the
        JobSupervisor dies unexpectedly.
        """
        self.logger.debug(f"Monitoring job : {job_id}.")
        monitor_key = (
            job_id,
            initial_job_info.run_attempt_id if initial_job_info else None,
        )
        if monitor_key in self.monitored_jobs:
            self.logger.debug(f"Job {job_id} is already being monitored.")
            return

        self.monitored_jobs.add(monitor_key)
        wake_event = asyncio.Event()
        self._terminal_wake_events[job_id] = wake_event
        try:
            await self._monitor_job_internal(
                job_id,
                job_supervisor,
                initial_job_info=initial_job_info,
            )
        finally:
            self.monitored_jobs.remove(monitor_key)
            if self._terminal_wake_events.get(job_id) is wake_event:
                self._terminal_wake_events.pop(job_id, None)
                self._terminal_notifications.pop(job_id, None)

    async def _monitor_job_internal(
        self,
        job_id: str,
        job_supervisor: Optional[ActorHandle] = None,
        initial_job_info: JobInfo | None = None,
    ) -> None:
        """Monitors the specified job until it enters a terminal state.
        @param job_id: The id of the job to monitor.
        @param job_supervisor: The actor handle for the job supervisor.
        """

        self.logger.debug(f"Monitoring job internal : {job_id}.")

        timeout = float(
            os.environ.get(
                JOB_START_TIMEOUT_SECONDS_ENV_VAR,
                DEFAULT_JOB_START_TIMEOUT_SECONDS,
            )
        )
        expected_attempt = (
            get_job_attempt(initial_job_info.run_owner, initial_job_info.run_attempt_id)
            if initial_job_info
            else None
        )
        is_alive = True

        while is_alive:
            try:
                if (
                    expected_attempt is not None
                    and job_id in self._active_run_attempts
                    and self._active_run_attempts[job_id] != expected_attempt[1]
                ):
                    return
                job_info = initial_job_info
                initial_job_info = None
                job_status = self._terminal_notifications.pop(job_id, None)
                observation_source = "postgres_notify"
                if job_status is None:
                    if job_info is None:
                        observation_source = "postgres_poll"
                        job_info = await self._job_info_client.get_info(job_id)
                    else:
                        observation_source = "fresh_submission"
                    if (
                        job_info
                        and expected_attempt
                        and (job_info.run_owner, job_info.run_attempt_id)
                        != expected_attempt
                    ):
                        return
                    job_status = job_info.status if job_info is not None else None
                if job_status is None:
                    self.logger.warning(
                        f"Job {job_id} does not exist in the job info client."
                    )
                    is_alive = False
                    break
                scheduler_trace(
                    "job_monitor_status_observed",
                    job_id=job_id,
                    status=job_status.value,
                    terminal=job_status.is_attempt_terminal(),
                    source=observation_source,
                )
                self.logger.debug(f"Monitored job status: {job_id} : {job_status}")

                if job_status.is_attempt_terminal():
                    scheduler_trace(
                        "job_monitor_terminal_observed",
                        job_id=job_id,
                        status=job_status.value,
                        source=observation_source,
                    )
                    is_alive = False
                    if job_status == JobStatus.SUCCEEDED:
                        self.logger.debug(f"Job succeeded : {job_id}")
                    elif job_status == JobStatus.FAILED:
                        self.logger.warning(f"Job failed : {job_id}")
                    elif job_status == JobStatus.SUSPENDED:
                        self.logger.info(f"Job suspended : {job_id}")
                    else:
                        self.logger.info(f"Job stopped : {job_id}")
                    break

                if job_status == JobStatus.PENDING:
                    # Compare the current time with the job start time.
                    # If the job is still pending, we will set the status
                    # to FAILED.
                    assert job_info is not None

                    if time.time() - job_info.start_time / 1000 > timeout:
                        if expected_attempt is not None and isinstance(
                            getattr(job_supervisor, 'confirmation_event', None),
                            DispatchConfirmation,
                        ):
                            await self._job_info_client.mark_dispatch_unknown(
                                job_id, expected_attempt
                            )
                            return
                        err_msg = (
                            "Job supervisor actor failed to start within "
                            f"{timeout} seconds. This timeout can be "
                            f"configured by setting the environment "
                            f"variable {JOB_START_TIMEOUT_SECONDS_ENV_VAR}."
                        )
                        resources_specified = (
                            (
                                job_info.entrypoint_num_cpus is not None
                                and job_info.entrypoint_num_cpus > 0
                            )
                            or (
                                job_info.entrypoint_num_gpus is not None
                                and job_info.entrypoint_num_gpus > 0
                            )
                            or (
                                job_info.entrypoint_resources is not None
                                and len(job_info.entrypoint_resources) > 0
                            )
                        )
                        if resources_specified:
                            err_msg += (
                                " This may be because the job entrypoint's specified "
                                "resources (entrypoint_num_cpus, entrypoint_num_gpus, "
                                "aren't available on the cluster."
                                " Try checking the cluster's available resources with "
                                "`marie nodes status` and specifying fewer resources for the "
                                "job entrypoint."
                            )
                        await self._job_info_client.put_status(
                            job_id,
                            JobStatus.FAILED,
                            expected_attempt=expected_attempt,
                            message=err_msg,
                        )
                        is_alive = False
                        self.logger.error(err_msg)
                        continue

                if job_supervisor is None:
                    raise NotImplementedError

                if job_supervisor is None:
                    if job_status == JobStatus.PENDING:
                        # Maybe the job supervisor actor is not created yet.
                        # We will wait for the next loop.
                        continue
                    else:
                        # The job supervisor actor is not created, but the job
                        # status is not PENDING. This means the job supervisor
                        # actor is not created due to some unexpected errors.
                        # We will set the job status to FAILED.
                        self.logger.error(
                            f"Failed to get job supervisor for job {job_id}."
                        )
                        await self._job_info_client.put_status(
                            job_id,
                            JobStatus.FAILED,
                            expected_attempt=expected_attempt,
                            message=(
                                "Unexpected error occurred: "
                                "failed to get job supervisor."
                            ),
                        )
                        is_alive = False
                        continue

                await job_supervisor.ping()

                jitter = random.uniform(0.9, 1.3)
                wait_time = self.JOB_MONITOR_LOOP_PERIOD_S * jitter
                scheduler_trace(
                    "job_monitor_sleep_started",
                    job_id=job_id,
                    status=job_status.value,
                    jitter=jitter,
                    wait_ms=wait_time * 1000.0,
                )
                wake_event = self._terminal_wake_events.get(job_id)
                if wake_event is None:
                    await asyncio.sleep(wait_time)
                else:
                    try:
                        await asyncio.wait_for(wake_event.wait(), timeout=wait_time)
                    except asyncio.TimeoutError:
                        pass
                    else:
                        scheduler_trace(
                            "job_monitor_woken_by_notification",
                            job_id=job_id,
                        )
            except Exception as e:
                is_alive = False
                if expected_attempt and isinstance(
                    getattr(job_supervisor, "confirmation_event", None),
                    DispatchConfirmation,
                ):
                    await self._job_info_client.mark_dispatch_unknown(
                        job_id, expected_attempt
                    )
                    return
                job_status = await self._job_info_client.get_status(job_id)
                job_error_message = None
                if job_status == JobStatus.FAILED:
                    job_error_message = (
                        "See more details from the dashboard "
                        "`Job` page or the state API `marie list jobs`."
                    )

                job_error_message = ""
                if job_status.is_attempt_terminal():
                    # If the job is already in a terminal state, then the actor
                    # exiting is expected.
                    pass
                elif isinstance(e, ActorUnschedulableError):
                    self.logger.info(
                        f"Failed to schedule job {job_id} because the supervisor actor "
                        f"could not be scheduled: {e}"
                    )
                    job_error_message = (
                        f"Job supervisor actor could not be scheduled: {e}"
                    )
                    await self._job_info_client.put_status(
                        job_id,
                        JobStatus.FAILED,
                        expected_attempt=expected_attempt,
                        message=job_error_message,
                    )
                else:
                    self.logger.warning(
                        f"Job supervisor for job {job_id} failed unexpectedly: {e}."
                    )
                    job_error_message = f"Unexpected error occurred: {e}"
                    job_status = JobStatus.FAILED
                    await self._job_info_client.put_status(
                        job_id,
                        job_status,
                        expected_attempt=expected_attempt,
                        message=job_error_message,
                    )

                # Log error message to the job driver file for easy access.
                if job_error_message:
                    log_path = self._log_client.get_log_file_path(job_id)
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    with open(log_path, "a") as log_file:
                        log_file.write(job_error_message)

                # Log events
                if self.event_logger:
                    event_log = f"Completed a job {job_id} with a status {job_status}."
                    if job_error_message:
                        event_log += f" {job_error_message}"
                        self.event_logger.error(event_log, submission_id=job_id)
                    else:
                        self.event_logger.info(event_log, submission_id=job_id)

    async def _get_scheduling_strategy(
        self, resources_specified: bool
    ) -> SchedulingStrategyT:
        """Get the scheduling strategy for the job.
        Returns:
            The scheduling strategy to use for the job.
        """
        if resources_specified:
            return "DEFAULT"

        scheduling_strategy = NodeAffinitySchedulingStrategy()
        return scheduling_strategy

    async def submit_job(
        self,
        *,
        entrypoint: str,
        submission_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        runtime_env: Optional[Dict[str, Any]] = None,
        _start_signal_actor: Optional[ActorHandle] = None,
        confirmation_event: Optional[asyncio.Event] = None,
        is_retry: bool = False,
        run_owner: Optional[str] = None,
        run_attempt_id: Optional[str] = None,
        expected_previous_attempt: tuple[str, str] | None = None,
    ) -> str:
        """
        Job execution happens asynchronously.
        """
        if submission_id is None:
            submission_id = generate_job_id()

        entrypoint_num_cpus = 1
        entrypoint_num_gpus = 1
        entrypoint_resources = None
        # Wait for `_recover_running_jobs` to run before accepting submissions to
        # avoid duplicate monitoring of the same job.
        await self._recover_running_jobs_event.wait()
        self.logger.debug(
            f"Starting job with submission_id: {submission_id} on entrypoint: {entrypoint}"
        )

        job_info = JobInfo(
            entrypoint=entrypoint,
            status=JobStatus.PENDING,
            start_time=int(time.time() * 1000),
            metadata=metadata,
            runtime_env=runtime_env,
            entrypoint_num_cpus=entrypoint_num_cpus,
            entrypoint_num_gpus=entrypoint_num_gpus,
            entrypoint_resources=entrypoint_resources,
            run_owner=run_owner,
            run_attempt_id=run_attempt_id,
        )
        conditional = (
            {"expected_previous_attempt": expected_previous_attempt}
            if expected_previous_attempt is not None
            else {}
        )
        new_key_added = await self._job_info_client.put_info(
            submission_id, job_info, overwrite=is_retry, **conditional
        )
        if not new_key_added and (
            not is_retry or expected_previous_attempt is not None
        ):
            raise DuplicateJobSubmissionError(submission_id)
        self._published_terminal_events.pop(submission_id, None)
        self._committed_terminal_events.pop(submission_id, None)
        self._terminal_notifications.pop(submission_id, None)
        self._active_run_attempts[submission_id] = run_attempt_id

        # Wait for the actor to start up asynchronously so this call always
        # returns immediately and we can catch errors with the actor starting
        # up.
        try:
            resources_specified = any(
                [
                    entrypoint_num_cpus is not None and entrypoint_num_cpus > 0,
                    entrypoint_num_gpus is not None and entrypoint_num_gpus > 0,
                    entrypoint_resources not in [None, {}],
                ]
            )
            await self._get_scheduling_strategy(resources_specified)
            if self.event_logger:
                self.event_logger.info(
                    f"Started a job {submission_id}.", submission_id=submission_id
                )

            supervisor = JobSupervisor(
                job_id=submission_id,
                job_info_client=self._job_info_client,
                job_distributor=self._job_distributor,
                event_publisher=self.event_publisher,
                etcd_client=self._etcd_client,
                desired_state_executor=self._desired_state_executor,
                confirmation_event=confirmation_event,
                terminal_event_callback=self._publish_terminal_event,
                committed_terminal_lookup=self.get_committed_terminal_status,
            )

            task = asyncio.create_task(
                supervisor.run(
                    _start_signal_actor=_start_signal_actor,
                    initial_job_info=job_info,
                )
            )
            if isinstance(confirmation_event, DispatchConfirmation):
                confirmation_event.handed_off = True
            task.set_name(f"supervisor:{submission_id}")
            self._active_tasks.add(task)

            def _done(t: asyncio.Task) -> None:
                self._active_tasks.discard(t)
                if t.cancelled():
                    return
                exc = t.exception()
                if (
                    exc
                    and isinstance(confirmation_event, DispatchConfirmation)
                    and not confirmation_event.send_detached
                ):
                    confirmation_event.reject(str(exc))
                if exc:
                    self.logger.exception(
                        "Supervisor task crashed for %s", submission_id, exc_info=exc
                    )

            task.add_done_callback(_done)

            # Monitor the job in the background so we can detect errors without
            # requiring a client to poll.
            self.logger.debug(f"Started job with submission_id: {submission_id}")
            run_background_task(
                self._monitor_job(
                    submission_id,
                    job_supervisor=supervisor,
                    initial_job_info=job_info,
                )
            )
        except Exception as e:
            if isinstance(confirmation_event, DispatchConfirmation):
                if confirmation_event.handed_off:
                    # Monitor setup failed after the supervisor escaped this caller.
                    self.logger.exception(
                        "Failed to start monitor for %s", submission_id
                    )
                    return submission_id
                confirmation_event.reject(str(e))
                if get_job_attempt(run_owner, run_attempt_id):
                    return submission_id
            tb_str = get_exception_traceback()

            self.logger.warning(
                f"Failed to start supervisor actor for job {submission_id}: '{e}'"
                f". Full traceback:\n{tb_str}"
            )
            await self._job_info_client.put_status(
                submission_id,
                JobStatus.FAILED,
                message=f"Failed to start Job Supervisor actor: {e}.",
                expected_attempt=get_job_attempt(run_owner, run_attempt_id),
            )

        return submission_id

    async def shutdown(self) -> None:
        try:
            await self.event_publisher.stop()
        finally:
            try:
                await self._job_info_client.close()
            finally:
                self._desired_state_executor.shutdown()

    def stop_job(self, job_id) -> bool:
        """Request a job to exit, fire and forget.

        Returns whether or not the job was running.
        """
        raise NotImplementedError

    async def delete_job(self, job_id):
        """Delete a job's info and metadata from the cluster."""
        job_status = await self._job_info_client.get_status(job_id)

        if job_status is None or not job_status.is_terminal():
            raise RuntimeError(
                f"Attempted to delete job '{job_id}', "
                f"but it is in a non-terminal state {job_status}."
            )

        await self._job_info_client.delete_info(job_id)
        return True

    def job_info_client(self) -> JobInfoStorageClient:
        return self._job_info_client

    async def get_job_status(self, job_id: str) -> Optional[JobStatus]:
        """Get latest status of a job."""
        return await self._job_info_client.get_status(job_id)

    async def get_job_info(self, job_id: str) -> Optional[JobInfo]:
        """Get latest info of a job."""
        return await self._job_info_client.get_info(job_id)

    async def list_jobs(self) -> Dict[str, JobInfo]:
        """Get info for all jobs."""
        return await self._job_info_client.get_all_jobs()

    def get_job_logs(self, job_id: str) -> str:
        """Get all logs produced by a job."""
        if True:
            raise NotImplementedError
        return self._log_client.get_logs(job_id)

    async def tail_job_logs(self, job_id: str) -> Iterator[str]:
        """Return an iterator following the logs of a job."""
        if True:
            raise NotImplementedError

        if await self.get_job_status(job_id) is None:
            raise RuntimeError(f"Job '{job_id}' does not exist.")

        for lines in self._log_client.tail_logs(job_id):
            if lines is None:
                # Return if the job has exited and there are no new log lines.
                status = await self.get_job_status(job_id)
                if status.is_terminal():
                    return

                await asyncio.sleep(self.LOG_TAIL_SLEEP_S)
            else:
                yield "".join(lines)
