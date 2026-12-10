from typing import Any, Dict, Optional

from marie.job.common import (
    JobInfo,
    JobInfoStorageClient,
    JobStatus,
    TerminalEventCallback,
)
from marie.job.event_publisher import EventPublisher
from marie.storage.kv.storage_client import StorageArea


class JobInfoStorageClientProxy(JobInfoStorageClient):
    """
    This class represents a proxy client for accessing a Job Info Storage service. The Job Info Storage
    service is responsible for storing and retrieving job information.

    ## Usage

    1. Create an instance of the JobInfoStorageClientProxy class, providing the necessary dependencies:
    ```
    job_info_storage_client = JobInfoStorageClient()
    event_publisher = EventPublisher()
    proxy_client = JobInfoStorageClientProxy(job_info_storage_client, event_publisher)
    ```

    Note: The implementation of the JobInfoStorageClientProxy class assumes the existence of the
    JobInfoStorageClient and EventPublisher classes.
    """

    def __init__(
        self,
        event_publisher: EventPublisher,
        storage: StorageArea,
        terminal_event_callback: Optional[TerminalEventCallback] = None,
    ):
        super().__init__(storage)
        self._event_publisher = event_publisher
        self._terminal_event_callback = terminal_event_callback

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
        job_info = await super().put_status(
            job_id,
            status,
            message,
            jobinfo_replace_kwargs,
            force,
            expected_attempt=expected_attempt,
            worker_lease_seconds=worker_lease_seconds,
        )
        if job_info is None:
            return
        if status.is_attempt_terminal() and self._terminal_event_callback is not None:
            await self._terminal_event_callback(
                job_id,
                status,
                job_info.run_owner,
                job_info.run_attempt_id,
                'job_info_proxy',
                **(
                    {'has_job_output': True}
                    if status == JobStatus.SUCCEEDED
                    and isinstance(job_info.runtime_env, dict)
                    and isinstance(job_info.runtime_env.get('job_output'), dict)
                    else {}
                ),
            )
            return job_info if expected_attempt is not None else None
        await self._event_publisher.publish(
            status,
            {
                "job_id": job_id,
                "status": status,
                "message": message,
                "jobinfo_replace_kwargs": jobinfo_replace_kwargs,
                "run_owner": job_info.run_owner,
                "run_attempt_id": job_info.run_attempt_id,
            },
        )
        return job_info if expected_attempt is not None else None
