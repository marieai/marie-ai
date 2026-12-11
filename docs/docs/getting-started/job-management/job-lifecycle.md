---
sidebar_position: 2
---

# Job lifecycle

Understanding how jobs move through the system is essential for building reliable document processing workflows.

## Job states

Every job has a state that indicates where it is in its lifecycle.

### Non-terminal states

Jobs in these states are still being processed:

| State | Description |
|-------|-------------|
| `CREATED` | Job has been submitted and is waiting to be scheduled |
| `RETRY` | Job failed and is scheduled for another attempt |
| `ACTIVE` | Job is currently being executed by an Executor |
| `SUSPENDED` | Work is paused. A checkpointed executor can wait for an event with its previous attempt closed. |

### Terminal states

Jobs in these states have finished processing:

| State | Description | Success |
|-------|-------------|---------|
| `COMPLETED` | Job executed successfully | Yes |
| `SKIPPED` | Job intentionally not executed (branch condition not met) | Yes |
| `EXPIRED` | A durable suspension reached its expiry deadline | No |
| `CANCELLED` | Job was cancelled by user request | No |
| `FAILED` | Job execution failed after all retry attempts | No |

:::note
Both `COMPLETED` and `SKIPPED` are considered successful outcomes. A skipped job means the work was intentionally not executed, typically because a branch condition was not met in a DAG workflow.
:::

## State transitions

```text
created → active → completed
           ├─ retry → active (new attempt)
           ├─ suspended ─┬─ created (continuation ready)
           │             └─ expired (wait deadline passed)
           └─ failed when retries are exhausted
```

### Valid transitions

| From | To | Trigger |
|------|----|---------|
| `CREATED` | `ACTIVE` | Job scheduled and dispatched |
| `CREATED` | `CANCELLED` | User cancellation |
| `ACTIVE` | `COMPLETED` | Successful execution |
| `ACTIVE` | `SKIPPED` | Branch condition not met |
| `ACTIVE` | `RETRY` | Execution failed, retries remaining |
| `ACTIVE` | `FAILED` | Execution failed, no retries left |
| `RETRY` | `ACTIVE` | Retry scheduled and dispatched |
| `RETRY` | `CANCELLED` | User cancellation |
| `ACTIVE` | `CANCELLED` | Cancellation accepted for the job or a stop accepted for its current attempt |
| `ACTIVE` | `SUSPENDED` | Executor persists a checkpoint and wait |
| `SUSPENDED` | `CREATED` | Matching wake and confirmed cleanup make a checkpointed job eligible |
| `SUSPENDED` | `EXPIRED` | Maintenance finds the wait past its deadline |
| `SUSPENDED` | `CANCELLED` | Cancellation invalidates the wait |

## Job submission

When you submit a job, it enters the `CREATED` state:

```python
from datetime import datetime, timedelta, timezone
from marie.scheduler.models import WorkInfo
from marie.scheduler.state import WorkState

now = datetime.now(timezone.utc)

job = WorkInfo(
    name="extract",
    priority=0,
    data={"asset_key": "s3://bucket/document.pdf"},
    state=WorkState.CREATED,
    retry_limit=2,
    retry_delay=5,
    retry_backoff=True,
    start_after=now,
    expire_in_seconds=3600,
    keep_until=now + timedelta(days=7),
)
```

### Delayed execution

Use `start_after` to schedule jobs for future execution:

```python
# Execute 1 hour from now
job = WorkInfo(
    name="extract",
    start_after=datetime.now(timezone.utc) + timedelta(hours=1),
    # ... other fields
)
```

For a recurring job, configure a [cron sensor](./cron-sensors.md).

### Expiration

A checkpointed job has a wait deadline in `job_suspension.expires_at`. Maintenance expires overdue waits for the queues this scheduler consumes. The ordinary job field `expire_in_seconds` stores a separate interval. [Retry budgets and deadlines](./scheduling.md#retry-budgets-and-deadlines)

## Job execution

Once scheduled, a job transitions to `ACTIVE` and is dispatched to an Executor:

1. **Scheduling**: The scheduler selects the job based on priority and capacity
2. **Leasing**: The job is leased to prevent duplicate execution
3. **Dispatch**: The job is sent to an available Executor
4. **Execution**: The Executor processes the job
5. **Result**: The job transitions to a terminal state

### Execution timeout

Active attempts renew their run lease (`run_ttl_seconds`, default 60s). When renewal stops, an eligible scheduler can recover the expired lease using the job’s retry budget.

## Job completion

### Success

When an Executor completes a job successfully, it transitions to `COMPLETED`:

```python
# Internal scheduler operation
await scheduler.complete(
    job_id=job.id,
    work_item=job,
    output_metadata={"result": "success", "pages_processed": 10}
)
```

### Skipped

Jobs can be marked as `SKIPPED` when a branch condition is not met in a DAG:

```python
# Internal scheduler operation
await scheduler.complete(
    job_id=job.id,
    work_item=job,
    output_metadata={"reason": "branch_not_taken"}
)
```

## Error handling

### Automatic retries

When a job fails, the scheduler checks if retries are available:

```python
job = WorkInfo(
    name="extract",
    retry_limit=3,      # Maximum 3 retry attempts
    retry_delay=5,      # 5 seconds initial delay
    retry_backoff=True, # Enable exponential backoff
    # ... other fields
)
```

Recovery adds jitter to exponential retry delays. With fixed backoff each retry waits at least `retry_delay` seconds. [Follow a lost worker](./scheduling.md#follow-a-lost-worker)

### Failure

If all retries are exhausted, the job transitions to `FAILED`:

```python
# Internal scheduler operation
await scheduler.fail(
    job_id=job.id,
    work_item=job,
    output_metadata={"error": "Connection timeout", "attempts": 3}
)
```

### Cancellation

Calling `await scheduler.cancel_job(job_id, work_item)` cancels a job in `created`, `retry`, `active` or `suspended`. A stopped worker event is accepted only for its matching active attempt. [Cancel a job](./scheduling.md#cancel-a-job)

## Checking job state

### REST API

```bash
# Get job details
curl http://localhost:54322/api/jobs/{job_id}

# List jobs by state
curl http://localhost:54322/api/jobs/ACTIVE
curl http://localhost:54322/api/jobs/FAILED
```

### Python API

```python
from marie.scheduler.state import WorkState

# Get single job
job = await scheduler.get_job(job_id)
print(f"State: {job.state}")

# List jobs by state
failed_jobs = await scheduler.list_jobs(state=WorkState.FAILED)
```

## State helper methods

The `WorkState` enum provides helper methods:

```python
from marie.scheduler.state import WorkState

state = WorkState.COMPLETED

# Check if terminal (no further transitions)
state.is_terminal()  # True

# Check if successful terminal
state.is_successful_terminal()  # True (COMPLETED or SKIPPED)

# Check if work was executed
state.was_executed()  # True (False for SKIPPED, CANCELLED)

# Get all terminal states
WorkState.terminal_states()  # [COMPLETED, SKIPPED, EXPIRED, CANCELLED, FAILED]
```

## Best practices

1. **Set wait deadlines.** Give checkpointed waits an expiry that matches the business deadline

2. **Configure retries thoughtfully**: Balance between giving jobs enough chances and not wasting resources on consistently failing jobs

3. **Monitor failed jobs**: Set up alerts for jobs in `FAILED` state to investigate issues

4. **Use `keep_until`**: Specify how long job records should be retained for auditing

5. **Handle cancellation gracefully**: Design Executors to check for cancellation signals during long-running operations

## Next steps

- [DAG workflows](./dags.md) - Group jobs with dependencies
- [Scheduling](./scheduling.md) - Priority and SLA configuration
- [API reference](./api.md) - Complete API documentation
